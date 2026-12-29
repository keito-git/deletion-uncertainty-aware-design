"""Natural backgrounds: does the identifiability of the predator depend on which
substrate the butterflies were selected against?

Backgrounds are real measured substrate spectra -- rock, mineral, sand, shell,
dry leaf, dry bark, wood, dry seed and green leaf -- from

  Alan Dorin, Mani Shrestha, Jair Garcia, Martin Burd, Adrian Dyer.
  "Ancient insect vision tuned for flight amongst rocks and plants underpins
  natural flower colour diversity - rock, mineral, stick, bark, leaf, bird- and
  insect-flower petal reflectance spectra".  Dryad / Zenodo, 2024.
  doi:10.5061/dryad.fn2z34v2c, CC0 1.0.  Primary article doi:10.1098/rspb.2023.2018.

Measured 300-700 nm, which is exactly the grid used here, so no extrapolation
is needed.  Column 2 of each file (the mean of three raw readings) is used; the
smoothed column 3 exists but its smoothing was tuned for marker detection, so
the raw mean is the honest choice.

The earlier run used cluster centroids of the butterfly spectra as stand-in
backgrounds.  Those are replaced here.

FAST FORM.  The diagnostic needs the smallest Kullback-Leibler divergence over a
grid of rival observers and rival selection strengths.  Writing q for the rival's
selected distribution,

    KL(p || q_{t,j}) = sum_x p log p  +  logZ(t, j)  -  beta_j * (p . U[t])

so once logZ(t, j) is tabulated per environment, each target costs one
matrix-vector product.  That is what makes a full pairwise sweep affordable.
"""
import csv
import glob
import os
import re
import sys

import numpy as np

WL = np.arange(300, 701, 1.0)


def govardovskii_a1(lmax):
    lm = float(lmax)
    x = lm / WL
    a = 0.8795 + 0.0459 * np.exp(-((lm - 300.0) ** 2) / 11940.0)
    s = 1.0 / (np.exp(69.7 * (a - x)) + np.exp(28.0 * (0.922 - x))
               + np.exp(-14.9 * (1.104 - x)) + 0.674)
    s = s + 0.26 * np.exp(-(((WL - (189.0 + 0.315 * lm))
                             / (-40.5 + 0.195 * lm)) ** 2))
    return s / s.max()


OIL = {"C": (0.99, 24.38), "Y": (0.9, 70.03), "R": (0.99, 28.65)}


def oil_t(lcut, kind):
    if kind == "T":
        return np.ones_like(WL)
    a, b = OIL[kind]
    bmid = 0.5 / ((a * lcut + b) - lcut)
    return np.exp(-np.exp(-2.89 * bmid * (WL - lcut) + 1.08))


def media_t():
    p = (8.928e-13 * WL ** 5 - 2.595e-9 * WL ** 4 + 3.006e-6 * WL ** 3
         - 0.001736 * WL ** 2 + 0.5013 * WL - 55.56)
    return np.clip(np.where(p > 0, np.log(np.clip(p, 1e-12, None)), 0.0), 0, None)


CONES = [(371.0, 330.0, "T"), (448.0, 413.0, "C"),
         (502.0, 507.0, "Y"), (563.0, 572.0, "R")]
MED = media_t()
FIXED = [govardovskii_a1(lm) * oil_t(lc, k) * MED for lm, lc, k in CONES[1:]]


def rnl_metric(noise):
    a = 1.0 / np.asarray(noise, float) ** 2
    A = np.diag(a)
    one = np.ones((len(a), 1))
    return A - (A @ one @ one.T @ A) / float((one.T @ A @ one)[0, 0])


M = rnl_metric([0.05] * 4)


def load_butterflies(spec_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(spec_dir, "*_reflectance.csv"))):
        with open(path, newline="", encoding="utf-8-sig") as fh:
            table = list(csv.reader(fh))
        if len(table) < 2:
            continue
        header, body = table[0], table[1:]
        try:
            wl = np.array([float(r[0]) for r in body])
        except (ValueError, IndexError):
            continue
        for col in range(1, len(header)):
            if not header[col].strip('"').endswith("_s"):
                continue
            try:
                vals = np.array([float(r[col]) for r in body])
            except (ValueError, IndexError):
                continue
            y = np.interp(WL, wl, vals, left=np.nan, right=np.nan)
            if np.isnan(y).any():
                continue
            rows.append(np.clip(y, 0.0, None) / 100.0)
    return np.array(rows)


def load_backgrounds(bg_dir):
    """Column 1 wavelength, column 2 mean of three raw readings in per cent."""
    out = []
    for path in sorted(glob.glob(os.path.join(bg_dir, "*.csv"))):
        name = os.path.basename(path)
        if "__MACOSX__" in name:
            continue
        wl, v = [], []
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            for row in csv.reader(fh):
                if len(row) < 2 or not row[0].strip():
                    continue
                try:
                    wl.append(float(row[0])); v.append(float(row[1]))
                except ValueError:
                    continue
        if len(wl) < 100:
            continue
        wl = np.array(wl); v = np.array(v)
        o = np.argsort(wl); wl, v = wl[o], v[o]
        # These files run from about 300.08 to 700.84 nm, so the 300 nm grid
        # point sits a fraction of a nanometre below the first measurement.
        # Demanding strict coverage rejected every file.  A gap of up to 1 nm
        # at either end is filled by holding the edge value; anything wider is
        # still rejected.
        if wl.min() > 301.0 or wl.max() < 699.0:
            continue
        y = np.interp(WL, wl, v, left=v[0], right=v[-1])
        if np.isnan(y).any():
            continue
        m = re.search(r"__(\d+)_([A-Za-z0-9]+)_([A-Za-z]+)", name)
        label = m.group(2) if m else name[:24]
        if "RocksMinerals" in name:
            cat = "rock"
        elif "GreenLeaves" in name:
            # Folder string only.  Matching "GreenLeaf" as well moved four files
            # out of BarkDryLeavesSticks, whose sample names happen to contain
            # it, and gave the wrong counts 92/69/346 instead of 96/65/346.
            cat = "green-leaf"
        else:
            cat = "bark-litter"
        out.append((cat, label, np.clip(y, 0.0, None) / 100.0))
    return out


def utility(refl, bg, theta):
    S = np.stack([govardovskii_a1(theta) * MED] + FIXED, axis=1)
    f = np.log(np.clip(refl @ S, 1e-14, None))
    fb = np.log(np.clip(bg @ S, 1e-14, None))
    d = f - fb
    return -np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", d, M, d), 0.0))


def main():
    spec_dir, bg_dir = sys.argv[1], sys.argv[2]
    refl = load_butterflies(spec_dir)
    bgs = load_backgrounds(bg_dir)
    print(f"{refl.shape[0]} butterfly patch spectra")
    cats = {}
    for c, _, _ in bgs:
        cats[c] = cats.get(c, 0) + 1
    print(f"{len(bgs)} natural background spectra: "
          + ", ".join(f"{k} {v}" for k, v in sorted(cats.items())))
    if not bgs:
        print("no backgrounds loaded; stopping")
        return

    # environment pool: the mean of each category, plus a stratified sample of
    # individual surfaces, so both aggregate and single-surface environments
    # are represented.
    rng = np.random.default_rng(0)
    envs = []
    for c in sorted(cats):
        members = [b for cc, _, b in bgs if cc == c]
        envs.append((f"{c}-mean", np.mean(members, axis=0)))
    PER = 10
    for c in sorted(cats):
        idx = [i for i, (cc, _, _) in enumerate(bgs) if cc == c]
        pick = rng.choice(idx, min(PER, len(idx)), replace=False)
        for i in pick:
            envs.append((f"{bgs[i][0][:4]}:{bgs[i][1][:14]}", bgs[i][2]))
    print(f"\nenvironment pool: {len(envs)}")
    for nm, b in envs[:len(cats)]:
        print(f"  {nm:<28s} mean {b.mean():.4f}  UV {b[:100].mean():.4f}  "
              f"vis {b[100:].mean():.4f}")
    print()

    thetas = np.arange(357.0, 621.0, 1.0)
    bgrid = np.exp(np.linspace(np.log(0.25), np.log(2048.0), 80))
    names = [nm for nm, _ in envs]

    # per environment: utility table and the logZ table
    UT, LZ = {}, {}
    for nm, b in envs:
        U = np.stack([utility(refl, b, t) for t in thetas])
        UT[nm] = U
        z = bgrid[None, :, None] * U[:, None, :]
        mx = z.max(2, keepdims=True)
        LZ[nm] = (np.log(np.exp(z - mx).sum(2)) + mx[:, :, 0])
        del z
    print(f"tables built for {len(envs)} environments\n")

    def kl_table(nm, t0, beta):
        """KL(p_{t0,beta} || q_{t,j}) for every rival (t, j), in one shot."""
        U = UT[nm]
        zz = beta * (U[t0] - U[t0].max())
        p = np.exp(zz); p /= p.sum()
        nz = p > 0
        H = float(np.sum(p[nz] * np.log(p[nz])))
        Mv = U @ p                                    # length len(thetas)
        return np.maximum(H + LZ[nm] - bgrid[None, :] * Mv[:, None], 0.0)

    targets = [(371.0, 16.0), (371.0, 64.0), (450.0, 16.0), (450.0, 64.0),
               (450.0, 128.0), (550.0, 64.0), (550.0, 128.0)]
    delta = 30.0

    print("=" * 96)
    print("[A] one natural background at a time, rival free to retune beta")
    print("=" * 96)
    print(f"  delta = {delta:.0f} nm.  D is per observation; 1/D is a rough "
          f"sample-size target.\n")
    print("  %-7s %-7s %-28s %-12s %-28s %-12s"
          % ("theta", "beta", "best background", "D", "worst background", "D"))
    single = {}
    for th, beta in targets:
        t0 = int(np.where(thetas == th)[0][0])
        far = np.abs(thetas - th) >= delta
        vals = {}
        for nm in names:
            K = kl_table(nm, t0, beta)
            vals[nm] = float(K[far].min())
        order = sorted(vals.items(), key=lambda kv: -kv[1])
        single[(th, beta)] = (order, vals)
        print("  %-7.0f %-7.0f %-28s %-12.3e %-28s %-12.3e"
              % (th, beta, order[0][0], order[0][1],
                 order[-1][0], order[-1][1]))
    print()

    print("=" * 96)
    print("[B] how far apart are the best and worst natural backgrounds?")
    print("=" * 96)
    print("  %-7s %-7s %-14s %-14s %-14s %-16s"
          % ("theta", "beta", "best D", "median D", "worst D", "best/worst"))
    for th, beta in targets:
        order, vals = single[(th, beta)]
        v = np.array([x[1] for x in order])
        print("  %-7.0f %-7.0f %-14.3e %-14.3e %-14.3e %-16.3e"
              % (th, beta, v[0], float(np.median(v)), v[-1],
                 v[0] / max(v[-1], 1e-300)))
    print()

    print("=" * 96)
    print("[C] by substrate category: does the kind of background matter?")
    print("=" * 96)
    print("  %-7s %-7s" % ("theta", "beta")
          + "".join("%-16s" % c for c in sorted(cats)))
    for th, beta in targets:
        order, vals = single[(th, beta)]
        row = []
        for c in sorted(cats):
            sel = [v for k, v in vals.items()
                   if k.startswith(c[:4]) or k == f"{c}-mean"]
            row.append(float(np.median(sel)) if sel else float("nan"))
        print("  %-7.0f %-7.0f" % (th, beta)
              + "".join("%-16.3e" % x for x in row))
    print()

    print("=" * 96)
    print("[D] best pair at equal total sample, one shared selection strength")
    print("=" * 96)
    print("  %-7s %-7s %-40s %-12s %-9s"
          % ("theta", "beta", "best pair", "D", "gain"))
    pairs = {}
    for th, beta in targets:
        t0 = int(np.where(thetas == th)[0][0])
        far = np.abs(thetas - th) >= delta
        K = {nm: kl_table(nm, t0, beta) for nm in names}
        order, vals = single[(th, beta)]
        best_single = order[0][1]
        rows = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                v = float((0.5 * (K[names[i]] + K[names[j]]))[far].min())
                rows.append((v, names[i], names[j]))
        rows.sort(reverse=True)
        pairs[(th, beta)] = rows
        v, a, b = rows[0]
        print("  %-7.0f %-7.0f %-40s %-12.3e %-9.2f"
              % (th, beta, a + " + " + b, v, v / max(best_single, 1e-300)))
    print()

    print("=" * 96)
    print("[E] is the most informative pair the most spectrally different one?")
    print("=" * 96)
    B = np.stack([b / max(b.mean(), 1e-9) for _, b in envs])

    def bgdist(a, b):
        return float(np.linalg.norm(B[names.index(a)] - B[names.index(b)]))

    for th, beta in targets:
        rows = pairs[(th, beta)]
        best = rows[0]
        far_pair = max(rows, key=lambda r: bgdist(r[1], r[2]))
        print(f"  theta={th:.0f} beta={beta:.0f}")
        print(f"    most informative : {best[1]} + {best[2]}"
              f"   D={best[0]:.3e}  distance {bgdist(best[1], best[2]):.2f}")
        print(f"    most different   : {far_pair[1]} + {far_pair[2]}"
              f"   D={far_pair[0]:.3e}  distance {bgdist(far_pair[1], far_pair[2]):.2f}")
        print(f"    same? {'YES' if best[1:] == far_pair[1:] else 'NO'}")
    print()


if __name__ == "__main__":
    main()
