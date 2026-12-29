"""Deletion resistance at taxonomic granularities.

The 1933 candidates
are measured wing patches, and several patches belong to one individual, one
species, one genus.  A background whose patch-level kappa is 89 may owe that
resistance to many patches of a single genus, in which case the loss of that one
genus destroys it and the real kappa is 1.

For a grouping g (patch, individual, species, genus) we define

    kappa^g_b(i,j) = min over x with g(x) not in g(D_ij(x)) of |g(D_ij(x))|

where D_ij(x) = { y : U_i(y) > U_i(x) or U_j(y) > U_j(x) }.  The side condition
matters: if x's own group has to go, x cannot be the surviving common winner, so
that x is not a feasible witness.  No feasible x means the background cannot be
destroyed by whole-group deletion at all, reported here as infinity.

Exact computation.  Rank the candidates by U_i and by U_j.  Then

    D_ij(x) = { y : r_i(y) < r_i(x) }  union  { y : r_j(y) < r_j(x) }

so g(D_ij(x)) is the union of the group sets of two prefixes.  Accumulating the
prefix group sets as bitmasks gives every |g(D_ij(x))| in one pass over the
candidates, with no enumeration of deletion sets.
"""
import csv
import glob
import importlib.util
import os
import re

import numpy as np

_s = importlib.util.spec_from_file_location("env3", "env3.py")
E = importlib.util.module_from_spec(_s)
_s.loader.exec_module(E)
WL = E.WL


def load_with_taxa(spec_dir):
    """Reflectance of every 45-degree patch, with its genus, species, individual.

    File names are Family__Genus_species__individual__individual_reflectance.csv
    """
    rows, genus, species, indiv = [], [], [], []
    for path in sorted(glob.glob(os.path.join(spec_dir, "*_reflectance.csv"))):
        base = os.path.basename(path)
        parts = base.split("__")
        sp = parts[1] if len(parts) > 1 else base[:12]
        g = sp.split("_")[0]
        ind = parts[2] if len(parts) > 2 else sp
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
            genus.append(g)
            species.append(sp)
            indiv.append(ind)
    return np.array(rows), np.array(genus), np.array(species), np.array(indiv)


def as_ids(labels):
    uniq = {v: i for i, v in enumerate(sorted(set(labels)))}
    return np.array([uniq[v] for v in labels], np.int64), len(uniq)


refl, genus, species, indiv = load_with_taxa(os.environ.get("SPEC_DIR", "data/butterflies"))
N = refl.shape[0]
LEVELS = [("patch", (np.arange(N), N)),
          ("individual", as_ids(indiv)),
          ("species", as_ids(species)),
          ("genus", as_ids(genus))]

bgs_all = E.load_backgrounds(os.environ.get("BG_DIR", "data/backgrounds"))
files = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(os.environ.get("BG_DIR", "data/backgrounds"), "*.csv")))
         if "__MACOSX__" not in p and "histogram" not in p]
keep, seen, cats, names = [], set(), [], []
for i, nm in enumerate(files):
    m = re.search(r"samples__(\d+)_([A-Za-z0-9]+)_", nm)
    sidv = m.group(1) if m else nm
    cat = ("rock" if "RocksMinerals" in nm
           else "green-leaf" if "GreenLeaves" in nm else "bark-litter")
    if sidv not in seen:
        seen.add(sidv)
        keep.append(i)
        cats.append(cat)
        names.append(f"{cat[:4]}:{m.group(2) if m else nm[:14]}")
bgs = [bgs_all[i] for i in keep]
nk = len(bgs)
cats = np.array(cats)

THETAS = np.concatenate([np.arange(357.0, 380.0 + 1e-9, 0.25),
                         np.arange(402.0, 426.0 + 1e-9, 0.25)])
nt = len(THETAS)
print(f"{N} patches, {LEVELS[1][1][1]} individuals, {LEVELS[2][1][1]} species, "
      f"{LEVELS[3][1][1]} genera, {nk} backgrounds, {nt} observers", flush=True)

S = [np.stack([E.govardovskii_a1(t) * E.MED] + E.FIXED, axis=1) for t in THETAS]
F = [np.log(np.clip(refl @ s, 1e-14, None)) for s in S]


def utilities(bg):
    U = np.empty((nt, N))
    for t in range(nt):
        d = F[t] - np.log(np.clip(bg @ S[t], 1e-14, None))
        U[t] = -np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", d, E.M, d), 0.0))
    return U


INF = -1          # sentinel: no whole-group deletion can destroy the background


def kappa_level(ui, uj, gid):
    """Exact kappa^g for one background and one observer pair."""
    oi = np.argsort(-ui, kind="stable")
    ri = np.empty(len(ui), np.int64)
    ri[oi] = np.arange(len(ui))
    oj = np.argsort(-uj, kind="stable")
    rj = np.empty(len(uj), np.int64)
    rj[oj] = np.arange(len(uj))
    # prefix group masks: Gi[a] = groups of the a candidates with r_i < a
    Gi = [0] * (len(ui) + 1)
    m = 0
    for a in range(len(ui)):
        Gi[a] = m
        m |= 1 << int(gid[oi[a]])
    Gi[len(ui)] = m
    Gj = [0] * (len(uj) + 1)
    m = 0
    for a in range(len(uj)):
        Gj[a] = m
        m |= 1 << int(gid[oj[a]])
    Gj[len(uj)] = m
    best = None
    for x in range(len(ui)):
        mask = Gi[ri[x]] | Gj[rj[x]]
        if (mask >> int(gid[x])) & 1:
            continue                      # x's own group is in the deletion set
        c = mask.bit_count()
        if best is None or c < best:
            best = c
    return INF if best is None else best


PAIRS = [(0, nt // 2 - 1), (nt // 2, nt - 1), (0, nt - 1),
         (10, 30), (nt // 2 + 10, nt // 2 + 30)]
PAIRLAB = ["UVS low-high", "VS low-high", "UVS-VS", "UVS near", "VS near"]

kap = np.zeros((nk, len(PAIRS), len(LEVELS)), np.int64)
for bi in range(nk):
    U = utilities(bgs[bi][2])
    for pk, (a, b) in enumerate(PAIRS):
        for li, (_, (gid, _)) in enumerate(LEVELS):
            kap[bi, pk, li] = kappa_level(U[a], U[b], gid)
    if (bi + 1) % 20 == 0:
        print(f"  {bi + 1}/{nk}", flush=True)

np.save("kappa_group.npy", kap)

print("\n=== kappa by granularity, all 402 backgrounds ===")
print("  %-14s %-11s %-8s %-8s %-8s %-9s %-9s"
      % ("pair", "level", "median", "mean", "max", "kappa=0", "no-kill"))
for pk, lab in enumerate(PAIRLAB):
    for li, (lname, _) in enumerate(LEVELS):
        k = kap[:, pk, li]
        fin = k[k != INF]
        print("  %-14s %-11s %-8.1f %-8.2f %-8d %-9d %-9d"
              % (lab if li == 0 else "", lname,
                 np.median(fin) if len(fin) else -1,
                 fin.mean() if len(fin) else -1,
                 fin.max() if len(fin) else -1,
                 int((k == 0).sum()), int((k == INF).sum())))

pk = 2
print("\n=== the backgrounds that looked most resistant at patch level ===")
print("  (UVS-VS pair; -1 = no whole-group deletion can destroy it)")
print("  %-34s %-7s %-11s %-9s %-7s" % ("background", "patch", "individual",
                                        "species", "genus"))
for o in np.argsort(-kap[:, pk, 0])[:15]:
    print("  %-34s %-7d %-11d %-9d %-7d"
          % (names[o], kap[o, pk, 0], kap[o, pk, 1], kap[o, pk, 2],
             kap[o, pk, 3]))

print("\n=== genus-level kappa by background category (UVS-VS) ===")
for c in ("rock", "green-leaf", "bark-litter"):
    sel = cats == c
    k = kap[sel, pk, 3]
    fin = k[k != INF]
    print(f"  {c:<12} n={int(sel.sum()):<4d} median {np.median(fin):.1f}, "
          f"mean {fin.mean():.2f}, max {fin.max()}, "
          f"kappa=0 {100 * (k == 0).mean():.1f}%, >=3 {100 * (fin >= 3).mean():.1f}%")

print("\n=== how much of the patch-level resistance survives aggregation ===")
for li, (lname, _) in enumerate(LEVELS):
    k = kap[:, pk, li]
    fin = k[k != INF]
    print(f"  {lname:<11} backgrounds with kappa >= 5: {int((fin >= 5).sum()):4d}"
          f"   >= 10: {int((fin >= 10).sum()):4d}   >= 20: {int((fin >= 20).sum()):4d}")

sel = kap[:, pk, 0] >= 10
if sel.sum():
    g = kap[sel, pk, 3]
    gf = g[g != INF]
    print(f"\n  of the {int(sel.sum())} backgrounds with patch kappa >= 10, "
          f"genus kappa is median {np.median(gf):.1f}, "
          f"<= 2 for {int((gf <= 2).sum())} of them")

print("\nsaved kappa_group.npy")
