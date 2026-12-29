"""TAI revision experiments at eps = 3 nm (same universe and visual model as s2e_robust4.py / s4b_counts.py).

Modes (python3 t4_revision.py <mode> [args]):
  cost <nset> <d> [seed]   cost of the lazy cover for one universe: nset = 1 (fixed 413 nm) or 4 (the set Phi),
                           d = deletion budget. Reports preprocessing time, cover time, rounds, constraints scanned,
                           constraints used, peak memory. Run each condition in its own process (peak memory).
  ablation                 2x2 ablation (deletion-aware x uncertainty-aware), evaluated on Phi with d = 2,
                           plus the decomposition of the failures of the fixed-model design.
  curve                    failures against budget k = 1..20 for all methods, with the information-gain checks.
  ties <seed>              one run of the cover and of the information-gain greedy with random tie-breaking.

All covers use the same lazy cover (function lazy_cover): start from the background that separates the most far
pairs with no genus missing, scan all elements for violations, add a random sample of at most CAP violated
elements to the active set, extend B greedily until the active set is covered, and repeat until the scan finds
no violation. B is extended, never rebuilt."""
import sys, os, itertools, time, resource, json
import numpy as np
from clean_lib import KM

E = KM.E; EPS = 3.0; NG = KM.NG; GID = KM.GID; nk = KM.nk; TH = KM.THETAS
fit = lambda t: 165.3 + 0.673 * t
PHIF = [lambda t: 413.0, lambda t: 443.7, fit, lambda t: fit(t) + 10]
CAP = 200000
OUT = "t4_out"; os.makedirs(OUT, exist_ok=True)


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10


def precompute(settings, top):
    """Top-`top` genus winners for every observer (theta, m) and background."""
    obs = [(t, k) for k in settings for t in TH]
    G = np.empty((nk, len(obs), top), np.int16); P = np.empty((nk, len(obs), top), np.int32)
    for oi, (t, k) in enumerate(obs):
        fx = list(E.FIXED); fx[0] = E.govardovskii_a1(448.0) * E.oil_t(PHIF[k](t), "C") * E.MED
        S = np.stack([E.govardovskii_a1(t) * E.MED] + fx, axis=1); F = np.log(np.clip(KM.refl @ S, 1e-14, None))
        for bi in range(nk):
            d = F - np.log(np.clip(KM.bgs[bi][2] @ S, 1e-14, None)); u = -np.einsum("ni,ij,nj->n", d, E.M, d)
            gs, ps = [], []
            for x in np.argsort(-u):
                g = int(GID[x])
                if g not in gs:
                    gs.append(g); ps.append(int(x))
                    if len(gs) == top: break
            G[bi, oi], P[bi, oi] = gs, ps
    thv = np.array([o[0] for o in obs]); phv = np.array([o[1] for o in obs])
    return G, P, thv, phv


def far_pairs(thv, obs_mask):
    I, J = np.triu_indices(len(thv), 1); keep = (np.abs(thv[I] - thv[J]) > 2 * EPS) & obs_mask[I] & obs_mask[J]
    return I[keep].astype(np.int32), J[keep].astype(np.int32)


def dsets(d):
    out = [()]
    for s in range(1, d + 1): out += list(itertools.combinations(range(NG), s))
    return out


class Universe:
    def __init__(self, G, P, I, J, DS):
        self.G, self.P, self.I, self.J, self.DS = G, P, I, J, DS

    def winners(self, B, D):
        g = self.G[B]; ok = np.ones(g.shape, bool)
        for x in D: ok &= g != x
        return np.take_along_axis(self.P[B], ok.argmax(2)[..., None], 2)[..., 0]

    def violations(self, B):
        """Oracle scan: all elements (D, pair) not covered by B."""
        out = []
        for di, D in enumerate(self.DS):
            W = self.winners(list(B), D); sep = (W[:, self.I] != W[:, self.J]).any(0); bad = np.flatnonzero(~sep)
            if bad.size: out.append((di, bad))
        return out

    def fail_profile(self, B):
        """Per pair: smallest |D| that breaks it (-1 if it survives every |D| <= d)."""
        first = np.full(len(self.I), -1)
        for di, D in enumerate(self.DS):
            W = self.winners(list(B), D); bad = ~(W[:, self.I] != W[:, self.J]).any(0)
            sel = bad & (first < 0); first[sel] = len(D)
        return first


def lazy_cover(U, rng, tie_random=False, B0=None, log=None):
    t0 = time.time()
    if B0 is None:
        W0 = U.winners(list(range(nk)), ()); sc = (W0[:, U.I] != W0[:, U.J]).sum(1)
        B0 = [int(rng.choice(np.flatnonzero(sc == sc.max())))] if tie_random else [int(np.argmax(sc))]
    B = list(B0); rounds = []; used = 0
    while True:
        ts = time.time(); V = U.violations(B); nv = sum(len(b) for _, b in V); tscan = time.time() - ts
        if nv == 0:
            rounds.append(dict(violated=0, sampled=0, added=0, scan_s=tscan)); break
        elems = [(di, p) for di, bad in V for p in bad]
        if len(elems) > CAP: elems = [elems[i] for i in rng.choice(len(elems), CAP, replace=False)]
        used += len(elems)
        byD = {}
        for di, p in elems: byD.setdefault(di, []).append(p)
        cand = [b for b in range(nk) if b not in B]; C = np.zeros((len(cand), len(elems)), bool); col = 0
        for di, ps in byD.items():
            ps = np.array(ps); W = U.winners(cand, U.DS[di]); C[:, col:col + len(ps)] = W[:, U.I[ps]] != W[:, U.J[ps]]; col += len(ps)
        left = np.ones(C.shape[1], bool); nb = len(B)
        while left.any():
            g = C[:, left].sum(1)
            if g.max() == 0: raise RuntimeError("uncoverable element: the pool cannot reach the level")
            j = int(rng.choice(np.flatnonzero(g == g.max()))) if tie_random else int(np.argmax(g))
            B.append(cand[j]); left &= ~C[j]
        rounds.append(dict(violated=nv, sampled=len(elems), added=len(B) - nb, scan_s=tscan))
        if log: print(f"   round {len(rounds)}: violated {nv}, active {len(elems)}, |B| {len(B)}", flush=True)
    return B, dict(rounds=rounds, used=used, cover_s=time.time() - t0)


# ---------------------------------------------------------------- cost
def mode_cost(nset, d, seed=0):
    settings = [0] if nset == 1 else [0, 1, 2, 3]
    t0 = time.time(); G, P, thv, phv = precompute(settings, d + 1); tpre = time.time() - t0
    I, J = far_pairs(thv, np.ones(len(thv), bool)); DS = dsets(d)
    U = Universe(G, P, I, J, DS)
    B, info = lazy_cover(U, np.random.default_rng(seed), log=True)
    res = dict(nset=nset, d=d, observers=len(thv), far_pairs=int(len(I)), deletion_sets=len(DS),
               elements=int(len(I)) * len(DS), pre_s=round(tpre, 1), cover_s=round(info["cover_s"], 1),
               rounds=len(info["rounds"]), scanned=int(len(I)) * len(DS) * len(info["rounds"]),
               used=info["used"], used_frac=info["used"] / (len(I) * len(DS)), size=len(B), peak_mb=round(peak_mb()),
               dense_matrix_gb=round(nk * len(I) * len(DS) / 2**30, 1), round_log=info["rounds"], B=B)
    print(json.dumps({k: v for k, v in res.items() if k != "round_log"}), flush=True)
    json.dump(res, open(f"{OUT}/cost_{nset}_{d}.json", "w"), indent=1)


# ---------------------------------------------------------------- shared setup for ablation / curve / ties
def setup():
    cache = f"{OUT}/pre4.npz"
    if os.path.exists(cache):
        z = np.load(cache); G, P, thv, phv = z["G"], z["P"], z["thv"], z["phv"]
    else:
        G, P, thv, phv = precompute([0, 1, 2, 3], 3); np.savez(cache, G=G, P=P, thv=thv, phv=phv)
    allm = np.ones(len(thv), bool)
    I, J = far_pairs(thv, allm)
    Ueval = Universe(G, P, I, J, dsets(2))
    return G, P, thv, phv, Ueval


def summary(Ueval, B, phv, name):
    first = Ueval.fail_profile(B); n = len(first); fail = first >= 0
    r = dict(name=name, size=len(B), fail=int(fail.sum()), rate=1 - fail.mean(), fail_d0=int((first == 0).sum()),
             fail_d1=int((first == 1).sum()), fail_d2=int((first == 2).sum()), pairs=n)
    print(json.dumps(r), flush=True); return r


def mode_ablation():
    G, P, thv, phv, Ueval = setup(); rng = np.random.default_rng(0)
    red = [int(x) for x in np.load("full_grid_saturate_eps3.npy", allow_pickle=True)[1]]
    fixm = phv == 0; allm = np.ones(len(thv), bool); out = {}
    for tag, m, d in (("basic", fixm, 0), ("deletion", fixm, 2), ("uncertainty", allm, 0), ("full", allm, 2)):
        I, J = far_pairs(thv, m); U = Universe(G, P, I, J, dsets(d))
        B, info = lazy_cover(U, np.random.default_rng(0))
        r = summary(Ueval, B, phv, tag); r["B"] = B; r["cover_s"] = info["cover_s"]
        B10 = (B + [b for b in red if b not in B])[:10] if len(B) <= 10 else B
        r10 = summary(Ueval, B10, phv, tag + " @10 (redundancy fill)"); r["at10"] = r10
        out[tag] = r
    # designs reported in the manuscript
    sat = [int(x) for x in np.load("full_grid_saturate_eps3.npy", allow_pickle=True)[0]]
    rob = [int(x) for x in np.load("s4_robust_eps3.npy")]
    out["paper_deletion_fixed"] = summary(Ueval, sat, phv, "paper fixed-model deletion-aware")
    out["paper_full"] = summary(Ueval, rob, phv, "paper uncertainty-aware")
    # decomposition of the failures of the fixed-model design, per setting and over Phi
    first = Ueval.fail_profile(sat); same = phv[Ueval.I] == phv[Ueval.J]
    dec = {}
    for k, nm in enumerate(["fixed413", "const443.7", "coupled", "coupled+10"]):
        m = same & (phv[Ueval.I] == k)
        dec[nm] = dict(pairs=int(m.sum()), d0=int((first[m] == 0).sum()), d1=int((first[m] == 1).sum()),
                       d2=int((first[m] == 2).sum()), keep=int((first[m] < 0).sum()))
    m = ~same; dec["cross"] = dict(pairs=int(m.sum()), d0=int((first[m] == 0).sum()), d1=int((first[m] == 1).sum()),
                                     d2=int((first[m] == 2).sum()), keep=int((first[m] < 0).sum()))
    dec["all"] = dict(pairs=len(first), d0=int((first == 0).sum()), d1=int((first == 1).sum()),
                      d2=int((first == 2).sum()), keep=int((first < 0).sum()))
    print(json.dumps(dec, indent=1), flush=True); out["decomposition_fixed_design"] = dec
    json.dump(out, open(f"{OUT}/ablation.json", "w"), indent=1)


# ---------------------------------------------------------------- information-gain baselines
def partition_entropy(lab):
    c = np.bincount(lab); p = c[c > 0] / len(lab); return float(-(p * np.log(p)).sum())


def target_info(lab, thid):
    """I(theta; cell) for a uniform prior over (theta, m): H(cell) - H(cell | theta)."""
    joint = np.unique(lab * 4096 + thid, return_inverse=True)[1]
    return partition_entropy(lab) + partition_entropy(thid) - partition_entropy(joint)


def info_greedy(G, P, k, obs_mask, kind, rng=None, Dsamp=None, thv=None):
    """kind: 'joint' (entropy of the partition of all observers), 'target' (I(theta; cells), m marginalised),
    'target_del' (target information averaged over sampled deletion sets). Returns order and per-step gains."""
    obs = np.flatnonzero(obs_mask)
    thid = np.unique(thv[obs], return_inverse=True)[1]
    Dlist = [()] if kind != "target_del" else Dsamp
    Ws = []
    for D in Dlist:
        g = G[:, obs, :3]; ok = np.ones(g.shape, bool)
        for x in D: ok &= g != x
        Ws.append(np.take_along_axis(P[:, obs, :3], ok.argmax(2)[..., None], 2)[..., 0])
    labs = [np.zeros(len(obs), np.int64) for _ in Dlist]; B, gains, ties = [], [], []
    cur = 0.0
    for _ in range(k):
        vals = np.full(nk, -np.inf)
        for b in range(nk):
            if b in B: continue
            v = 0.0
            for li, W in enumerate(Ws):
                nl = np.unique(labs[li] * 100003 + W[b], return_inverse=True)[1]
                v += partition_entropy(nl) if kind == "joint" else target_info(nl, thid)
            vals[b] = v / len(Ws)
        best = np.flatnonzero(np.isclose(vals, vals.max(), rtol=0, atol=1e-12))
        b = int(rng.choice(best)) if rng is not None else int(best[0])
        gains.append(float(vals[b] - cur)); ties.append(len(best)); cur = float(vals[b]); B.append(b)
        for li, W in enumerate(Ws): labs[li] = np.unique(labs[li] * 100003 + W[b], return_inverse=True)[1]
    return B, gains, ties


def fail_curve(Ueval, order, kmax=20):
    out = []
    for k in range(1, kmax + 1):
        if k > len(order): out.append(None); continue
        out.append(int((Ueval.fail_profile(order[:k]) >= 0).sum()))
    return out


def mode_curve():
    G, P, thv, phv, Ueval = setup(); res = {}
    red = [int(x) for x in np.load("full_grid_saturate_eps3.npy", allow_pickle=True)[1]]
    rob = [int(x) for x in np.load("s4_robust_eps3.npy")]
    res["proposed"] = fail_curve(Ueval, rob + [b for b in red if b not in rob])
    res["redundancy"] = fail_curve(Ueval, red)
    fixm = phv == 0; allm = np.ones(len(thv), bool)
    rng = np.random.default_rng(1)
    Dsamp = [()] + [tuple(sorted(rng.choice(NG, s, replace=False))) for s in (1, 2) for _ in range(15)]
    for tag, m, kind in (("ig_fixed", fixm, "joint"), ("ig_four", allm, "joint"), ("tig_four", allm, "target"),
                         ("tig_four_del", allm, "target_del")):
        t0 = time.time(); B, gains, ties = info_greedy(G, P, 25, m, kind, Dsamp=Dsamp, thv=thv)
        res[tag] = fail_curve(Ueval, B, 25); res[tag + "_gain"] = gains; res[tag + "_ties"] = ties; res[tag + "_B"] = B
        z = next((i + 1 for i, v in enumerate(res[tag]) if v == 0), None)
        print(f"{tag}: first zero at k={z}; gains {np.round(gains, 4).tolist()}; ties {ties} ({time.time()-t0:.0f}s)", flush=True)
    rng = np.random.default_rng(0); R = []
    for r in range(50):
        perm = [int(x) for x in rng.permutation(nk)[:20]]; R.append(fail_curve(Ueval, perm))
    R = np.array(R, float); res["random_median"] = np.median(R, 0).tolist(); res["random_q"] = np.percentile(R, [25, 75], 0).tolist()
    res["random_zero_any"] = int((R == 0).any(1).sum())
    for k, v in res.items():
        if not k.endswith(("_gain", "_ties", "_B", "_q")): print(k, v, flush=True)
    json.dump(res, open(f"{OUT}/curve.json", "w"), indent=1)


def mode_ties(seed):
    G, P, thv, phv, Ueval = setup(); rng = np.random.default_rng(1000 + seed)
    B, info = lazy_cover(Ueval, rng, tie_random=True)
    assert not Ueval.violations(B)
    allm = np.ones(len(thv), bool)
    Bi, gains, ties = info_greedy(G, P, 25, allm, "joint", rng=np.random.default_rng(2000 + seed), thv=thv)
    c = fail_curve(Ueval, Bi, 25); z = next((i + 1 for i, v in enumerate(c) if v == 0), None)
    r = dict(seed=seed, cover_size=len(B), cover_rounds=len(info["rounds"]), ig_first_zero=z, ig_curve=c)
    print(json.dumps(r), flush=True); json.dump(r, open(f"{OUT}/ties_{seed}.json", "w"))


def mode_curve_part(part):
    """One part of mode_curve, so that parts can run in parallel. Same definitions as mode_curve, except that the
    deletion-sampled target information uses 1 + 10 deletion sets."""
    G, P, thv, phv, Ueval = setup(); res = {}
    red = [int(x) for x in np.load("full_grid_saturate_eps3.npy", allow_pickle=True)[1]]
    rob = [int(x) for x in np.load("s4_robust_eps3.npy")]
    fixm = phv == 0; allm = np.ones(len(thv), bool)
    rng = np.random.default_rng(1)
    Dsamp = [()] + [tuple(sorted(rng.choice(NG, s, replace=False))) for s in (1, 2) for _ in range(5)]
    if part == "base":
        res["proposed"] = fail_curve(Ueval, rob + [b for b in red if b not in rob])
        res["redundancy"] = fail_curve(Ueval, red)
    elif part == "random":
        rng = np.random.default_rng(0); R = []
        for r in range(50):
            perm = [int(x) for x in rng.permutation(nk)[:20]]; R.append(fail_curve(Ueval, perm))
        R = np.array(R, float); res["random_median"] = np.median(R, 0).tolist()
        res["random_q"] = np.percentile(R, [25, 75], 0).tolist(); res["random_zero_any"] = int((R == 0).any(1).sum())
    else:
        m, kind = {"ig_fixed": (fixm, "joint"), "ig_four": (allm, "joint"), "tig_four": (allm, "target"),
                   "tig_four_del": (allm, "target_del")}[part]
        B, gains, ties = info_greedy(G, P, 25, m, kind, Dsamp=Dsamp, thv=thv)
        res[part] = fail_curve(Ueval, B, 25); res[part + "_gain"] = gains; res[part + "_ties"] = ties; res[part + "_B"] = B
    print(json.dumps(res), flush=True)
    json.dump(res, open(f"{OUT}/curve_{part}.json", "w"), indent=1)


def mode_random_chunk(w, nw):
    """Draws w, w+nw, ... of the 50 random permutations of mode_curve_part('random') (same seed and order)."""
    G, P, thv, phv, Ueval = setup(); rng = np.random.default_rng(0)
    perms = [[int(x) for x in rng.permutation(nk)[:20]] for _ in range(50)]
    out = {r: fail_curve(Ueval, perms[r]) for r in range(w, 50, nw)}
    json.dump(out, open(f"{OUT}/random_chunk_{w}.json", "w"))


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "cost": mode_cost(int(sys.argv[2]), int(sys.argv[3]))
    elif m == "ablation": mode_ablation()
    elif m == "curve": mode_curve()
    elif m == "ties": mode_ties(int(sys.argv[2]))
    elif m == "curve_part": mode_curve_part(sys.argv[2])
    elif m == "random_chunk": mode_random_chunk(int(sys.argv[2]), int(sys.argv[3]))
