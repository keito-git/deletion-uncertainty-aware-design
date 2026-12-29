"""SATURATE vs deletion-blind redundancy designed AND evaluated on the full
190-observer grid, 323 clean backgrounds, genus deletions |D| <= 2.
Elements = (deletion set D, far observer pair (i,j) with |theta_i-theta_j| > 2 eps)."""
import sys, itertools, importlib.util, io, contextlib, time
import numpy as np
import os
VARIANT = os.environ.get("VARIANT", "all402")
with contextlib.redirect_stdout(io.StringIO()):
    _sp = importlib.util.spec_from_file_location("kl", "kappa_lib.py"); KM = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(KM)
assert KM.nk == 402
_R = [b[2] for b in KM.bgs]
if VARIANT == "floor1":
    KM.bgs = [tuple(b[:2]) + (np.maximum(b[2], 0.01),) + tuple(b[3:]) for b in KM.bgs]
elif VARIANT == "longzero":     # drop only backgrounds whose longest zero run exceeds 10 nm
    def _run(z):
        r = m = 0
        for v in z:
            r = r + 1 if v else 0; m = max(m, r)
        return m * (KM.WL[1] - KM.WL[0])
    _keep = [i for i, r in enumerate(_R) if _run(r <= 0) <= 10.0]
    KM.bgs = [KM.bgs[i] for i in _keep]; KM.names = [KM.names[i] for i in _keep]; KM.cats = KM.cats[_keep]; KM.nk = len(KM.bgs)
print("variant", VARIANT, "backgrounds", KM.nk, flush=True)
EPS = float(sys.argv[1]); KMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 80
TH = KM.THETAS; no = len(TH); NG = KM.NG; nk = KM.nk
assert no == 190
I, J = np.triu_indices(no, 1); far = np.abs(TH[I] - TH[J]) > 2 * EPS
I, J = I[far], J[far]; npairs = I.size
DS = [()] + [(a,) for a in range(NG)] + list(itertools.combinations(range(NG), 2))
SZ = np.array([len(D) for D in DS]); nD = len(DS)
print(f"eps={EPS}: {npairs} far pairs x {nD} deletion sets = {npairs*nD/1e6:.1f}M elements, {nk} backgrounds", flush=True)
t0 = time.time()
COV = np.zeros((nk, nD * npairs), bool)
Dmask = np.zeros((nD, NG), bool)
for di, D in enumerate(DS): Dmask[di, list(D)] = True
for bi in range(nk):
    g3 = np.empty((no, 3), np.int64); p3 = np.empty((no, 3), np.int64)
    for o in range(no):
        u = KM.utils_for(bi, o); order = np.argsort(-u, kind="stable"); gs, ps = [], []
        for x in order:
            g = int(KM.GID[x])
            if g not in gs:
                gs.append(g); ps.append(int(x))
                if len(gs) == 3: break
        g3[o], p3[o] = gs, ps
    ok = ~Dmask[:, g3]                       # (nD, no, 3)
    W = p3[None, np.arange(no), ok.argmax(2)] if False else np.take_along_axis(
        np.broadcast_to(p3, (nD, no, 3)), ok.argmax(2)[..., None], 2)[..., 0]   # (nD, no)
    COV[bi] = (W[:, I] != W[:, J]).ravel()
    if (bi + 1) % 50 == 0: print(f"  built {bi+1}/{nk} ({time.time()-t0:.0f}s)", flush=True)
SEP0 = COV[:, :npairs].astype(np.int64)
allcov = COV.any(0).reshape(nD, npairs)
print("pool feasibility (all 323): L>=0/1/2 achievable:", [bool(allcov[SZ <= d].all()) for d in range(3)], flush=True)
MASK = allcov.ravel()   # only coverable elements count

def greedy(k):
    chosen, cur = [], np.zeros(COV.shape[1], bool)
    for _ in range(k):
        gain = (COV & ~cur & MASK).sum(1); gain[chosen] = -1
        b = int(np.argmax(gain)); chosen.append(b); cur |= COV[b]
        if not (MASK & ~cur).any(): break
    return chosen

def redundancy(k):
    chosen, cnt, r = [], np.zeros(npairs, np.int64), 1
    for _ in range(k):
        while (cnt >= r).all(): r += 1
        gain = (np.minimum(cnt[None, :] + SEP0, r) - np.minimum(cnt, r)[None, :]).sum(1); gain[chosen] = -1
        b = int(np.argmax(gain)); chosen.append(b); cnt += SEP0[b]
    return chosen

def level(B):
    c = COV[B].any(0).reshape(nD, npairs); L = -1
    for d in range(3):
        if c[SZ <= d].all(): L = d
        else: break
    return L

def frac(B):
    c = COV[B].any(0).reshape(nD, npairs)
    return [c[SZ <= d].mean() for d in range(3)]

sat = greedy(KMAX); red = redundancy(KMAX)
print(f"greedy done ({time.time()-t0:.0f}s); SATURATE length {len(sat)}", flush=True)
for name, seq in (("SATURATE", sat), ("redundancy", red)):
    need = {}
    for k in range(1, len(seq) + 1):
        L = level(seq[:k])
        for d in range(L + 1): need.setdefault(d, k)
    print(f"  {name:10s} min k for L>=0/1/2: " + "/".join(str(need.get(d, f'>{len(seq)}')) for d in range(3)), flush=True)
print("   k | rho sat/red | L sat/red | covered fraction d<=2 sat/red")
for k in (3, 5, 8, 11, 15, 20, 30, 40, 60, 80):
    if k > min(len(sat), len(red)): break
    print(f"  {k:2d} | {int(SEP0[sat[:k]].sum(0).min()):3d} / {int(SEP0[red[:k]].sum(0).min()):3d} | {level(sat[:k]):2d} / {level(red[:k]):2d} | {frac(sat[:k])[2]:.5f} / {frac(red[:k])[2]:.5f}", flush=True)
np.save(f"full_grid_saturate_{VARIANT}_eps{EPS:g}.npy", np.array([sat, red], dtype=object), allow_pickle=True)
print("SATURATE picks:", [KM.names[b] for b in sat[:15]])
