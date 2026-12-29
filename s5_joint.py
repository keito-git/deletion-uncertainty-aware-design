"""SATURATE vs deletion-blind redundancy designed AND evaluated on the full
190-observer grid, 323 clean backgrounds, genus deletions |D| <= 2.
Elements = (deletion set D, far observer pair (i,j) with |theta_i-theta_j| > 2 eps)."""
import sys, itertools, importlib.util, io, contextlib, time
import numpy as np
from clean_lib import KM
EPS = float(sys.argv[1]); KMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 80
TH = KM.THETAS; no = len(TH); NG = KM.NG; nk = KM.nk
assert no == 190 and nk == 323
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


COVi = COV  # bool (nk, nD*npairs)
sat, red = [list(x) for x in np.load(f"full_grid_saturate_eps{EPS:g}.npy", allow_pickle=True)]
red_long = None

def rho_d(B):
    cnt = COV[B].sum(0, dtype=np.int32).reshape(nD, npairs)
    return [int(cnt[SZ <= d].min()) for d in range(3)]

def multicover(r, d, k):
    """greedy for rho^(d) >= r: gain = sum over elements with |D|<=d of min(cnt+cov, r) - min(cnt, r)."""
    sel = np.repeat(SZ <= d, npairs) & MASK
    sub = COV[:, sel]; cnt = np.zeros(sub.shape[1], np.int32); chosen = []
    for _ in range(k):
        need = cnt < r
        if not need.any(): break
        gain = (sub & need).sum(1); gain[chosen] = -1
        b = int(np.argmax(gain)); chosen.append(b); cnt += sub[b]
    return chosen

print("rho^(d) for d = 0/1/2  (SATURATE | redundancy)")
for k in (3, 4, 5, 6, 9, 15, 20, 30):
    if k > len(red): break
    rs = rho_d(sat[:k]) if k <= len(sat) else None
    print(f"  k={k:2d}  SAT {rs}  RED {rho_d(red[:k])}", flush=True)
print("\nbackgrounds needed for joint guarantee rho^(d) >= r+1 (survive d genus losses AND r background losses)")
for d in (0, 1, 2):
    for r in (0, 1, 2):
        mc = multicover(r + 1, d, 80)
        ok = rho_d(mc)[d] >= r + 1
        def first_k(seq):
            for k in range(1, len(seq) + 1):
                if rho_d(seq[:k])[d] >= r + 1: return k
            return None
        print(f"  d={d} r={r}: multicover {len(mc) if ok else '>80'} | redundancy {first_k(red) or '>'+str(len(red))} | SATURATE(prefix) {first_k(sat) or '>'+str(len(sat))}", flush=True)
