"""Mechanism check: coupling raises the number of backgrounds that separate a far
pair, yet the fixed-model design loses its guarantee. Hypothesis: coupling changes WHICH backgrounds separate a pair,
so the separating sets under the fixed (A, SWS2 droplet 413 nm) and coupled (C, droplet = fit(theta)) models overlap
little for the pairs that fail.

Same far pairs as the design analysis: 0.25 nm grid (190 theta), eps = 3 nm, pairs within one model.
S_A(p), S_C(p): backgrounds (of 323) on which pair p chooses different patches with the full pool (no deletion).
Groups by the fixed-model design (6 backgrounds, L >= 2 under the fixed model) evaluated under coupling:
  fail0  = no design background separates the pair even with no deletion
  failD  = separated with no deletion, but some deletion of <= 2 genera breaks it
  kept   = guarantee kept for all deletions of <= 2 genera
"""
import sys, itertools, time
import numpy as np
from clean_lib import KM

E = KM.E; EPS = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
NG = KM.NG; GID = KM.GID; nk = KM.nk; TH = KM.THETAS
fit = lambda t: 165.3 + 0.673 * t
PHIF = {"A": lambda t: 413.0, "C": fit}
t0 = time.time()
G3 = {}; P3 = {}
for m, ph in PHIF.items():
    g3 = np.empty((nk, len(TH), 3), np.int16); p3 = np.empty((nk, len(TH), 3), np.int32)
    for oi, t in enumerate(TH):
        fx = list(E.FIXED); fx[0] = E.govardovskii_a1(448.0) * E.oil_t(ph(t), "C") * E.MED
        S = np.stack([E.govardovskii_a1(t) * E.MED] + fx, axis=1); F = np.log(np.clip(KM.refl @ S, 1e-14, None))
        for bi in range(nk):
            d = F - np.log(np.clip(KM.bgs[bi][2] @ S, 1e-14, None)); u = -np.einsum("ni,ij,nj->n", d, E.M, d)
            gs, ps = [], []
            for x in np.argsort(-u):
                g = int(GID[x])
                if g not in gs:
                    gs.append(g); ps.append(int(x))
                    if len(gs) == 3: break
            g3[bi, oi], p3[bi, oi] = gs, ps
    G3[m], P3[m] = g3, p3
print(f"eps={EPS}: winners for {len(TH)} observers x {nk} backgrounds x 2 models ({time.time()-t0:.0f}s)", flush=True)

I, J = np.triu_indices(len(TH), 1); far = np.abs(TH[I] - TH[J]) > 2 * EPS; I, J = I[far], J[far]
npair = len(I); VS = (TH[I] > 390) & (TH[J] > 390); UV = (TH[I] < 390) & (TH[J] < 390)
DS = [()] + [(a,) for a in range(NG)] + list(itertools.combinations(range(NG), 2))
print(f"{npair} far pairs per model ({VS.sum()} VS-VS, {UV.sum()} UVS-UVS, {npair-VS.sum()-UV.sum()} mixed)", flush=True)

def winners(m, B, D):
    g = G3[m][B]; ok = np.ones(g.shape, bool)
    for x in D: ok &= g != x
    return np.take_along_axis(P3[m][B], ok.argmax(2)[..., None], 2)[..., 0]

allB = list(range(nk))
SEP = {m: (winners(m, allB, ())[:, I] != winners(m, allB, ())[:, J]) for m in PHIF}   # (nk, npair) bool
nA, nC = SEP["A"].sum(0), SEP["C"].sum(0); inter = (SEP["A"] & SEP["C"]).sum(0); union = (SEP["A"] | SEP["C"]).sum(0)

sat, red = np.load(f"full_grid_saturate_eps{EPS:g}.npy", allow_pickle=True); sat = [int(x) for x in sat]
def status(m, B):
    fail0 = ~(winners(m, B, ())[:, I] != winners(m, B, ())[:, J]).any(0)
    failany = fail0.copy()
    for D in DS[1:]:
        W = winners(m, B, D); failany |= ~(W[:, I] != W[:, J]).any(0)
    return fail0, failany
fA0, fAany = status("A", sat); fC0, fCany = status("C", sat)
print(f"fixed design ({len(sat)} bg) under fixed: fail any {fAany.sum()}; under coupling: fail0 {fC0.sum()}, fail any {fCany.sum()}", flush=True)
grp = np.where(fC0, "fail0", np.where(fCany, "failD", "kept"))

# design-level retention: design backgrounds separating the pair under A that still separate it under C
dA = SEP["A"][sat].sum(0); dC = SEP["C"][sat].sum(0); dAC = (SEP["A"][sat] & SEP["C"][sat]).sum(0)

def summ(mask, tag):
    n = mask.sum()
    if n == 0: print(f"  {tag}: n=0"); return
    ok = mask & (nA > 0); okd = mask & (dA > 0)
    print(f"  {tag:22s} n={n:5d} | |S_A| {np.median(nA[mask]):5.0f} (mean {nA[mask].mean():5.1f}) | |S_C| {np.median(nC[mask]):5.0f} (mean {nC[mask].mean():5.1f})"
          f" | |S_C|>|S_A| {np.mean(nC[mask] > nA[mask]):.2f} | retention {np.median(inter[ok]/nA[ok]):.2f} (mean {np.mean(inter[ok]/nA[ok]):.2f}, n0={n-ok.sum()})"
          f" | Jaccard {np.median(inter[mask]/np.maximum(union[mask],1)):.2f} (mean {np.mean(inter[mask]/np.maximum(union[mask],1)):.2f})"
          f" | design sep A {dA[mask].mean():.2f} C {dC[mask].mean():.2f} both {dAC[mask].mean():.2f} | design retention {np.mean(dAC[okd]/dA[okd]):.2f}", flush=True)

print("\nAll far pairs within one model, by status of the fixed-model design under coupling:")
for g in ("fail0", "failD", "kept"): summ(grp == g, g)
summ(np.ones(npair, bool), "all")
print("\nVS-VS pairs only:")
for g in ("fail0", "failD", "kept"): summ((grp == g) & VS, g)
print("\nUVS-UVS pairs only:")
for g in ("fail0", "failD", "kept"): summ((grp == g) & UV, g)

# matched comparison: within bins of |S_C|, does overlap separate failing from kept pairs?
print("\nWithin bins of |S_C| (VS-VS pairs): failing (fail0+failD) vs kept")
fail = grp != "kept"; jac = inter / np.maximum(union, 1); ret = np.where(nA > 0, inter / np.maximum(nA, 1), np.nan)
edges = np.quantile(nC[VS], [0, .2, .4, .6, .8, 1.0])
for lo, hi in zip(edges[:-1], edges[1:]):
    b = VS & (nC >= lo) & (nC <= hi)
    f, k = b & fail, b & ~fail
    if f.sum() and k.sum():
        print(f"  |S_C| {lo:4.0f}-{hi:4.0f}: fail n={f.sum():4d} Jaccard {jac[f].mean():.2f} retention {np.nanmean(ret[f]):.2f} | kept n={k.sum():5d} Jaccard {jac[k].mean():.2f} retention {np.nanmean(ret[k]):.2f}")
    else:
        print(f"  |S_C| {lo:4.0f}-{hi:4.0f}: fail n={f.sum()} kept n={k.sum()}")

# logistic regression of failure on |S_C| and Jaccard (VS-VS pairs), standardized
from scipy.optimize import minimize
X = np.column_stack([np.ones(VS.sum()), (nC[VS]-nC[VS].mean())/nC[VS].std(), (jac[VS]-jac[VS].mean())/jac[VS].std()]); y = fail[VS].astype(float)
nll = lambda w: np.sum(np.logaddexp(0, X @ w) - y * (X @ w))
w = minimize(nll, np.zeros(3), method="BFGS").x
print(f"\nlogit(fail) on standardized |S_C| and Jaccard, VS-VS pairs: intercept {w[0]:.2f}, |S_C| {w[1]:.2f}, Jaccard {w[2]:.2f}")
from scipy.stats import spearmanr, mannwhitneyu
print(f"Mann-Whitney Jaccard fail vs kept (VS-VS): p = {mannwhitneyu(jac[VS & fail], jac[VS & ~fail]).pvalue:.2e}")
print(f"Mann-Whitney |S_C| fail vs kept (VS-VS): p = {mannwhitneyu(nC[VS & fail], nC[VS & ~fail]).pvalue:.2e}")
np.savez(f"m_overlap_eps{EPS:g}.npz", I=I, J=J, nA=nA, nC=nC, inter=inter, union=union, grp=grp, dA=dA, dC=dC, dAC=dAC)
