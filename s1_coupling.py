"""Physiological coupling of SWS1 with the SWS2 (C-type) oil droplet.
Relation fitted by OLS to Toomey et al. 2016 eLife Supplementary file 2 (18 species):
  C lcut = 165.3 + 0.673 * SWS1 lmax ;  SWS2 lmax = 381.4 + 0.171 * SWS1 lmax.
Modes (5 nm pairs every 2 nm, 323 clean backgrounds, argmax and softmax beta=10):
  fixed      blue tit SWS2 (448 nm, C 413) for every observer                [condition 1]
  cut+D      C lcut shifted by D nm only, opsin fixed (all observers)          [condition 3]
  bandcut    C lcut = fit(band midpoint) held fixed within band                 [VS bird with VS-typical droplet]
  coupled    C lcut = fit(theta) per observer (droplet moves with SWS1)        [condition 4]
  coupled2   C lcut and SWS2 lmax = fit(theta) per observer"""
import sys
import numpy as np
from clean_lib import KM
E = KM.E; G = 5.0; BETA = 10.0
cut = lambda t: 165.3 + 0.673 * t; sws2 = lambda t: 381.4 + 0.171 * t
def S_of(t, lm2, lc2):
    fx = list(E.FIXED); fx[0] = E.govardovskii_a1(lm2) * E.oil_t(lc2, "C") * E.MED
    return np.stack([E.govardovskii_a1(t) * E.MED] + fx, axis=1)
def dists(S):
    F = np.log(np.clip(KM.refl @ S, 1e-14, None)); out = np.empty((KM.nk, len(F)))
    for bi in range(KM.nk):
        d = F - np.log(np.clip(KM.bgs[bi][2] @ S, 1e-14, None))
        out[bi] = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", d, E.M, d), 0))
    return out
def sm(D):
    z = -BETA * D; z -= z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)
def params(mode, t, mid):
    if mode == "fixed": return 448.0, 413.0
    if mode.startswith("cut+"): return 448.0, 413.0 + float(mode[4:])
    if mode == "bandcut": return 448.0, cut(mid)
    if mode == "coupled": return 448.0, cut(t)
    if mode == "coupled2": return sws2(t), cut(t)
for mode in sys.argv[1].split(","):
    out = []
    for lo, hi in ((357.0, 380.0), (402.0, 426.0)):
        mid = (lo + hi) / 2; ps, tv = [], []
        for t in np.arange(lo, hi - G + 1e-9, 2.0):
            Da = dists(S_of(t, *params(mode, t, mid))); Db = dists(S_of(t + G, *params(mode, t + G, mid)))
            ps.append(np.mean(Da.argmin(1) != Db.argmin(1))); tv.append(np.mean(0.5 * np.abs(sm(Da) - sm(Db)).sum(1)))
        out.append((np.mean(ps), np.mean(tv)))
    (pu, tu), (pv, tv_) = out
    print(f"{mode:9s}: P(sep) UVS {pu:.3f} VS {pv:.3f} diff {pu-pv:+.3f} ratio {pu/pv:.2f} | TV(b=10) UVS {tu:.4f} VS {tv_:.4f} ratio {tu/tv_:.2f}", flush=True)
