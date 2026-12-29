"""Decompose the coupling effect. 5 nm pairs (t, t+5) every 2 nm in each band, centre m=t+2.5.
A fixed: (t,413) vs (t+5,413).  B pair-midpoint: (t,f(m)) vs (t+5,f(m)) -> only SWS1 differs, C droplet at the
physiological position.  C coupled: (t,f(t)) vs (t+5,f(t+5)).  D droplet-only: (m,f(t)) vs (m,f(t+5)) -> SWS1 same.
f = 165.3 + 0.673*SWS1. Govardovskii A1, blue-tit media. argmax P(sep) and softmax TV (beta 10); absolute values."""
import numpy as np
from clean_lib import KM
E = KM.E; BETA = 10.0; G = 5.0
f = lambda t: 165.3 + 0.673 * t
def S_of(t, lc):
    g = E.govardovskii_a1; M = E.MED
    return np.stack([g(t) * M, g(448.0) * E.oil_t(lc, "C") * M, g(502.0) * E.oil_t(507.0, "Y") * M,
                     g(563.0) * E.oil_t(572.0, "R") * M], axis=1)
def dists(S):
    F = np.log(np.clip(KM.refl @ S, 1e-14, None)); out = np.empty((KM.nk, len(F)))
    for bi in range(KM.nk):
        d = F - np.log(np.clip(KM.bgs[bi][2] @ S, 1e-14, None))
        out[bi] = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", d, E.M, d), 0))
    return out
def sm(D):
    z = -BETA * D; z -= z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)
if __name__ == "__main__":
    COND = {"A_fixed":   lambda t: ((t, 413.0), (t + G, 413.0)),
            "B_midpoint": lambda t: ((t, f(t + G / 2)), (t + G, f(t + G / 2))),
            "C_coupled": lambda t: ((t, f(t)), (t + G, f(t + G))),
            "D_droplet": lambda t: ((t + G / 2, f(t)), (t + G / 2, f(t + G)))}
    per = {}
    for name, fn in COND.items():
        res = {}
        for band, lo, hi in (("UVS", 357.0, 380.0), ("VS", 402.0, 426.0)):
            ps, tv, sepb = [], [], []
            for t in np.arange(lo, hi - G + 1e-9, 2.0):
                (ta, la), (tb, lb) = fn(t)
                Da, Db = dists(S_of(ta, la)), dists(S_of(tb, lb))
                s = Da.argmin(1) != Db.argmin(1); sepb.append(s)
                ps.append(s.mean()); tv.append(np.mean(0.5 * np.abs(sm(Da) - sm(Db)).sum(1)))
            res[band] = (np.mean(ps), np.mean(tv)); per[(name, band)] = np.array(sepb)  # pairs x backgrounds
        u, v = res["UVS"], res["VS"]
        print(f"{name:10s}: P(sep) UVS {u[0]:.3f} VS {v[0]:.3f} ratio {u[0]/v[0]:.2f} | TV UVS {u[1]:.3f} VS {v[1]:.3f} ratio {u[1]/v[1]:.2f}", flush=True)
    np.save("a_decomp_sep.npy", {f"{k[0]}|{k[1]}": v for k, v in per.items()}, allow_pickle=True)
    # bootstrap over backgrounds: interaction log R_A - log R_C, and log R_A - log R_B
    rng = np.random.default_rng(0); nk = KM.nk
    def R(name, idx): return per[(name, "UVS")][:, idx].mean() / per[(name, "VS")][:, idx].mean()
    for a, b in (("A_fixed", "C_coupled"), ("A_fixed", "B_midpoint"), ("B_midpoint", "C_coupled")):
        bs = []
        for _ in range(2000):
            idx = rng.integers(0, nk, nk); bs.append(np.log(R(a, idx)) - np.log(R(b, idx)))
        lo, hi = np.percentile(bs, [2.5, 97.5]); full = np.log(R(a, np.arange(nk))) - np.log(R(b, np.arange(nk)))
        print(f"log R_{a} - log R_{b} = {full:.3f} (background bootstrap 95% CI {lo:.3f} to {hi:.3f})")
    for name in COND:
        bs = [np.log(R(name, rng.integers(0, nk, nk))) for _ in range(2000)]
        print(f"log R {name}: {np.log(R(name, np.arange(nk))):.3f} CI {np.percentile(bs,2.5):.3f} to {np.percentile(bs,97.5):.3f} (ratio CI {np.exp(np.percentile(bs,2.5)):.2f}-{np.exp(np.percentile(bs,97.5)):.2f})")
