"""Is discriminability (colour discrimination among wing patches) the same quantity as
identifiability (P(sep) between observers theta and theta+5)? For each theta in both bands, fixed vs coupled
C droplet: (a) median RNL distance among patch pairs (random 400 patches; v1 used fraction > 1 JND, which saturated at 0.99), receptor
quantum catches under a flat illuminant (patch reflectance only); (b) P(sep) of the 5 nm pair (argmax choice
over backgrounds, as in sec.5). Report Spearman correlation across theta."""
import numpy as np
from scipy.stats import spearmanr
from clean_lib import KM
E = KM.E; G = 5.0
rng = np.random.default_rng(0); sub = rng.choice(KM.refl.shape[0], 400, replace=False)
cut = lambda t: 165.3 + 0.673 * t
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
def discrim(S):
    F = np.log(np.clip(KM.refl[sub] @ S, 1e-14, None)); i, j = np.triu_indices(len(F), 1); d = F[i] - F[j]
    x = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", d, E.M, d), 0)); return np.median(x)
for mode in ("fixed", "coupled"):
    rows = []
    for lo, hi in ((357.0, 380.0), (402.0, 426.0)):
        for t in np.arange(lo, hi - G + 1e-9, 2.0):
            la = 413.0 if mode == "fixed" else cut(t); lb = 413.0 if mode == "fixed" else cut(t + G)
            Sa, Sb = S_of(t, la), S_of(t + G, lb)
            ps = np.mean(dists(Sa).argmin(1) != dists(Sb).argmin(1))
            rows.append((t, discrim(Sa), ps))
    R = np.array(rows); u = R[:, 0] < 390
    rho, p = spearmanr(R[:, 1], R[:, 2])
    print(f"{mode}: discrim UVS {R[u,1].mean():.3f} VS {R[~u,1].mean():.3f} (ratio {R[u,1].mean()/R[~u,1].mean():.2f}) | "
          f"P(sep) UVS {R[u,2].mean():.3f} VS {R[~u,2].mean():.3f} (ratio {R[u,2].mean()/R[~u,2].mean():.2f}) | Spearman rho {rho:.2f} p {p:.3f}", flush=True)
    for r in R: print(f"   theta {r[0]:.0f}: discrim {r[1]:.3f} P(sep) {r[2]:.3f}")
