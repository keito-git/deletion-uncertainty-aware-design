"""Does the choice of reference species flip the asymmetry? Condition A with the C droplet fixed
at 413 nm (blue tit, UVS-typical) vs 443.7 nm (VS-typical constant used in H3) vs coupled. 5 nm pairs every 2 nm,
323 clean backgrounds, argmax P(sep); background bootstrap (2000, seed 0) CI of the UVS/VS ratio and of log-ratio differences."""
import numpy as np
from a_decomp_mod import S_of, dists, f, G
from clean_lib import KM
COND = {"fixed413": lambda t: ((t, 413.0), (t + G, 413.0)),
        "fixed443.7": lambda t: ((t, 443.7), (t + G, 443.7)),
        "coupled": lambda t: ((t, f(t)), (t + G, f(t + G)))}
per = {}
for name, fn in COND.items():
    for band, lo, hi in (("UVS", 357.0, 380.0), ("VS", 402.0, 426.0)):
        rows = []
        for t in np.arange(lo, hi - G + 1e-9, 2.0):
            (ta, la), (tb, lb) = fn(t)
            rows.append(dists(S_of(ta, la)).argmin(1) != dists(S_of(tb, lb)).argmin(1))
        per[(name, band)] = np.array(rows)
rng = np.random.default_rng(0); nk = KM.nk
def R(n, idx): return per[(n, "UVS")][:, idx].mean() / per[(n, "VS")][:, idx].mean()
full = np.arange(nk); boots = [rng.integers(0, nk, nk) for _ in range(2000)]
for n in COND:
    bs = [R(n, i) for i in boots]
    print(f"{n:11s}: UVS {per[(n,'UVS')].mean():.3f} VS {per[(n,'VS')].mean():.3f} ratio {R(n, full):.2f} (CI {np.percentile(bs,2.5):.2f}-{np.percentile(bs,97.5):.2f})", flush=True)
for a, b in (("fixed413", "fixed443.7"), ("fixed443.7", "coupled"), ("fixed413", "coupled")):
    bs = [np.log(R(a, i)) - np.log(R(b, i)) for i in boots]
    print(f"log R_{a} - log R_{b} = {np.log(R(a, full)) - np.log(R(b, full)):.3f} (CI {np.percentile(bs,2.5):.3f} to {np.percentile(bs,97.5):.3f})", flush=True)
