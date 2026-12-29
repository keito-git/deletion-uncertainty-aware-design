"""TAI revision, extra baselines at eps = 3 nm, |D| <= 2, four SWS2 settings (same universe as s4b_counts.py).
Reuses the precomputation and the exact violation counter of s4b_counts.py (executed up to its design section).
Baselines added:
  random-k            : k backgrounds drawn uniformly (50 draws per k)
  info-greedy (4 set.) : Bayesian-OED-style greedy, uniform prior over all 760 observers of the four settings,
                         deterministic choices -> maximise the entropy of the partition of observers induced by the
                         choices on the selected backgrounds (no deletions considered)
  info-greedy (fixed)  : the same, but observers of the fixed 413 nm setting only (single-model design)
Run from this folder:  python3 t1_baselines.py 3"""
import os, sys
import numpy as np
src = open("s4b_counts.py").read().split("sat, red = np.load")[0]
exec(compile(src, "s4b_counts_prefix", "exec"))

def count_fail(B):
    V = violations(list(B)); bad = np.zeros(len(I), bool)
    for di, b in V:
        bad[b] = True
    return int(bad.sum())

def info_greedy(k, obs_mask):
    W0 = P3[:, :, 0][:, obs_mask]               # winners with all genera, bgs x observers
    lab = np.zeros(W0.shape[1], np.int64); B = []
    for _ in range(k):
        best, bh = None, -1.0
        for b in range(nk):
            if b in B:
                continue
            _, inv = np.unique(lab * 100003 + W0[b], return_inverse=True)
            c = np.bincount(inv); p = c / c.sum(); h = float(-(p * np.log(p)).sum())
            if h > bh:
                best, bh = b, h
        B.append(best); _, lab = np.unique(lab * 100003 + W0[best], return_inverse=True)
    return B

B = [int(x) for x in np.load("s4_robust_eps3.npy")]
print(f"uncertainty-aware (ours) {len(B)}: failing far pairs {count_fail(B)} of {len(I)}", flush=True)
allm = np.ones(no, bool); fixm = phv == 0
for k in (10, 15):
    for tag, m in (("4 settings", allm), ("fixed only", fixm)):
        B = info_greedy(k, m)
        print(f"info-greedy ({tag}) {k}: failing far pairs {count_fail(B)} of {len(I)}; backgrounds {B}", flush=True)
rng = np.random.default_rng(0)
for k in (10, 15, 20):
    f = np.array([count_fail(rng.choice(nk, k, replace=False)) for _ in range(50)])
    print(f"random-{k}: failing far pairs median {np.median(f):.0f}, mean {f.mean():.0f}, min {f.min()}, "
          f"zero in {np.mean(f == 0):.1%} of 50 draws (of {len(I)})", flush=True)
