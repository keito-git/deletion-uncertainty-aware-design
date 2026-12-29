"""t3: budgets 16-19 (copy of t2). t2: budget needed by the information-gain greedy to reach zero failures (prefix copied from t1).
TAI revision, extra baselines at eps = 3 nm, |D| <= 2, four SWS2 settings (same universe as s4b_counts.py).
Reuses the precomputation and the exact violation counter of s4b_counts.py (executed up to its design section).
Baselines added:
  random-k            : k backgrounds drawn uniformly (50 draws per k)
  info-greedy (4 set.) : Bayesian-OED-style greedy, uniform prior over all 760 observers of the four settings,
                         deterministic choices -> maximise the entropy of the partition of observers induced by the
                         choices on the selected backgrounds (no deletions considered)
  info-greedy (fixed)  : the same, but observers of the fixed 413 nm setting only (single-model design)
Run from this folder:  python3 t3_infogreedy_budget_16_19.py 3"""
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

allm = np.ones(no, bool); fixm = phv == 0
for tag, m in (("4 settings", allm), ("fixed only", fixm)):
    B = info_greedy(19, m)
    for k in (16, 17, 18, 19):
        print(f"info-greedy ({tag}) {k}: failing far pairs {count_fail(B[:k])} of {len(I)}", flush=True)
