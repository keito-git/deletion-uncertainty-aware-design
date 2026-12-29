"""Observation-loss robustness rho versus choice-loss robustness,
at matched budget k, for eps = 1, 3, 5 nm, under worst-case and random genus loss.

rho_eps(B)  = min over far pairs of #backgrounds in B that separate the pair
              (= backgrounds that must be lost to lose identification)
L(B)        = largest d <= 2 such that no deletion of d genera collapses any far pair
P_rand(m)   = probability that, after deleting m genera uniformly at random, every far
              pair is still separated by some background in B   (m = 2, 4; 2000 draws)
Designs: SATURATE (greedy cover of U_<=2) and deletion-blind redundancy.
Tables come from s6_saturate.py's table-building part, loading data via kappa_lib.py so
that kappa_multi.py's experiment is not re-run.
"""
import sys
import numpy as np

EPS = float(sys.argv[1])
src = open("s6_saturate.py").read()
head = src[: src.index("sat = greedy(MASK, KMAX)")].replace('"kappa_multi.py"', '"kappa_lib.py"')
load = "_s.loader.exec_module(KM)\n"
assert head.count(load) == 1
head = head.replace(load, load + ("_flag = np.load('bg_zero_flag.npy')\n"
    "_keep = np.flatnonzero(~_flag)\n"
    "KM.bgs = [KM.bgs[i] for i in _keep]\n"
    "KM.names = [KM.names[i] for i in _keep]\n"
    "KM.cats = KM.cats[_keep]\n"
    "KM.nk = len(KM.bgs)\n"))
if "import numpy as np" not in head.split(load)[0]:
    head = "import numpy as np\n" + head
ns = {"__name__": "s6tables"}; sys.argv = ["s6_saturate.py", str(EPS)]
exec(compile(head, "s6_saturate.py", "exec"), ns)
COV, DSETS, PAIRS, greedy, MASK = ns["COV"], ns["DSETS"], ns["PAIRS"], ns["greedy"], ns["MASK"]
KM, OBS, nk, no = ns["KM"], ns["OBS"], ns["nk"], ns["no"]
assert nk == 323, nk
npairs, nD = len(PAIRS), len(DSETS)
SIZE = np.array([len(D) for D in DSETS])
SEP0 = COV[:, :npairs].astype(np.int64)
MREAND = 4

# top-(MREAND+1) genera per (background, observer) for random-loss evaluation
TG = np.empty((nk, no, MREAND + 1), np.int64); TP = np.empty_like(TG)
for bi in range(nk):
    for o in range(no):
        u = KM.utils_for(bi, int(OBS[o])); order = np.argsort(-u, kind="stable")
        g_, p_ = [], []
        for x in order:
            g = int(KM.GID[x])
            if g not in g_:
                g_.append(g); p_.append(int(x))
                if len(g_) == MREAND + 1: break
        TG[bi, o], TP[bi, o] = g_, p_

def redundancy(k):
    chosen, cnt, r = [], np.zeros(npairs, np.int64), 1
    for _ in range(k):
        while (cnt >= r).all(): r += 1
        gain = (np.minimum(cnt[None, :] + SEP0, r) - np.minimum(cnt, r)[None, :]).sum(1)
        gain[chosen] = -1
        b = int(np.argmax(gain)); chosen.append(b); cnt += SEP0[b]
    return chosen

def level(B):
    c = COV[B].any(0).reshape(nD, npairs)
    L = -1
    for d in range(3):
        if c[SIZE <= d].all(): L = d
        else: break
    return L

rng = np.random.default_rng(11)
DRAWS = {m: [set(rng.choice(KM.NG, m, replace=False).tolist()) for _ in range(2000)] for m in (2, 4)}

def p_rand(B, m):
    ok = 0
    for D in DRAWS[m]:
        alive = np.ones((len(B), no), np.int64)
        win = np.empty((len(B), no), np.int64)
        for t, bi in enumerate(B):
            for o in range(no):
                for g, p in zip(TG[bi, o], TP[bi, o]):
                    if g not in D: win[t, o] = p; break
        sep = np.zeros(npairs, bool)
        for pi, (a, b) in enumerate(PAIRS):
            sep[pi] = (win[:, a] != win[:, b]).any()
        ok += int(sep.all())
    return ok / len(DRAWS[m])

sat, red = greedy(MASK, 30), redundancy(30)
print(f"\n=== eps = {EPS} nm, {npairs} far pairs ===")
print("  k | rho  sat/red | worst-case level L sat/red | P(all pairs survive) rand m=2 sat/red | m=4 sat/red")
for k in (3, 5, 8, 11, 15, 20, 30):
    S, R = sat[:k], red[:k]
    rs, rr = int(SEP0[S].sum(0).min()), int(SEP0[R].sum(0).min())
    print(f" {k:2d} | {rs:3d} / {rr:3d}   | {level(S):2d} / {level(R):2d}"
          f"                    | {p_rand(S, 2):.4f} / {p_rand(R, 2):.4f}"
          f"                  | {p_rand(S, 4):.4f} / {p_rand(R, 4):.4f}", flush=True)
