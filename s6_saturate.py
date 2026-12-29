"""S6: SATURATE versus the alternatives for deletion-robust background design.

Reduction (see the Krause et al. 2008 reading note, section 3.1).  An element is
u = (i, j, D): a pair of observers more than 2*eps apart, and a set D of at most
DMAX deleted genera.  A background b covers u when, on the surviving candidates
X \\ D, the two observers' best candidates differ.  The objective

    F_u(B) = 1[ some b in B covers u ]

is a monotone submodular coverage function, so max_{|B|<=k} min_u F_u(B) is an
RSOS instance.  With 0/1 objectives SATURATE's truncated average is c times the
covered fraction, and its inner GPC step is the greedy set-cover algorithm; with
alpha = 1 (as in Krause et al.'s experiments) SATURATE is greedy set cover.

Designs compared at every budget k:
  saturate      greedy cover of U_DMAX (all deletions |D| <= DMAX)
  no-deletion   greedy cover of U_0 only (pairs, no deletion), then by U_DMAX
                once U_0 is covered -- the design that ignores loss of genera
  individual    the k backgrounds that cover the most elements of U_DMAX on
                their own, ranked independently (no interaction)
  random        mean over RAND draws

Reported per k: the fraction of U_d covered for d = 0, 1, 2, and the robustness
level L(B) = the largest d <= DMAX with U_d fully covered (-1 if not even U_0).

Only |D| <= 2 is needed, so after deleting D the best surviving genus is among
each (background, observer)'s top DMAX + 1 genera.  Those are precomputed.
"""
import importlib.util
import itertools
import sys

import numpy as np

_s = importlib.util.spec_from_file_location("km", "kappa_multi.py")
KM = importlib.util.module_from_spec(_s)
_s.loader.exec_module(KM)

GID, N, NG, THETAS = KM.GID, KM.N, KM.NG, KM.THETAS
nk = len(KM.bgs)
DMAX = 2
EPS = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
KMAX = 12
RAND = 50

# 24 observers: 12 evenly spaced in each physiological band.
uvs = np.flatnonzero(THETAS <= 380.0)
vs = np.flatnonzero(THETAS >= 402.0)
OBS = np.concatenate([uvs[np.linspace(0, uvs.size - 1, 12).round().astype(int)],
                      vs[np.linspace(0, vs.size - 1, 12).round().astype(int)]])
no = OBS.size
th = THETAS[OBS]
PAIRS = [(a, b) for a in range(no) for b in range(a + 1, no)
         if abs(th[a] - th[b]) > 2 * EPS]
print(f"eps = {EPS} nm, {no} observers, {len(PAIRS)} far pairs, "
      f"{nk} backgrounds, {NG} genera", flush=True)

# Top (DMAX+1) genera and each genus's best patch, per (background, observer).
TOPG = np.empty((nk, no, DMAX + 1), np.int64)
TOPP = np.empty((nk, no, DMAX + 1), np.int64)
for bi in range(nk):
    for o in range(no):
        u = KM.utils_for(bi, int(OBS[o]))
        order = np.argsort(-u, kind="stable")
        got_g, got_p = [], []
        for x in order:
            g = int(GID[x])
            if g not in got_g:
                got_g.append(g)
                got_p.append(int(x))
                if len(got_g) == DMAX + 1:
                    break
        TOPG[bi, o] = got_g
        TOPP[bi, o] = got_p
print("winner tables built", flush=True)

# Deletion sets that can matter: only genera that appear in some top list.
relevant = sorted(set(TOPG.ravel().tolist()))
DSETS = [()]
for d in range(1, DMAX + 1):
    DSETS += list(itertools.combinations(relevant, d))
DSIZE = np.array([len(D) for D in DSETS])
print(f"{len(relevant)} genera ever in a top-{DMAX + 1} list; "
      f"{len(DSETS)} deletion sets of size <= {DMAX}", flush=True)


def winner(bi, o, D):
    for g, p in zip(TOPG[bi, o], TOPP[bi, o]):
        if g not in D:
            return p
    return -1                      # unreachable for |D| <= DMAX


# Coverage matrix: COV[b] is a boolean vector over elements (D-major, pair-minor).
ne = len(DSETS) * len(PAIRS)
COV = np.zeros((nk, ne), bool)
for bi in range(nk):
    for di, D in enumerate(DSETS):
        Ds = set(D)
        w = [winner(bi, o, Ds) for o in range(no)]
        base = di * len(PAIRS)
        for pi, (a, b) in enumerate(PAIRS):
            if w[a] != w[b]:
                COV[bi, base + pi] = True
ELEM_D = np.repeat(DSIZE, len(PAIRS))
coverable = COV.any(axis=0)
print(f"{ne} elements; coverable by the full pool: "
      + ", ".join(f"d={d}: {coverable[ELEM_D == d].mean():.4f}"
                  for d in range(DMAX + 1)), flush=True)
# Elements no background covers can never be covered; drop them from scoring so
# that "fully covered" means "as covered as the pool allows".
MASK = coverable


def score(B):
    c = COV[list(B)].any(axis=0) if len(B) else np.zeros(ne, bool)
    frac = [float(c[MASK & (ELEM_D == d)].mean()) for d in range(DMAX + 1)]
    L = -1
    for d in range(DMAX + 1):
        if c[MASK & (ELEM_D <= d)].all():
            L = d
        else:
            break
    return frac, L


def greedy(weight_mask, k):
    chosen, cur = [], np.zeros(ne, bool)
    for _ in range(k):
        gain = (COV & ~cur & weight_mask).sum(axis=1)
        gain[chosen] = -1
        b = int(np.argmax(gain))
        chosen.append(b)
        cur |= COV[b]
    return chosen


def greedy_lex(k):
    """Cover U_0 first; once U_0 is covered, continue on U_DMAX."""
    chosen, cur = [], np.zeros(ne, bool)
    m0 = MASK & (ELEM_D == 0)
    for _ in range(k):
        target = m0 if not cur[m0].all() else MASK
        gain = (COV & ~cur & target).sum(axis=1)
        gain[chosen] = -1
        b = int(np.argmax(gain))
        chosen.append(b)
        cur |= COV[b]
    return chosen


sat = greedy(MASK, KMAX)
nod = greedy_lex(KMAX)
ind_rank = np.argsort(-(COV & MASK).sum(axis=1), kind="stable")[:KMAX].tolist()
rng = np.random.default_rng(7)

print("\n  k | design       | covered d=0   d=1     d=2   | level L")
results = []
for k in range(1, KMAX + 1):
    rows = [("saturate", sat[:k]), ("no-deletion", nod[:k]),
            ("individual", ind_rank[:k])]
    for name, B in rows:
        fr, L = score(B)
        results.append((k, name, *fr, L))
        print(f" {k:2d} | {name:12s} |       {fr[0]:.4f}  {fr[1]:.4f}  {fr[2]:.4f} | {L:2d}")
    rf, rL = [], []
    for _ in range(RAND):
        fr, L = score(rng.choice(nk, size=k, replace=False).tolist())
        rf.append(fr)
        rL.append(L)
    rf = np.mean(rf, axis=0)
    results.append((k, "random", *rf, float(np.mean(rL))))
    print(f" {k:2d} | {'random':12s} |       {rf[0]:.4f}  {rf[1]:.4f}  {rf[2]:.4f} | "
          f"{np.mean(rL):5.2f} (mean)")

# Smallest k reaching full coverage of U_d, per design (greedy run to the end).
print("\nsmallest budget k that covers U_d completely (as far as the pool allows):")
full_sat = greedy(MASK, nk)
full_nod = greedy_lex(nk)
full_ind = np.argsort(-(COV & MASK).sum(axis=1), kind="stable").tolist()
for name, seq in (("saturate", full_sat), ("no-deletion", full_nod),
                  ("individual", full_ind)):
    need = []
    cur = np.zeros(ne, bool)
    marks = {}
    for t, b in enumerate(seq, 1):
        cur |= COV[b]
        for d in range(DMAX + 1):
            if d not in marks and cur[MASK & (ELEM_D <= d)].all():
                marks[d] = t
        if len(marks) == DMAX + 1:
            break
    print(f"  {name:12s} " + "  ".join(f"d<={d}: {marks.get(d, '>' + str(nk))}"
                                     for d in range(DMAX + 1)))

cats = KM.cats
print("\ncategories of the first 8 SATURATE picks:",
      [str(cats[b]) for b in sat[:8]])
print("names:", [KM.names[b] for b in sat[:8]])
np.save(f"s6_saturate_eps{EPS:g}.npy", np.array(results, dtype=object),
        allow_pickle=True)
