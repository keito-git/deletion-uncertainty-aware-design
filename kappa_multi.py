"""Deletion resistance of a whole observation environment.

A design is a set B of backgrounds, and a genus that disappears is gone from
every background at once.  So the resistance of B is not any function of the
per-background kappa values.  We define

    kappa_B(i,j) = min |D| such that in every b in B the two observers share a
                   maximiser over the surviving candidates X \\ D.

Lower bound.  Destroying B requires destroying each b, so

    kappa_B(i,j) >= max_{b in B} kappa_b(i,j).

There is no matching sum upper bound: the deletion sets that destroy two
backgrounds separately can delete each other's intended surviving winner.  This
script measures how far kappa_B actually rises above the lower bound, which is
exactly the claim that individually fragile backgrounds can combine into
a resistant environment when they depend on different genera.

Exact search .  If no candidate is deleted from a background
whose two winners differ, those winners stay and the background keeps
separating, so every solution deletes the group of one of the two current
winners.  Branching on that choice gives a binary tree of depth d, and iterative
deepening returns the exact kappa_B.  Deletion is by whole group, so the budget
counts genera (or patches), matching the biology: a genus goes extinct, not a
wing patch.
"""
import csv
import glob
import importlib.util
import os
import re
import sys

import numpy as np

_s = importlib.util.spec_from_file_location("env3", "env3.py")
E = importlib.util.module_from_spec(_s)
_s.loader.exec_module(E)
WL = E.WL


def load_with_taxa(spec_dir):
    rows, genus = [], []
    for path in sorted(glob.glob(os.path.join(spec_dir, "*_reflectance.csv"))):
        base = os.path.basename(path)
        parts = base.split("__")
        sp = parts[1] if len(parts) > 1 else base[:12]
        with open(path, newline="", encoding="utf-8-sig") as fh:
            table = list(csv.reader(fh))
        if len(table) < 2:
            continue
        header, body = table[0], table[1:]
        try:
            wl = np.array([float(r[0]) for r in body])
        except (ValueError, IndexError):
            continue
        for col in range(1, len(header)):
            if not header[col].strip('"').endswith("_s"):
                continue
            try:
                vals = np.array([float(r[col]) for r in body])
            except (ValueError, IndexError):
                continue
            y = np.interp(WL, wl, vals, left=np.nan, right=np.nan)
            if np.isnan(y).any():
                continue
            rows.append(np.clip(y, 0.0, None) / 100.0)
            genus.append(sp.split("_")[0])
    return np.array(rows), np.array(genus)


refl, genus = load_with_taxa(os.environ.get("SPEC_DIR", "data/butterflies"))
N = refl.shape[0]
guniq = {v: i for i, v in enumerate(sorted(set(genus)))}
GID = np.array([guniq[v] for v in genus], np.int64)
NG = len(guniq)

bgs_all = E.load_backgrounds(os.environ.get("BG_DIR", "data/backgrounds"))
files = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(os.environ.get("BG_DIR", "data/backgrounds"), "*.csv")))
         if "__MACOSX__" not in p and "histogram" not in p]
keep, seen, cats, names = [], set(), [], []
for i, nm in enumerate(files):
    m = re.search(r"samples__(\d+)_([A-Za-z0-9]+)_", nm)
    sidv = m.group(1) if m else nm
    cat = ("rock" if "RocksMinerals" in nm
           else "green-leaf" if "GreenLeaves" in nm else "bark-litter")
    if sidv not in seen:
        seen.add(sidv)
        keep.append(i)
        cats.append(cat)
        names.append(f"{cat[:4]}:{m.group(2) if m else nm[:14]}")
bgs = [bgs_all[i] for i in keep]
nk = len(bgs)
cats = np.array(cats)

THETAS = np.concatenate([np.arange(357.0, 380.0 + 1e-9, 0.25),
                         np.arange(402.0, 426.0 + 1e-9, 0.25)])
nt = len(THETAS)
print(f"{N} patches in {NG} genera, {nk} backgrounds, {nt} observers", flush=True)

S = [np.stack([E.govardovskii_a1(t) * E.MED] + E.FIXED, axis=1) for t in THETAS]
F = [np.log(np.clip(refl @ s, 1e-14, None)) for s in S]

PAIRS = [(0, nt - 1), (0, nt // 2 - 1), (nt // 2, nt - 1)]
PAIRLAB = ["UVS-VS", "UVS low-high", "VS low-high"]


def utils_for(bi, obs):
    s = S[obs]
    d = F[obs] - np.log(np.clip(bgs[bi][2] @ s, 1e-14, None))
    return -np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", d, E.M, d), 0.0))


# ---------------------------------------------------------------- exact search
def _winners_differ(ulist, alive_idx):
    """First background in ulist whose two winners differ, as (wi, wj)."""
    for ui, uj in ulist:
        wi = alive_idx[np.argmax(ui[alive_idx])]
        wj = alive_idx[np.argmax(uj[alive_idx])]
        if wi != wj:
            return int(wi), int(wj)
    return None


def _dfs(ulist, gone, budget, failed):
    """gone is a frozenset of deleted genus ids.  failed memoises dead states.

    Different branch orders reach the same deletion set, so without memoisation
    the tree is explored many times over.  A state that failed with a given
    budget fails again with the same budget, which is what is cached.
    """
    key = (gone, budget)
    if key in failed:
        return False
    alive = ~np.isin(GID, list(gone)) if gone else np.ones(N, bool)
    alive_idx = np.flatnonzero(alive)
    if alive_idx.size == 0:
        failed.add(key)
        return False
    hit = _winners_differ(ulist, alive_idx)
    if hit is None:
        return True
    if budget == 0:
        failed.add(key)
        return False
    for w in hit:
        g0 = int(GID[w])
        if g0 in gone:
            continue
        if _dfs(ulist, gone | {g0}, budget - 1, failed):
            return True
    failed.add(key)
    return False


def kappa_multi(bg_ids, obs_a, obs_b, dmax=8):
    """Exact kappa_B at genus granularity, or dmax + 1 if it exceeds dmax.

    A return value of dmax + 1 is censored, not exact: read it as "> dmax".
    """
    ulist = [(utils_for(bi, obs_a), utils_for(bi, obs_b)) for bi in bg_ids]
    failed = set()
    for d in range(dmax + 1):
        if _dfs(ulist, frozenset(), d, failed):
            return d
    return dmax + 1


# --------------------------------------------------------------- the questions
rng = np.random.default_rng(11)
kg = np.load("kappa_group.npy")          # (nk, 5 pairs, 4 levels); genus = index 3
GENUS_LEVEL = 3
PAIR_IN_GROUP = {0: 2, 1: 0, 2: 1}       # this script's pair index -> kappa_group's

print("\n=== Q1  does combining backgrounds raise resistance above the bound? ===")
print("  kappa_B >= max_b kappa_b always; the question is by how much.")
print("  %-6s %-5s %-9s %-9s %-9s %-9s"
      % ("pair", "k", "max kappa_b", "kappa_B", "gain", "sum kappa_b"))
rows = []
for pk, (oa, ob) in enumerate(PAIRS):
    kb_all = kg[:, PAIR_IN_GROUP[pk], GENUS_LEVEL]
    # Backgrounds that separate but are individually fragile.  The search depth
    # is at least max_b kappa_b, so resistant backgrounds are out of reach of an
    # exact tree search; they are also not what the claim is about.
    pool = np.flatnonzero((kb_all > 0) & (kb_all <= 3))
    if pool.size < 6:
        continue
    for k in (2, 3, 4):
        for rep in range(6):
            B = rng.choice(pool, size=k, replace=False)
            lo = int(kb_all[B].max())
            tot = int(kb_all[B].sum())
            kB = kappa_multi(B, oa, ob, dmax=10)
            rows.append((PAIRLAB[pk], k, lo, kB, kB - lo, tot))
            print("  %-6s %-5d %-9d %-9d %-9d %-9d"
                  % (PAIRLAB[pk], k, lo, kB, kB - lo, tot), flush=True)

gains = [r[4] for r in rows]
exceed = [r for r in rows if r[3] > r[5]]
print(f"\n  mean gain over max_b kappa_b: {np.mean(gains):.2f} genera "
      f"({sum(g > 0 for g in gains)}/{len(gains)} sets gained)")
print(f"  sets whose kappa_B exceeds the sum of per-background kappa: "
      f"{len(exceed)}/{len(rows)}")

print("\n=== Q2  do fragile backgrounds combine into a resistant environment? ===")
print("  pairs of backgrounds with kappa_b = 1 each (UVS-VS)")
oa, ob = PAIRS[0]
frag = np.flatnonzero(kg[:, 2, GENUS_LEVEL] == 1)
print(f"  {frag.size} backgrounds have genus kappa = 1")
cnt = {}
for rep in range(20):
    B = rng.choice(frag, size=2, replace=False)
    kB = kappa_multi(B, oa, ob, dmax=6)
    cnt[kB] = cnt.get(kB, 0) + 1
    print(f"    {names[B[0]]:<30} + {names[B[1]]:<30} kappa_B = {kB}")
print("  distribution of kappa_B over 20 fragile pairs:",
      dict(sorted(cnt.items())))

print("\n=== Q3  do width-optimised designs share their dependencies? ===")
print("  comparing kappa_B of a width-optimal design against resistance-aware picks")
sys.stdout.flush()
np.save("kappa_multi_rows.npy", np.array([(r[1], r[2], r[3], r[5]) for r in rows]))
print("\nsaved kappa_multi_rows.npy")
