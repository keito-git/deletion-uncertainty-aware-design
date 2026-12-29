"""Loader and exact kappa_B search, cut from kappa_multi.py before its experiment
section, so that importing it does not re-run (and re-save) that experiment."""
"""Deletion resistance of a whole observation environment .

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

BGDIR = os.environ.get("BG_DIR", "data/backgrounds")  # Dorin et al. backgrounds, Zenodo 10641891 (flattened CSVs)
bgs_all = E.load_backgrounds(BGDIR)
files = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(BGDIR, "*.csv")))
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


