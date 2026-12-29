"""Check the exact-d reduction on the real S6 tables (eps = 1 nm, d <= 2), and
dissect the redundancy design's remaining failure at k = 30."""
import sys, numpy as np
src = open("s6_saturate.py").read()
head = src[: src.index("sat = greedy(MASK, KMAX)")]
ns = {"__name__": "s6tables"}; sys.argv = ["s6_saturate.py", "1"]
exec(compile(head, "s6_saturate.py", "exec"), ns)
COV, DSETS, PAIRS, greedy, MASK = ns["COV"], ns["DSETS"], ns["PAIRS"], ns["greedy"], ns["MASK"]
OBS, TH, KM, TOPG, TOPP = ns["OBS"], ns["THETAS"], ns["KM"], ns["TOPG"], ns["TOPP"]
npairs, nD = len(PAIRS), len(DSETS)
SIZE = np.array([len(D) for D in DSETS])
SEP0 = COV[:, :npairs].astype(np.int64)

def redundancy(k):                      # identical to s6b_redundancy.py
    chosen, cnt, r = [], np.zeros(npairs, np.int64), 1
    for _ in range(k):
        while (cnt >= r).all(): r += 1
        gain = (np.minimum(cnt[None, :] + SEP0, r) - np.minimum(cnt, r)[None, :]).sum(1)
        gain[chosen] = -1
        b = int(np.argmax(gain)); chosen.append(b); cnt += SEP0[b]
    return chosen

sat, red = greedy(MASK, 30), redundancy(30)
viol, checks = 0, 0
for name, seq in (("saturate", sat), ("redundancy", red)):
    for k in range(1, 31):
        c = COV[seq[:k]].any(0).reshape(nD, npairs)          # covered[D, pair]
        unc_le = (~c[SIZE <= 2]).any(0); unc_eq = (~c[SIZE == 2]).any(0)
        checks += npairs; viol += int((unc_le != unc_eq).sum())
print(f"exact-d reduction on real data: {checks} (design, k, pair) checks, mismatches {viol}")

# anatomy of the redundancy design's failure at k = 30
c = COV[red[:30]].any(0).reshape(nD, npairs)
fails = np.argwhere(~c)
print(f"\nredundancy design, k=30: {len(fails)} uncovered (D, pair) element(s)")
gname = {v: k for k, v in {g: i for i, g in enumerate(sorted(set(KM.genus)))}.items()}
for di, pi in fails[:3]:
    a, b = PAIRS[pi]; D = DSETS[di]
    print(f"  pair: {TH[OBS[a]]:.2f} nm vs {TH[OBS[b]]:.2f} nm   deleted genera: {[gname[g] for g in D]}")
    sepb = [bi for bi in red[:30] if SEP0[bi, pi]]
    print(f"  backgrounds that separate this pair before deletion: {len(sepb)}")
    for bi in sepb:
        wa, wb = int(TOPP[bi, a, 0]), int(TOPP[bi, b, 0])
        ga, gb = gname[int(KM.GID[wa])], gname[int(KM.GID[wb])]
        print(f"    {KM.names[bi]:28s} winners: {ga:14s} vs {gb:14s} "
              f"-> genera hit by deletion: {sorted({ga, gb} & {gname[g] for g in D})}")
