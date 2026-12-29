"""Identical per-background collapse counts H_b(d) for all d,
yet joint robustness 1 versus N-1.  Verified by full enumeration of deletion sets.

A background is a pair of strict rankings (observer 1, observer 2) over candidates.
Collapse on surviving set S: both observers' top elements in S coincide.
H_b(d) = #{D : |D| = d, b collapses on X \\ D}   (S nonempty).
kappa_B = min |D| such that every b in B collapses on X \\ D.
Constructions:
  A  : o1 a>b>c1..c_{N-2};      o2 b>c_{N-2}..c1>a
  B  : A with a and b swapped
  A' : A with the c's relabelled in reverse order (rankings differ from A, so A' is
       not a copy of A) -- answers the "duplicate background" objection
"""
import itertools

def top(rank, S):
    for x in rank:
        if x in S:
            return x
    return None

def collapses(bg, S):
    return len(S) > 0 and top(bg[0], S) == top(bg[1], S)

def H(bg, X):
    out = []
    for d in range(len(X)):
        out.append(sum(collapses(bg, set(X) - set(D)) for D in itertools.combinations(X, d)))
    return out

def kappa(Bset, X):
    for d in range(len(X)):
        for D in itertools.combinations(X, d):
            S = set(X) - set(D)
            if all(collapses(b, S) for b in Bset):
                return d, D
    return None, None

def build(N):
    cs = [f"c{t}" for t in range(1, N - 1)]
    X = ["a", "b"] + cs
    A = (["a", "b"] + cs, ["b"] + cs[::-1] + ["a"])
    sw = {"a": "b", "b": "a"}
    B = ([sw.get(x, x) for x in A[0]], [sw.get(x, x) for x in A[1]])
    rel = dict(zip(cs, cs[::-1]))
    Ap = ([rel.get(x, x) for x in A[0]], [rel.get(x, x) for x in A[1]])
    return X, A, B, Ap

ok_all = True
print(" N | H_A == H_B == H_A' | A' != A | kappa{A,A'} | kappa{A,B} | expected 1 / N-1")
for N in range(3, 13):
    X, A, B, Ap = build(N)
    hA, hB, hAp = H(A, X), H(B, X), H(Ap, X)
    k1, D1 = kappa([A, Ap], X); k2, D2 = kappa([A, B], X)
    distinct = (A != Ap) if N >= 4 else "n/a (one c)"
    ok = hA == hB == hAp and k1 == 1 and k2 == N - 1
    ok_all &= ok
    print(f"{N:2d} | {str(hA == hB == hAp):18s} | {str(distinct):7s} | {k1} {D1} | {k2} | {ok}")
print("all N agree:", ok_all)
X, A, B, Ap = build(6)
print("\nN=6 example  H_A =", H(A, X))
print("  A :", A); print("  A':", Ap); print("  B :", B)
