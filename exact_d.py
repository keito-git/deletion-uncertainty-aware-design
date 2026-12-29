"""With unique winners and G - d >= k, "some |D| <= d collapses all
k backgrounds" iff "some |D| = d does".  Exhaustive check on random small instances,
including instances that violate G - d >= k (to see whether the condition is needed).
Candidates belong to genera; deletion removes whole genera."""
import itertools, random

def top(rank, S):
    for x in rank:
        if x in S: return x

def collapse_all(bgs, gid, alive_g):
    S = {x for x in range(len(gid)) if gid[x] in alive_g}
    if not S: return False
    return all(top(r1, S) == top(r2, S) for r1, r2 in bgs)

random.seed(1)
stats = {"cond": [0, 0], "nocond": [0, 0]}   # [instances, counterexamples]
example = None
for trial in range(40000):
    G = random.randint(2, 5); n = random.randint(G, 7); k = random.randint(1, 4)
    d = random.randint(1, G - 1)
    gid = [g for g in range(G)] + [random.randrange(G) for _ in range(n - G)]
    bgs = []
    for _ in range(k):
        r1 = list(range(n)); random.shuffle(r1); r2 = list(range(n)); random.shuffle(r2)
        bgs.append((r1, r2))
    gens = list(range(G))
    le = any(collapse_all(bgs, gid, set(gens) - set(D))
             for s in range(d + 1) for D in itertools.combinations(gens, s))
    eq = any(collapse_all(bgs, gid, set(gens) - set(D)) for D in itertools.combinations(gens, d))
    key = "cond" if G - d >= k else "nocond"
    stats[key][0] += 1
    if le != eq:
        stats[key][1] += 1
        if key == "nocond" and example is None:
            example = (G, n, k, d, gid, bgs)
for k_, (m, c) in stats.items():
    print(f"{k_:7s}: {m:6d} instances, counterexamples {c}")
if example:
    G, n, k, d, gid, bgs = example
    print("first counterexample without the condition: G=%d n=%d k=%d d=%d genus=%s" % (G, n, k, d, gid))
    for r in bgs: print("   ", r)
