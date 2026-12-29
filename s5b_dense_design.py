"""Denser uncertainty set for design (6 settings), saved for held-out transfer test. 0.25 nm grid (190 theta) x 4 SWS2 settings (fixed 413 / constant 443.7 / fit / fit+10),
genus deletions |D| <= 2. (1) violations of the fixed-model SATURATE design (L>=2 for the fixed model) by pair
type; (2) lazy constraint generation to a design covering all far pairs (same-phi and cross-phi) for |D|<=2."""
import sys, itertools, time
import numpy as np
from clean_lib import KM
E = KM.E; EPS = float(sys.argv[1]); NG = KM.NG; GID = KM.GID; nk = KM.nk; TH = KM.THETAS
fit = lambda t: 165.3 + 0.673 * t
PHIN = ["fixed", "mid428", "vsfix", "cm10", "c0", "cp10"]; PHIF = [lambda t: 413.0, lambda t: 428.0, lambda t: 443.7, lambda t: fit(t) - 10, fit, lambda t: fit(t) + 10]
OBS = [(t, k) for k in range(len(PHIF)) for t in TH]; no = len(OBS)
thv = np.array([o[0] for o in OBS]); phv = np.array([o[1] for o in OBS])
t0 = time.time()
G3 = np.empty((nk, no, 3), np.int16); P3 = np.empty((nk, no, 3), np.int32)
for oi, (t, k) in enumerate(OBS):
    fx = list(E.FIXED); fx[0] = E.govardovskii_a1(448.0) * E.oil_t(PHIF[k](t), "C") * E.MED
    S = np.stack([E.govardovskii_a1(t) * E.MED] + fx, axis=1); F = np.log(np.clip(KM.refl @ S, 1e-14, None))
    for bi in range(nk):
        d = F - np.log(np.clip(KM.bgs[bi][2] @ S, 1e-14, None)); u = -np.einsum("ni,ij,nj->n", d, E.M, d)
        gs, ps = [], []
        for x in np.argsort(-u):
            g = int(GID[x])
            if g not in gs:
                gs.append(g); ps.append(int(x))
                if len(gs) == 3: break
        G3[bi, oi], P3[bi, oi] = gs, ps
print(f"eps={EPS}: top-3 genus winners for {no} observers x {nk} backgrounds ({time.time()-t0:.0f}s)", flush=True)
I, J = np.triu_indices(no, 1); far = np.abs(thv[I] - thv[J]) > 2 * EPS; I, J = I[far].astype(np.int32), J[far].astype(np.int32)
same = phv[I] == phv[J]; ptype = np.where(same, phv[I], len(PHIF))  # 0..3 same-phi, 4 cross
DS = [()] + [(a,) for a in range(NG)] + list(itertools.combinations(range(NG), 2))
print(f"{len(I)} far pairs ({same.sum()} same-phi, {(~same).sum()} cross-phi), {len(DS)} deletion sets", flush=True)
def winners(B, D):
    g = G3[B]; ok = np.ones(g.shape, bool)
    for x in D: ok &= g != x
    return np.take_along_axis(P3[B], ok.argmax(2)[..., None], 2)[..., 0]   # (len(B), no)
def violations(B):
    out = []
    for di, D in enumerate(DS):
        W = winners(B, D); sep = (W[:, I] != W[:, J]).any(0)
        bad = np.flatnonzero(~sep)
        if bad.size: out.append((di, bad))
    return out
def report(B, name):
    V = violations(B); cnt = np.zeros(5, np.int64); badpair = np.zeros(len(I), bool); d0 = np.zeros(5, np.int64)
    for di, bad in V:
        badpair[bad] = True
        if di == 0: d0 += np.bincount(ptype[bad], minlength=5)
    tot = np.bincount(ptype, minlength=5); bp = np.bincount(ptype[badpair], minlength=5)
    lab = PHIN + ["cross"]
    print(f"{name} ({len(B)} backgrounds): " + "; ".join(f"{lab[k]} pairs failing d=0 {d0[k]}/{tot[k]}, some |D|<=2 {bp[k]}/{tot[k]} ({bp[k]/tot[k]:.2%})" for k in range(len(PHIF) + 1)), flush=True)
    return V

def lazy(B, mask, tag):
    def viol(B):
        out=[]
        for di,D in enumerate(DS):
            W=winners(B,D); sep=(W[:,I[mask]]!=W[:,J[mask]]).any(0); bad=np.flatnonzero(~sep)
            if bad.size: out.append((di,np.flatnonzero(mask)[bad]))
        return out
    V=viol(B); r=0
    while V and r<8:
        r+=1; elems=[(di,p) for di,bad in V for p in bad]
        if len(elems)>200000: elems=[elems[i] for i in np.random.default_rng(r).choice(len(elems),200000,replace=False)]
        byD={}
        for di,p in elems: byD.setdefault(di,[]).append(p)
        cand=[b for b in range(nk) if b not in B]; C=np.zeros((len(cand),len(elems)),bool); col=0
        for di,ps in byD.items():
            ps=np.array(ps); W=winners(cand,DS[di]); C[:,col:col+len(ps)]=W[:,I[ps]]!=W[:,J[ps]]; col+=len(ps)
        left=np.ones(C.shape[1],bool)
        while left.any():
            g=C[:,left].sum(1)
            if g.max()==0: print("  uncoverable",int(left.sum())); break
            j=int(np.argmax(g)); B.append(cand[j]); left&=~C[j]
        V=viol(B)
    print(f"{tag}: design of {len(B)} backgrounds, remaining violations {sum(len(b) for _,b in V)}",flush=True); return B


W0=winners(list(range(nk)),())
m=same&(phv[I]==0); sc=(W0[:,I[m]]!=W0[:,J[m]]).sum(1)
B=lazy([int(np.argmax(sc))],np.ones(len(I),bool),"uncertainty-aware dense (6 settings)")
print("backgrounds:",[KM.names[b] for b in B]); np.save(f"s5b_robust6_eps{EPS:g}.npy", np.array(B))
