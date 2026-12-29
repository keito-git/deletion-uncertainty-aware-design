"""0.25 nm grid (190 theta) x 4 SWS2 settings (fixed 413 / constant 443.7 / fit / fit+10),
genus deletions |D| <= 2. (1) violations of the fixed-model SATURATE design (L>=2 for the fixed model) by pair
type; (2) lazy constraint generation to a design covering all far pairs (same-phi and cross-phi) for |D|<=2."""
import sys, itertools, time
import numpy as np
from clean_lib import KM
E = KM.E; EPS = float(sys.argv[1]); NG = KM.NG; GID = KM.GID; nk = KM.nk; TH = KM.THETAS
fit = lambda t: 165.3 + 0.673 * t
PHIN = ["fixed", "vsfix", "c0", "cp10"]; PHIF = [lambda t: 413.0, lambda t: 443.7, fit, lambda t: fit(t) + 10]
OBS = [(t, k) for k in range(4) for t in TH]; no = len(OBS)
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
same = phv[I] == phv[J]; ptype = np.where(same, phv[I], 4)  # 0..3 same-phi, 4 cross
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
    print(f"{name} ({len(B)} backgrounds): " + "; ".join(f"{lab[k]} pairs failing d=0 {d0[k]}/{tot[k]}, some |D|<=2 {bp[k]}/{tot[k]} ({bp[k]/tot[k]:.2%})" for k in range(5)), flush=True)
    return V


import scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
def viol(B, mask):
    out=[]
    for di,D in enumerate(DS):
        W=winners(B,D); sep=(W[:,I[mask]]!=W[:,J[mask]]).any(0); bad=np.flatnonzero(~sep)
        if bad.size: out.append((di,np.flatnonzero(mask)[bad]))
    return out
def colmat(elems):
    byD={}
    for k,(di,p) in enumerate(elems): byD.setdefault(di,[]).append((k,p))
    rows,cols=[],[]
    allb=list(range(nk))
    for di,kp in byD.items():
        ks=np.array([a for a,_ in kp]); ps=np.array([b for _,b in kp]); W=winners(allb,DS[di])
        cov=W[:,I[ps]]!=W[:,J[ps]]; r,c=np.nonzero(cov.T); rows+=list(ks[r]); cols+=list(c)
    return sp.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(elems),nk))
def exact(mask, tag, seed=0):
    rng=np.random.default_rng(seed); idx=np.flatnonzero(mask)
    elems=[(0,int(p)) for p in rng.choice(idx,min(3000,len(idx)),replace=False)]; it=0; t1=time.time()
    while True:
        it+=1; A=colmat(elems)
        if (A.sum(1)==0).any(): print(tag,"uncoverable element"); return None
        Ad=np.asarray(A.todense()).astype(bool); U=np.unique(np.packbits(Ad,axis=1),axis=0); U=np.unpackbits(U,axis=1)[:,:nk].astype(bool)
        U=U[np.argsort(U.sum(1))]; keep=[]
        for row in U:   # drop rows that are supersets of a kept row (dominated constraints)
            if not any((k & ~row).sum()==0 for k in keep[-4000:]): keep.append(row)
        Ar=sp.csr_matrix(np.array(keep,dtype=float))
        r=milp(c=np.ones(nk),constraints=LinearConstraint(Ar,lb=1,ub=np.inf),integrality=np.ones(nk),bounds=Bounds(0,1),options={"time_limit":1800})
        print(f"    reduced constraints {len(elems)} -> {len(U)} unique -> {len(keep)} non-dominated; status {r.status}, objective bound {getattr(r,'mip_dual_bound',None)}",flush=True)
        B=[int(b) for b in np.flatnonzero(r.x>0.5)]; V=viol(B,mask); nv=sum(len(b) for _,b in V)
        print(f"  {tag} iter {it}: {len(elems)} elements, ILP size {len(B)} (status {r.status}), violations {nv} ({time.time()-t1:.0f}s)",flush=True)
        if nv==0: return B
        new=[(di,int(p)) for di,bad in V for p in bad]
        if len(new)>20000: new=[new[i] for i in rng.choice(len(new),20000,replace=False)]
        elems+=new
for k,name in ((0,"blue-tit fixed"),(1,"VS-typical fixed")):
    B=exact(same&(phv[I]==k),name); print(f"EXACT {name} eps={EPS}: optimum {len(B) if B else None}",flush=True)
B=exact(np.ones(len(I),bool),"uncertainty-aware"); print(f"EXACT uncertainty-aware eps={EPS}: optimum {len(B) if B else None}",flush=True)
