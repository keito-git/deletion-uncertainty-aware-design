"""Variant of s1_species.py with species-specific ocular media: species-specific visual models (Toomey et al. 2016 eLife Supp. file 2).
For each species: cone lmax (SWS1..LWS) and oil droplet lcut (C, Y, R) from the table; ocular media = the blue tit
polynomial shifted rigidly so that its T50 equals the species' ocular media lambda T0.5 from the same table. Identifiability of a 5 nm SWS1 difference centred on the species'
own SWS1: pairs (s-2.5, s+2.5). Two variants: other cones fixed ('fixed'), or C lcut co-varying with slope
0.673 nm/nm ('coupled'). argmax P(sep) and softmax TV (beta 10) over 323 clean backgrounds."""
import numpy as np
from clean_lib import KM
E = KM.E; BETA = 10.0
SP = [("Blackbird","UVS",373,454,504,557,414,515,570),("Blue tit","UVS",372,449,502,563,413,508,573),
("Budgerigar","UVS",371,440,499,566,411,497,568),("Canary","UVS",363,440,501,567,414,506,578),
("Cut-throat finch","UVS",370,447,500,563,423,516,575),("Gouldian finch","UVS",370,440,500,562,422,513,572),
("White-headed munia","UVS",373,446,500,562,422,510,567),("Red-billed leiothrix","UVS",355,454,499,568,392,506,566),
("Plum-headed finch","UVS",373,442,500,562,415,514,568),("Starling","UVS",362,449,504,563,399,515,573),
("Zebra finch","UVS",359,427,505,566,414,510,571),("Bowerbird","VS",410,450,509,563,430,518,570),
("Chicken","VS",418,453,507,571,443,505,561),("Mallard","VS",415,452,506,567,445,506,561),
("Peafowl","VS",424,458,505,567,449,511,569),("Pigeon","VS",404,452,506,566,448,514,586),
("Japanese quail","VS",418,450,505,567,446,511,566),("Shearwater","VS",406,450,503,566,445,506,562)]
T50 = {'Blackbird': 343, 'Blue tit': 317, 'Budgerigar': 320, 'Canary': 321, 'Cut-throat finch': 318, 'Gouldian finch': 317, 'White-headed munia': 318, 'Red-billed leiothrix': 321, 'Plum-headed finch': 316, 'Starling': 338, 'Zebra finch': 321, 'Bowerbird': 343, 'Chicken': 351, 'Mallard': 371, 'Peafowl': 365, 'Pigeon': 337, 'Japanese quail': 352, 'Shearwater': 335}
WL = KM.WL; _i = np.argmin(np.abs(E.MED - 0.5 * E.MED.max())); T50_BASE = WL[_i]
def med_of(name): return np.interp(WL - (T50[name] - T50_BASE), WL, E.MED, left=0.0, right=E.MED[-1])
def S_of(s1, sp, dc=0.0):
    MED = med_of(sp[0])
    _, _, _, l2, l3, l4, c, y, r = sp
    return np.stack([E.govardovskii_a1(s1) * MED, E.govardovskii_a1(l2) * E.oil_t(c + dc, "C") * MED,
                     E.govardovskii_a1(l3) * E.oil_t(y, "Y") * MED, E.govardovskii_a1(l4) * E.oil_t(r, "R") * MED], axis=1)
def dists(S):
    F = np.log(np.clip(KM.refl @ S, 1e-14, None)); out = np.empty((KM.nk, len(F)))
    for bi in range(KM.nk):
        d = F - np.log(np.clip(KM.bgs[bi][2] @ S, 1e-14, None))
        out[bi] = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", d, E.M, d), 0))
    return out
def sm(D):
    z = -BETA * D; z -= z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)
rows = []
for sp in SP:
    s = sp[2]
    for var, k in (("fixed", 0.0), ("coupled", 0.673)):
        Da = dists(S_of(s - 2.5, sp, -2.5 * k)); Db = dists(S_of(s + 2.5, sp, 2.5 * k))
        p = np.mean(Da.argmin(1) != Db.argmin(1)); tv = np.mean(0.5 * np.abs(sm(Da) - sm(Db)).sum(1))
        rows.append((sp[0], sp[1], var, p, tv)); print(f"{sp[0]:21s} {sp[1]:3s} SWS1 {s} {var:7s}: P(sep) {p:.3f}  TV {tv:.4f}", flush=True)
for var in ("fixed", "coupled"):
    u = [r[3] for r in rows if r[1] == "UVS" and r[2] == var]; v = [r[3] for r in rows if r[1] == "VS" and r[2] == var]
    tu = [r[4] for r in rows if r[1] == "UVS" and r[2] == var]; tv = [r[4] for r in rows if r[1] == "VS" and r[2] == var]
    print(f"MEAN {var:7s}: P(sep) UVS {np.mean(u):.3f} (n={len(u)}) VS {np.mean(v):.3f} (n={len(v)}) ratio {np.mean(u)/np.mean(v):.2f} | TV ratio {np.mean(tu)/np.mean(tv):.2f}")
