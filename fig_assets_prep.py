"""Export data-grounded assets for the redesigned figures (run from this folder with SPEC_DIR/BG_DIR set).

Outputs fig_assets.json with
  - human-visible sRGB colours of all wing patches (with genus) and of the 323 backgrounds,
  - cone sensitivities for one UVS and one VS observer under the fixed and coupled SWS2 droplet,
  - a real choice example: two VS observers (413.5 / 423.5 nm, coupled model) on one background.
sRGB uses the Wyman-Sloan-Shirley (2013) analytic fit of the CIE 1931 2-degree colour matching
functions under a 6504 K blackbody; colours are for illustration only and play no role in any analysis.
"""
import json
import numpy as np
from clean_lib import KM

E = KM.E
WL = E.WL
cut = lambda t: 165.3 + 0.673 * t


def _g(x, mu, s1, s2):
    s = np.where(x < mu, s1, s2)
    return np.exp(-0.5 * ((x - mu) / s) ** 2)


XB = 1.056 * _g(WL, 599.8, 37.9, 31.0) + 0.362 * _g(WL, 442.0, 16.0, 26.7) - 0.065 * _g(WL, 501.1, 20.4, 26.2)
YB = 0.821 * _g(WL, 568.8, 46.9, 40.5) + 0.286 * _g(WL, 530.9, 16.3, 31.1)
ZB = 1.217 * _g(WL, 437.0, 11.8, 36.0) + 0.681 * _g(WL, 459.0, 26.0, 13.8)
_h, _c, _k = 6.626e-34, 2.998e8, 1.381e-23
LAM = WL * 1e-9
ILL = 1.0 / (LAM ** 5 * (np.exp(_h * _c / (LAM * _k * 6504.0)) - 1.0))
ILL /= ILL.max()
NORM = (YB * ILL).sum()
MX = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])


def srgb(R):
    xyz = np.array([(XB * ILL * R).sum(), (YB * ILL * R).sum(), (ZB * ILL * R).sum()]) / NORM
    rgb = np.clip(MX @ xyz, 0, 1)
    rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return [round(float(v), 4) for v in rgb]


def S_of(t, lc2):
    fx = list(E.FIXED)
    fx[0] = E.govardovskii_a1(448.0) * E.oil_t(lc2, "C") * E.MED
    return np.stack([E.govardovskii_a1(t) * E.MED] + fx, axis=1)


def dist_to(S, bi):
    F = np.log(np.clip(KM.refl @ S, 1e-14, None))
    d = F - np.log(np.clip(KM.bgs[bi][2] @ S, 1e-14, None))
    return np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", d, E.M, d), 0))


out = {"wl": WL[::2].tolist()}
out["patch_rgb"] = [srgb(r) for r in KM.refl]
out["patch_genus"] = KM.genus.tolist()
out["bg_rgb"] = [srgb(b[2]) for b in KM.bgs]
out["bg_name"] = list(KM.names)
out["bg_cat"] = KM.cats.tolist()

cones = {}
for lab, t in (("UVS", 371.0), ("VS", 418.0)):
    for mode, lc in (("fixed", 413.0), ("coupled", cut(t))):
        S = S_of(t, lc)
        cones[f"{lab}_{mode}"] = {"theta": t, "lcut": round(float(lc), 1),
                                  "S": [(S[::2, i] / S[:, i].max()).round(4).tolist() for i in range(4)]}
out["cones"] = cones

# real choice example under coupling: two different genera chosen, ranked by
# (colour gap between the two chosen patches) x (chroma of the background), so the example is legible
ta, tb = 413.5, 423.5
Sa, Sb = S_of(ta, cut(ta)), S_of(tb, cut(tb))
best = None
for bi in range(KM.nk):
    da, db = dist_to(Sa, bi), dist_to(Sb, bi)
    ia, ib = int(da.argmin()), int(db.argmin())
    if KM.GID[ia] == KM.GID[ib]:
        continue
    c = np.array(srgb(KM.bgs[bi][2]))
    gap = float(np.abs(np.array(srgb(KM.refl[ia])) - np.array(srgb(KM.refl[ib]))).sum()) * float(c.max() - c.min())
    if best is None or gap > best[0]:
        best = (gap, bi, ia, ib)
_, bi, ia, ib = best
out["example"] = {"theta": [ta, tb], "bg": KM.names[bi], "bg_rgb": srgb(KM.bgs[bi][2]),
                  "choice_genus": [KM.genus[ia], KM.genus[ib]],
                  "choice_rgb": [srgb(KM.refl[ia]), srgb(KM.refl[ib])]}
json.dump(out, open("fig_assets.json", "w"))
print("patches", len(out["patch_rgb"]), "backgrounds", len(out["bg_rgb"]))
print("example", out["example"])
