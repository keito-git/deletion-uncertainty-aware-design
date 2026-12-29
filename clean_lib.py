"""Load kappa_lib and restrict it to the 323 backgrounds with no zero reflectance."""
import importlib.util, io, contextlib
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    _s = importlib.util.spec_from_file_location("kl", "kappa_lib.py")
    KM = importlib.util.module_from_spec(_s); _s.loader.exec_module(KM)
FLAG = np.load("bg_zero_flag.npy")
KEEP = np.flatnonzero(~FLAG)
assert len(FLAG) == KM.nk == 402
KM.bgs = [KM.bgs[i] for i in KEEP]
KM.names = [KM.names[i] for i in KEEP]
KM.cats = KM.cats[KEEP]
KM.nk = len(KM.bgs)
KG = np.load("kappa_group.npy")[KEEP]
