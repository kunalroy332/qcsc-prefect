"""Frame.npz + UHF FCIDUMP of a hardware block in the frame of its circuit (the strings are in this frame): the embedding E and the orbitals 'mo' saved with the circuit (prod_femoco/*_frag.pkl) go through sbd_saturation.mo_frame.
usage (numpy + pyscf, Roquo 'work'): pkl_to_frame.py <frag.pkl> <pkgdir> <outdir> [--compare old_frame.npz]"""

import importlib.util
import os
import pickle
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_recovery as BR

pkl, pkgdir, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
pk = types.ModuleType("pkg")
pk.__path__ = [pkgdir]
sys.modules["pkg"] = pk
for m in ("linalg_backends", "dmet"):
    sp = importlib.util.spec_from_file_location("pkg." + m, os.path.join(pkgdir, m + ".py"))
    mod = importlib.util.module_from_spec(sp)
    sys.modules[sp.name] = mod
    sp.loader.exec_module(mod)
sys.path.insert(0, pkgdir)
sys.path.insert(0, os.environ["SAT_DIR"])
from dmet_sqd.solvers import sbd_saturation as S

Z = pickle.load(open(pkl, "rb"))
E, mu, mo = Z["E"], float(Z["mu"]), tuple(Z["mo"])
n = E["n"]
na, nb = E["ne_a"], E["ne_b"]
fr = S.mo_frame(E, mu, mo)
if len(sys.argv) > 5 and sys.argv[4] == "--compare":
    o = np.load(sys.argv[5])
    print(
        "compare: max|dh1a| %.2e max|dh1b| %.2e max|deaa| %.2e max|deab| %.2e max|debb| %.2e"
        % tuple(abs(a - o[k]).max() for a, k in zip(fr, ("h1a", "h1b", "eaa", "eab", "ebb")))
    )
np.savez(
    os.path.join(out, "frame.npz"),
    h1a=fr[0],
    h1b=fr[1],
    eaa=fr[2],
    eab=fr[3],
    ebb=fr[4],
    mo_a=mo[0],
    mo_b=mo[1],
    n_frag=E["n_frag"],
    ne_a=na,
    ne_b=nb,
    mu=mu,
    frag=np.array(E["frag"]),
    emb_h1a=E["h1_a"],
    emb_h1b=E["h1_b"],
    emb_h1bare_a=E["h1bare_a"],
    emb_h1bare_b=E["h1bare_b"],
    emb_eaa=E["eaa"],
    emb_eab=E["eab"],
    emb_ebb=E["ebb"],
    ecore=float(Z["E"].get("ecore", 0.0)) if hasattr(Z["E"], "get") else 0.0,
    coeffs_a=E["coeffs_a"],
    coeffs_b=E["coeffs_b"],
)
open(os.path.join(out, "fcidump.txt"), "w").write(
    "\n".join(BR.uhf_fcidump_lines(fr[0], fr[1], fr[2], fr[3], fr[4], n, (na, nb), ecore=0.0))
    + "\n"
)
print("wrote", out, "n=%d (%d,%d) mu=%s" % (n, na, nb, mu))
