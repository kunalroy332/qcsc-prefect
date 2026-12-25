"""Frame (embedded-UHF semicanonical MO frame, mu applied) and UHF FCIDUMP of a block given only its group mask and mu; for the large blocks, whose full string lists are far too long to write.
Same construction as npz_block_to_inputs.py (without the check against a stored DMRG block).  Run with --compare <old frame.npz> to see how far the rebuilt integrals are from a frame made earlier.
usage (numpy + pyscf, Roquo 'work'):  mask_mu_to_frame.py <mask> <mu> <state.npz> <pkgdir> <outdir> [--compare old_frame.npz]"""

import importlib.util
import json
import os
import sys
import types

import numpy as np
from pyscf import ao2mo

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_recovery as BR

mask, mu, state, pkgdir, out = (
    int(sys.argv[1]),
    float(sys.argv[2]),
    sys.argv[3],
    sys.argv[4],
    sys.argv[5],
)
os.makedirs(out, exist_ok=True)
cmp_to = sys.argv[7] if len(sys.argv) > 7 and sys.argv[6] == "--compare" else None
pk = types.ModuleType("pkg")
pk.__path__ = [pkgdir]
sys.modules["pkg"] = pk
for m in ("linalg_backends", "dmet"):
    sp = importlib.util.spec_from_file_location("pkg." + m, os.path.join(pkgdir, m + ".py"))
    mod = importlib.util.module_from_spec(sp)
    sys.modules[sp.name] = mod
    sp.loader.exec_module(mod)
dmet = sys.modules["pkg.dmet"]
sys.path.insert(0, pkgdir)
G = json.load(open(os.environ["FEMOCO_GROUPS"]))["groups"]
d = np.load(state)
P = dmet.Problem(
    d["h1"],
    ao2mo.restore(1, d["eri8"], 76),
    float(d["ecore"]),
    113,
    3,
    d["mo_a"],
    d["mo_b"],
    float(d["e_uhf"]),
)
frag = sorted(o for i in range(len(G)) if mask >> i & 1 for o in G[i])
E = dmet.embed(P, frag)
sys.path.insert(0, os.environ.get("SAT_DIR", pkgdir))
from dmet_sqd.embedding import pipeline as DP
from dmet_sqd.solvers import sbd_saturation as S

mf, h1a, h1b = DP.solve_hf(E, mu)
ref = dict(mo=tuple(mf.mo_coeff))
n = E["n"]
na, nb = E["ne_a"], E["ne_b"]
fr = S.mo_frame(E, mu, ref["mo"])
if cmp_to:
    o = np.load(cmp_to)
    print(
        "compare to",
        cmp_to,
        "| n",
        n,
        o["h1a"].shape[0],
        "| max|dh1a| %.2e max|dh1b| %.2e max|deaa| %.2e max|deab| %.2e"
        % (
            abs(fr[0] - o["h1a"]).max(),
            abs(fr[1] - o["h1b"]).max(),
            abs(fr[2] - o["eaa"]).max(),
            abs(fr[3] - o["eab"]).max(),
        ),
    )
np.savez(
    os.path.join(out, "frame.npz"),
    h1a=fr[0],
    h1b=fr[1],
    eaa=fr[2],
    eab=fr[3],
    ebb=fr[4],
    mo_a=ref["mo"][0],
    mo_b=ref["mo"][1],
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
    ecore=float(P.ecore),
    coeffs_a=E["coeffs_a"],
    coeffs_b=E["coeffs_b"],
)
open(os.path.join(out, "fcidump.txt"), "w").write(
    "\n".join(BR.uhf_fcidump_lines(fr[0], fr[1], fr[2], fr[3], fr[4], n, (na, nb), ecore=0.0))
    + "\n"
)
print("wrote", out, "n=%d (%d,%d)" % (n, na, nb))
