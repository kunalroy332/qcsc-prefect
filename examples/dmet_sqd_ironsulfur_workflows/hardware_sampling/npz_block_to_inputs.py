"""Exact (full string space) SBD inputs for one stored DMRG block (rdm_out*/m<mask>_mu<mu>.npz): the embedded Hamiltonian at mu, rotated to the embedded-UHF (semicanonical) frame so that SBD starts from the mean-field
determinant, written as a UHF FCIDUMP, plus the complete alpha and beta string lists.  Also writes frame.npz in the layout cumulant_assemble.load_block expects for kind 'sqd'.
usage (needs numpy + pyscf, run on Roquo 'work'):  npz_block_to_inputs.py <block.npz> <state.npz> <pkgdir> <outdir>"""

import importlib.util
import itertools
import os
import sys
import types

import numpy as np
from pyscf import ao2mo

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_recovery as BR

npz, state, pkgdir, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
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
import json

z = np.load(npz)
mask, mu = int(z["mask"]), float(z["mu"])
G = (
    json.load(open(os.path.join(pkgdir, "..", "femoco_groups20.json")))["groups"]
    if os.path.exists(os.path.join(pkgdir, "..", "femoco_groups20.json"))
    else json.load(open(os.environ["FEMOCO_GROUPS"]))["groups"]
)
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
assert (
    list(E["frag"]) == [int(i) for i in z["frag"]]
    and abs(np.abs(E["coeffs_a"]) - np.abs(z["coeffs_a"])).max() < 1e-6
), "rebuilt embedding differs from the stored block"
sys.path.insert(0, os.environ.get("SAT_DIR", pkgdir))
from dmet_sqd.embedding import pipeline as DP
from dmet_sqd.solvers import (
    sbd_saturation as S,
)  # also provides dmet_pipeline (the ladders' mean-field frame)

mf, h1a, h1b = DP.solve_hf(E, mu)
ref = dict(mo=tuple(mf.mo_coeff))
n = E["n"]
na, nb = E["ne_a"], E["ne_b"]
fr = S.mo_frame(E, mu, ref["mo"])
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
for nm, ne in (("adet.bin", na), ("bdet.bin", nb)):
    nbyte = (n + 7) // 8
    with open(os.path.join(out, nm), "wb") as f:
        for v in sorted(sum(1 << p for p in c) for c in itertools.combinations(range(n), ne)):
            f.write(int(v).to_bytes(nbyte, "big"))
print("wrote", out, "n=%d (%d,%d)" % (n, na, nb))
