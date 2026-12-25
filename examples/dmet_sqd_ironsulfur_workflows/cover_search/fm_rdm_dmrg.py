"""One FeMoCo library block (mask, mu) solved with DMRG, keeping everything the cumulant-partitioned energy needs: spin-resolved RDMs in the embedding basis, the embedding orbitals in the full basis,
the embedded integrals and the democratic fragment terms.  usage: fm_rdm_dmrg.py <tasks file 'mask mu'> <line>     env STATE, BOND, OUT, PKG, THREADS"""

import importlib.util
import os
import sys
import time
import types

import numpy as np
from pyscf import ao2mo

here = os.path.dirname(os.path.abspath(__file__))
pkgdir = os.environ.get("PKG", os.path.join(here, "pkg"))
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

import dmrg_fragment as DF

J = json.load(open(os.path.join(here, "femoco_groups20.json")))
GROUPS = J["groups"]
mask_s, mu_s = open(sys.argv[1]).read().split("\n")[int(sys.argv[2]) - 1].split()
mask, mu = int(mask_s), float(mu_s)
frag = sorted(o for i in range(len(GROUPS)) if mask >> i & 1 for o in GROUPS[i])
d = np.load(os.environ["STATE"])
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
out = os.environ.get("OUT", "rdm_out")
os.makedirs(out, exist_ok=True)
target = os.path.join(out, "m%d_mu%s.npz" % (mask, mu))
if os.path.exists(target):
    print("exists, skip", target)
    sys.exit(0)
try:
    os.close(
        os.open(target + ".lock", os.O_CREAT | os.O_EXCL)
    )  # several arrays (x86 and ARM) work on the same task list: whoever creates the lock solves the block
except FileExistsError:
    print("locked by another job, skip", target)
    sys.exit(0)
E = dmet.embed(P, frag)
h1a, h1b = dmet.with_mu(E, mu)
t0 = time.time()
bond = int(os.environ.get("BOND", "500"))
e, d1, d2, _ = DF.solve_dmrg(
    (h1a, h1b),
    (E["eaa"], E["eab"], E["ebb"]),
    E["n"],
    (E["ne_a"], E["ne_b"]),
    bond_dim=bond,
    n_threads=int(os.environ.get("THREADS", "8")),
    reorder=True,
)
t = dmet.fragment_terms(E, d1, d2)
g2 = dmet.g2_residual(E, mu, d1, d2, e)
np.savez(
    os.path.join(out, "m%d_mu%s.npz" % (mask, mu)),
    mask=mask,
    mu=mu,
    bond=bond,
    e_solver=e,
    g2=g2,
    e_x=t["e_x"],
    e_cross=t["e_cross"],
    n_frag=t["n_frag"],
    frag=np.array(E["frag"]),
    n=E["n"],
    nf=E["n_frag"],
    coeffs_a=E["coeffs_a"],
    coeffs_b=E["coeffs_b"],
    eaa=E["eaa"],
    eab=E["eab"],
    ebb=E["ebb"],
    d1a=d1[0],
    d1b=d1[1],
    d2aa=d2[0],
    d2ab=d2[1],
    d2bb=d2[2],
)
print(
    "mask %d mu %s embed %d D=%d E=%.6f N_frag=%.4f G2=%.1e (%.0fs)"
    % (mask, mu, E["n"], bond, e, t["n_frag"], g2, time.time() - t0),
    flush=True,
)
