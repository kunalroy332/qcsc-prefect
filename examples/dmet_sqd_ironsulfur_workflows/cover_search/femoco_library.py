"""FeMoco fragment library. 76 orbitals = 20 atom groups (femoco_groups20.json: 7 Fe 3d, Mo 4d, 9 S p-triplets (exchange-integral clusters), carbide (4), two end groups).
Every connected group subset in the task file is solved as an embedded fragment (spin-resolved Schmidt bath from the BS-UHF state, bare-H embedding) with DMRG at several chemical
potentials, so any partition of the 20 groups into library blocks can be assembled and interpolated to N=113 by analysis.
usage: femoco_library.py <tasks_file> <line_number>     tasks_file lines: 'mask mu'   env: STATE (femoco_state_<tag>.npz), BOND, LIB_OUT, REORDER, THREADS"""

import importlib.util
import json
import os
import pickle
import sys
import time
import types

import numpy as np
from pyscf import ao2mo

here = os.path.dirname(os.path.abspath(__file__))
pk = types.ModuleType("pkg")
pk.__path__ = [os.path.join(here, "pkg")]
sys.modules["pkg"] = pk
for m in ("linalg_backends", "dmet"):
    sp = importlib.util.spec_from_file_location(f"pkg.{m}", os.path.join(here, "pkg", f"{m}.py"))
    mod = importlib.util.module_from_spec(sp)
    sys.modules[sp.name] = mod
    sp.loader.exec_module(mod)
dmet = sys.modules["pkg.dmet"]
sys.path.insert(0, os.path.join(here, "pkg"))
import dmrg_fragment as DF

J = json.load(open(os.path.join(here, "femoco_groups20.json")))
GROUPS, NAMES = J["groups"], J["names"]
mask_s, mu_s = open(sys.argv[1]).read().split("\n")[int(sys.argv[2]) - 1].split()
mask, mu = int(mask_s), float(mu_s)
frag = sorted(o for i in range(len(GROUPS)) if mask >> i & 1 for o in GROUPS[i])
d = np.load(os.environ.get("STATE", os.path.join(here, "femoco_state_bsn078.npz")))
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
E = dmet.embed(P, frag)
h1a, h1b = dmet.with_mu(E, mu)
t0 = time.time()
e, d1, d2, _ = DF.solve_dmrg(
    (h1a, h1b),
    (E["eaa"], E["eab"], E["ebb"]),
    E["n"],
    (E["ne_a"], E["ne_b"]),
    bond_dim=int(os.environ.get("BOND", "250")),
    n_threads=int(os.environ.get("THREADS", "8")),
    reorder=bool(os.environ.get("REORDER", "1")),
)
gt = dmet.check_gates(P, [E])
t = dmet.per_orbital_terms(E, d1, d2)
t.update(g0=float(gt["g0"][0]), mask=mask, mu=mu, n=E["n"], e_frag=e, seconds=time.time() - t0)
OUT = os.environ.get("LIB_OUT", "lib_out")
os.makedirs(OUT, exist_ok=True)
pickle.dump(t, open(f"{OUT}/m{mask}_mu{mu}.pkl", "wb"))
print(
    f"mask {mask} ({','.join(NAMES[i] for i in range(len(GROUPS)) if mask >> i & 1)}) mu={mu}: embed {E['n']} E={e:.6f} ({t['seconds']:.0f}s)",
    flush=True,
)
