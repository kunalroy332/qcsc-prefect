"""One Fe4S4 fragment solve with DMRG. usage: fe4s4_frag_job.py <task_index 1..30> <bond_dim>   (5 cases x 2 fragments x 3 chemical potentials)
Cases share different kinds of orbitals between the two halves A=[0..17], B=[18..35] (k=2 per side):
  halves   no sharing
  neutral  spin-neutral bridging S orbitals: A+{18,19}, B+{16,17}
  polarS   spin-polarised S orbitals:        A+{21,22}, B+{13,14}
  fed      Fe 3d orbitals:                   A+{24,25}, B+{5,6}
  random   random orbitals:                  A+{30,34}, B+{3,12}
"""

import importlib.util
import os
import pickle
import sys
import time
import types

import numpy as np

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

A, B = list(range(0, 18)), list(range(18, 36))
CASES = {
    "halves": ([], []),
    "neutral": ([18, 19], [16, 17]),
    "polarS": ([21, 22], [13, 14]),
    "fed": ([24, 25], [5, 6]),
    "random": ([30, 34], [3, 12]),
}
import json

MUT = json.load(
    open(os.path.join(here, "mu_targets.json"))
)  # per-case chemical potentials that bracket N = 54
TASKS = [(c, k, m) for c in CASES for m in MUT[c] for k in (0, 1)]
idx, D = int(sys.argv[1]), int(sys.argv[2])
case, k, mu = TASKS[idx - 1]
frag = sorted((A + CASES[case][0]) if k == 0 else (B + CASES[case][1]))
d = np.load(os.path.join(here, "fe4s4_bsuhf.npz"))
P = dmet.Problem(
    d["h1"], d["eri"], float(d["ecore"]), 54, 0, d["mo_a"], d["mo_b"], float(d["e_uhf"])
)
E = dmet.embed(P, frag)
n, nel = E["n"], (E["ne_a"], E["ne_b"])
ha, hb = dmet.with_mu(E, mu)
t0 = time.time()
e, d1, d2, _ = DF.solve_dmrg((ha, hb), (E["eaa"], E["eab"], E["ebb"]), n, nel, bond_dim=D)
terms = dmet.per_orbital_terms(E, d1, d2)
terms.update(
    case=case,
    k=k,
    mu=mu,
    D=D,
    e_frag=e,
    n=n,
    nel=nel,
    g2=dmet.g2_residual(E, mu, d1, d2, e),
    seconds=time.time() - t0,
)
os.makedirs(os.path.join(here, "frag_out"), exist_ok=True)
pickle.dump(terms, open(os.path.join(here, "frag_out", f"{case}_{k}_mu{mu}_D{D}.pkl"), "wb"))
print(
    f"{case} frag{k}: n={n} nel={nel} E={e:.8f} G2={terms['g2']:.1e} ({terms['seconds']:.0f}s)",
    flush=True,
)
