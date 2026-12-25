"""Fe4S4 fragment library. The 36 orbitals form 10 atom groups (exchange-integral clusters): Fe1..Fe4 d shells, S1..S4 p triplets, terminal pairs T0={0,1}, T3={34,35}.
Every subset of the groups with <= 12 orbitals (178 subsets) is solved as an embedded fragment with DMRG (D=500) at 5 chemical potentials, so any partition of the groups into such
blocks can be assembled and interpolated to N=54 in analysis. usage: fe4s4_library.py <task>"""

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

GROUPS = [
    [2, 3, 4, 5, 6],
    [7, 8, 9, 10, 11],
    [24, 25, 26, 27, 28],
    [29, 30, 31, 32, 33],
    [12, 13, 16],
    [14, 15, 17],
    [18, 20, 21],
    [19, 22, 23],
    [0, 1],
    [34, 35],
]
NAMES = ["Fe1", "Fe2", "Fe3", "Fe4", "S1", "S2", "S3", "S4", "T0", "T3"]
MUS = (-0.04, 0.0, 0.02, 0.04, 0.07)
MASKS = [m for m in range(1, 1 << 10) if sum(len(GROUPS[i]) for i in range(10) if m >> i & 1) <= 12]
if os.environ.get(
    "PAIR_BLOCKS"
):  # only the 18 blocks made of two Fe groups (optionally + one terminal pair)
    MASKS = [p | t for p in (3, 5, 9, 6, 10, 12) for t in (0, 256, 512)]
TASKS = [(m, mu) for m in MASKS for mu in MUS]
if __name__ == "__main__":
    if sys.argv[1] == "count":
        print(len(MASKS), len(TASKS))
        sys.exit()
    mask, mu = TASKS[int(sys.argv[1]) - 1]
    frag = sorted(o for i in range(10) if mask >> i & 1 for o in GROUPS[i])
    d = np.load(
        os.environ.get("STATE_NPZ", os.path.join(here, "fe4s4_bsuhf.npz"))
    )  # other spin states: fe4s4_bs2.npz, fe4s4_bs3.npz, fe4s4_hs.npz
    P = dmet.Problem(
        d["h1"],
        d["eri"],
        float(d["ecore"]),
        54,
        int(os.environ.get("MS2", "0")),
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
        bond_dim=int(os.environ.get("BOND", "500")),
        reorder=bool(os.environ.get("REORDER")),
    )
    t = dmet.per_orbital_terms(E, d1, d2)
    t.update(mask=mask, mu=mu, n=E["n"], e_frag=e, seconds=time.time() - t0)
    OUT = os.environ.get("LIB_OUT", "lib_out")
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(t, open(f"{OUT}/m{mask}_mu{mu}.pkl", "wb"))
    print(
        f"mask {mask} ({','.join(NAMES[i] for i in range(10) if mask >> i & 1)}) mu={mu}: embed {E['n']} E={e:.6f} ({t['seconds']:.0f}s)",
        flush=True,
    )
