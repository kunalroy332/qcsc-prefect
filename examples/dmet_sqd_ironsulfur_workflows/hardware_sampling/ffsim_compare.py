"""Compare UCJOpSpinUnbalanced.from_t_amplitudes between ffsim versions on one real embedded block ([4Fe-4S] s1 block, mask 18, mu=0, n_reps=1).
Run once per venv; it saves the amplitudes on first use (the CCSD solve is done only once) and writes <tag>.json.  usage: ffsim_compare.py <tag> [mask] [mu]"""

import importlib.util
import json
import os
import pickle
import sys
import time
import types
from importlib.metadata import version

import numpy as np

tag = sys.argv[1]
mask = int(sys.argv[2]) if len(sys.argv) > 2 else 18
mu = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
here = os.environ.get("DMET_SQD_DATA", ".")
pk = types.ModuleType("pkg")
pk.__path__ = [os.path.join(here, "pkg")]
sys.modules["pkg"] = pk
for m in ("linalg_backends", "dmet"):
    sp = importlib.util.spec_from_file_location(f"pkg.{m}", os.path.join(here, "pkg", f"{m}.py"))
    mod = importlib.util.module_from_spec(sp)
    sys.modules[sp.name] = mod
    sp.loader.exec_module(mod)
dmet = sys.modules["pkg.dmet"]
import ffsim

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
amp_f = "/tmp/ffsim_amps_m%d_mu%s.pkl" % (mask, mu)
if not os.path.exists(amp_f):
    from dmet_sqd.solvers import sqd_fragment as S

    d = np.load(os.path.join(here, "fe4s4_bsuhf.npz"))
    P = dmet.Problem(
        d["h1"], d["eri"], float(d["ecore"]), 54, 0, d["mo_a"], d["mo_b"], float(d["e_uhf"])
    )
    frag = sorted(o for i in range(10) if mask >> i & 1 for o in GROUPS[i])
    E = dmet.embed(P, frag)
    mf, mycc, _ = S.uccsd_amplitudes(E, mu)
    pickle.dump(dict(E=E, t1=mycc.t1, t2=mycc.t2, mo=tuple(mf.mo_coeff)), open(amp_f, "wb"))
Z = pickle.load(open(amp_f, "rb"))
E, t1, t2 = Z["E"], Z["t1"], Z["t2"]
norb, nelec = E["n"], (E["ne_a"], E["ne_b"])
res = dict(tag=tag, ffsim=version("ffsim"), norb=norb, nelec=nelec, mask=mask, mu=mu)
for reps in (1, 2):
    pairs_aa = [(p, p + 1) for p in range(norb - 1)]
    pairs_ab = [(p, p) for p in range(0, norb, 4)]
    pairs_bb = list(pairs_aa)
    ucj = ffsim.UCJOpSpinUnbalanced.from_t_amplitudes(
        t2, t1=t1, n_reps=reps, interaction_pairs=(pairs_aa, pairs_ab, pairs_bb)
    )
    dc = np.asarray(ucj.diag_coulomb_mats)
    res["reps%d" % reps] = dict(
        n_reps=int(ucj.n_reps),
        diag_coulomb_norm=[float(np.linalg.norm(x)) for x in dc.reshape(dc.shape[0], -1)]
        if dc.ndim > 3
        else float(np.linalg.norm(dc)),
        diag_coulomb_shape=list(dc.shape),
        orbrot_shape=list(np.asarray(ucj.orbital_rotations).shape),
    )
    if reps == 1:
        # exact simulation of the ansatz on the embedded problem: HF -> UCJ, then the energy in the embedded Hamiltonian and the weight on the top-k determinants of the exact ground state
        from pyscf import fci

        h1a, h1b = dmet.with_mu(E, mu)
        eri = (E["eaa"], E["eab"], E["ebb"])
        t0 = time.time()
        ref = ffsim.hartree_fock_state(norb, nelec)
        psi = ffsim.apply_unitary(ref, ucj, norb=norb, nelec=nelec)
        np.save("/tmp/ffsim_psi_%s.npy" % tag, psi)
        res["sim_seconds"] = round(time.time() - t0, 1)
        p = np.abs(psi) ** 2
        res["psi_norm"] = float(np.sum(p))
        res["hf_weight"] = float(p[0]) if psi.ndim == 1 else float(np.abs(psi.reshape(-1)[0]) ** 2)
        res["top_weights"] = [float(x) for x in np.sort(p.reshape(-1))[::-1][:5]]
json.dump(res, open("/tmp/ffsim_cmp_%s.json" % tag, "w"), indent=1)
print(json.dumps(res, indent=1)[:1800])
