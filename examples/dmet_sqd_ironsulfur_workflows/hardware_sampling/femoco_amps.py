"""Embedded UCCSD amplitudes of one FeMoCo block at one chemical potential (runs on Roquo; the circuit build + IBM submission happen on the laptop where the credentials are).
usage: femoco_amps.py <mask> <mu> <outdir>      env STATE (femoco_state_bs7_235.npz), PKG (dir with dmet.py), FM_GROUPS (femoco_groups20.json), SAT_DIR (dir with sqd_fragment_solver.py + dmet_pipeline.py)
Output: <outdir>/amps_m<mask>_mu<mu>.pkl with E (embedding), t1, t2 (unrestricted UCCSD), mo (embedded semicanonical MOs), checks (HF energy gate, CC convergence, timing)."""

import importlib.util
import json
import os
import pickle
import sys
import time
import types

import numpy as np
from pyscf import ao2mo


def load_problem(state, pkgdir):
    pk = types.ModuleType("pkg")
    pk.__path__ = [pkgdir]
    sys.modules["pkg"] = pk
    for m in ("linalg_backends", "dmet"):
        sp = importlib.util.spec_from_file_location("pkg." + m, os.path.join(pkgdir, m + ".py"))
        mod = importlib.util.module_from_spec(sp)
        sys.modules[sp.name] = mod
        sp.loader.exec_module(mod)
    dmet = sys.modules["pkg.dmet"]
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
    return dmet, P


def block_orbitals(groups, mask):
    """orbital indices of the atom groups selected by the bitmask"""
    return sorted(o for i in range(len(groups)) if mask >> i & 1 for o in groups[i])


if __name__ == "__main__":
    mask, mu, outdir = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    os.makedirs(outdir, exist_ok=True)
    tgt = os.path.join(outdir, "amps_m%d_mu%s.pkl" % (mask, mu))
    if os.path.exists(tgt):
        print("exists", tgt)
        sys.exit(0)
    sys.path.insert(0, os.environ["SAT_DIR"])
    dmet, P = load_problem(os.environ["STATE"], os.environ["PKG"])
    groups = json.load(open(os.environ["FM_GROUPS"]))["groups"]
    from dmet_sqd.solvers import sqd_fragment as S

    E = dmet.embed(P, block_orbitals(groups, mask))
    n = E["n"]
    t0 = time.time()
    mf, mycc, _ = S.uccsd_amplitudes(E, mu)
    checks = dict(
        n=n,
        nelec=(E["ne_a"], E["ne_b"]),
        cc_converged=bool(mycc.converged),
        e_hf=float(mf.e_tot),
        e_cc_corr=float(mycc.e_corr),
        seconds=round(time.time() - t0, 1),
        t2_norms=[float(np.linalg.norm(x)) for x in mycc.t2],
        t1_norms=[float(np.linalg.norm(x)) for x in mycc.t1],
    )
    pickle.dump(
        dict(E=E, mu=mu, mask=mask, t1=mycc.t1, t2=mycc.t2, mo=tuple(mf.mo_coeff), checks=checks),
        open(tgt, "wb"),
    )
    print(json.dumps(checks), flush=True)
