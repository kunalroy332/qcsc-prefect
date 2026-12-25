"""Spin-summed (spin-restricted) bath test on Fe2S2. Instead of the spin-resolved Schmidt bath of the BS-UHF determinant, the bath is built from the SPIN-AVERAGED density
Dbar = (Da + Db)/2 (non-idempotent: the antiparallel d-electrons give eigenvalues 1/2):
  environment block eigenvectors of Dbar:  lambda > 1-tol -> frozen core (doubly occupied),  lambda < tol -> discarded virtual,  otherwise -> bath.
The embedded Hamiltonian is then spin-restricted (alpha = beta) and commutes with S^2, so each fragment is solved with SU2-symmetric DMRG for the spin-pure singlet.
Energy pieces and spin pieces come from the spin-summed RDMs. usage: spinsum_scan.py <task> | count"""

import os
import pickle
import sys
import tempfile
import time

import group_scan as G
import numpy as np
from dmet_sqd.assembly.observables import local_spin, local_spin_pairs
from dmet_sqd.embedding import pipeline as D
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

PARTS = {"halves": (list(range(10)), list(range(10, 20)))}
for nm in ("grp_Fe1Fe2", "grp_Fe1Fe2T1", "grp_Fe1SbT1", "grp_Fe1Sb"):
    PARTS[nm] = G.PARTS[nm]
MUS = (-0.02, -0.007, 0.0, 0.01, 0.02)
TASKS = [(n, k, mu) for n in PARTS for k in (0, 1) for mu in MUS]


def embed_spinsum(P, frag, tol=1e-8):
    frag = sorted(frag)
    N = P.n
    env = [i for i in range(N) if i not in set(frag)]
    Dbar = 0.5 * (P.occ_a @ P.occ_a.T + P.occ_b @ P.occ_b.T)
    lam, v = np.linalg.eigh(Dbar[np.ix_(env, env)])
    core, bath = lam > 1 - tol, (lam >= tol) & (lam <= 1 - tol)
    Cc = np.zeros((N, int(core.sum())))
    Cc[env, :] = v[:, core]
    Cb = np.zeros((N, int(bath.sum())))
    Cb[env, :] = v[:, bath]
    Cf = np.zeros((N, len(frag)))
    Cf[frag, np.arange(len(frag))] = 1.0
    Dc = Cc @ Cc.T  # one spin
    J = np.einsum("pqrs,rs->pq", P.eri, Dc)
    K = np.einsum("prqs,rs->pq", P.eri, Dc)
    heff = P.h1 + 2 * J - K
    C = np.hstack([Cf, Cb])
    n = C.shape[1]
    t = lambda g: np.einsum("pqrs,pi,qj,rk,sl->ijkl", g, C, C, C, C, optimize=True)
    h1 = C.T @ heff @ C
    h1bare = C.T @ P.h1 @ C
    ne = P.nelec - 2 * Cc.shape[1]
    assert ne % 2 == 0
    eri = t(P.eri)
    return dict(
        frag=frag,
        n_frag=len(frag),
        n=n,
        ne=ne,
        n_core=Cc.shape[1],
        n_bath=Cb.shape[1],
        h1=h1,
        h1bare=h1bare,
        eri=eri,
        lam_bath=lam[bath].tolist(),
        n_mf=float(2 * np.trace(C.T @ Dbar @ C)),
    )


def solve_su2(E, mu, bond):
    n, nf = E["n"], E["n_frag"]
    h1 = E["h1"].copy()
    h1[:nf, :nf] -= mu * np.eye(nf)
    dr = DMRGDriver(
        scratch=tempfile.mkdtemp(prefix="su2e_"),
        symm_type=SymmetryTypes.SU2,
        n_threads=int(os.environ.get("OMP_NUM_THREADS", 8)),
        stack_mem=int(float(os.environ.get("B2_STACK_BYTES", "4e9"))),
    )
    idx = np.asarray(dr.orbital_reordering(h1, E["eri"]))
    p4 = np.ix_(idx, idx, idx, idx)
    dr.initialize_system(n_sites=n, n_elec=E["ne"], spin=0)
    mpo = dr.get_qc_mpo(h1e=h1[np.ix_(idx, idx)], g2e=E["eri"][p4], ecore=0.0, iprint=0)
    ket = dr.get_random_mps(tag="K", bond_dim=bond, nroots=1)
    sched = [max(bond // 4, 20)] * 4 + [max(bond // 2, 20)] * 4 + [bond] * 8
    e = dr.dmrg(
        mpo,
        ket,
        n_sweeps=30,
        bond_dims=sched,
        noises=[1e-4] * 4 + [1e-5] * 4 + [1e-6] * 4 + [0] * 4,
        thrds=[1e-9] * len(sched),
        iprint=0,
    )
    g1 = np.asarray(dr.get_1pdm(ket))
    Gm = np.asarray(dr.get_2pdm(ket)).transpose(0, 3, 1, 2)
    inv = np.argsort(idx)
    return float(e), g1[np.ix_(inv, inv)], Gm[np.ix_(inv, inv, inv, inv)]


if __name__ == "__main__":
    if sys.argv[1] == "count":
        print(len(TASKS))
        sys.exit()
    nm, k, mu = TASKS[int(sys.argv[1]) - 1]
    E = embed_spinsum(G.P, PARTS[nm][k])
    nf, n = E["n_frag"], E["n"]
    t0 = time.time()
    e, g1, Gm = solve_su2(E, mu, int(os.environ.get("BOND", "500")))
    v = E["h1"] - E["h1bare"]
    e_x = float(
        sum(np.sum(E["h1"][p] * g1[p]) + 0.5 * np.sum(E["eri"][p] * Gm[p]) for p in range(nf))
    )
    e_cross = float(sum(np.sum(v[p] * g1[p]) for p in range(nf)))
    M = local_spin_pairs(g1, Gm)
    frag = E["frag"]
    pos = {g: i for i, g in enumerate(frag)}
    grp = {
        a: local_spin(g1, Gm, [pos[x] for x in o])
        for a, o in G.GROUPS.items()
        if all(x in pos for x in o)
    }
    fe12 = (
        local_spin(g1, Gm, [pos[x] for x in G.GROUPS["Fe1"]], [pos[x] for x in G.GROUPS["Fe2"]])
        if ("Fe1" in grp and "Fe2" in grp)
        else None
    )
    out = dict(
        name=nm,
        k=k,
        mu=mu,
        frag=frag,
        n=n,
        n_core=E["n_core"],
        n_bath=E["n_bath"],
        ne=E["ne"],
        e_frag=e,
        e_x=e_x,
        e_cross=e_cross,
        n_frag=float(sum(g1[p, p] for p in range(nf))),
        s2row=M[:nf].sum(axis=1).tolist(),
        local_s2_fragment=local_spin(g1, Gm, range(nf)),
        s2_embedding=local_spin(g1, Gm, range(n)),
        local_s2_groups=grp,
        s_fe1_fe2=fe12,
        n_mf_embedding=E["n_mf"],
        seconds=time.time() - t0,
    )
    os.makedirs("spinsum_out", exist_ok=True)
    pickle.dump(out, open(f"spinsum_out/{nm}_{k}_mu{mu}.pkl", "wb"))
    print(
        f"{nm} frag{k} mu={mu}: embed {n} (core {E['n_core']}, bath {E['n_bath']}, ne {E['ne']}) E={e:.6f} N_frag={out['n_frag']:.4f} S2emb={out['s2_embedding']:.3f} S2loc={out['local_s2_fragment']:.3f} ({out['seconds']:.0f}s)",
        flush=True,
    )
