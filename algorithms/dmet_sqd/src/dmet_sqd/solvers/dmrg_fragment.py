"""DMRG (block2, SZ symmetry) solver for an embedded fragment with SPIN-DEPENDENT integrals (h1_a != h1_b; (aa|aa), (aa|bb), (bb|bb)), returning the energy and spin-resolved
RDMs in the same convention as dmet.py / pyscf direct_uhf:  d1=(gamma_a, gamma_b), d2=(Gamma_aa, Gamma_ab, Gamma_bb) with Gamma[p,q,r,s] = <a+_p a+_r a_s a_q> (ab: p,q alpha; r,s beta).
Used for fragments too large for exact FCI (Fe4S4, FeMoco).  usage: import solve_dmrg."""

import os
import tempfile

import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes


def solve_dmrg(
    h1,
    eri,
    n,
    nelec,
    bond_dim=500,
    n_threads=None,
    n_sweeps=30,
    noise=True,
    iprint=0,
    tag="F",
    mps_init=None,
    reorder=False,
):
    """h1=(ha,hb); eri=(eaa,eab,ebb); nelec=(na,nb). Returns e, (ga,gb), (gaa,gab,gbb), ket."""
    nth = n_threads or int(
        os.environ.get("LSB_DJOB_NUMPROC", os.environ.get("OMP_NUM_THREADS", "4"))
    )
    driver = DMRGDriver(
        scratch=tempfile.mkdtemp(prefix="b2f_"),
        symm_type=SymmetryTypes.SZ,
        n_threads=nth,
        stack_mem=int(float(os.environ.get("B2_STACK_BYTES", "6e9"))),
    )
    h1 = tuple(np.asarray(x) for x in h1)
    eri = tuple(np.asarray(x) for x in eri)
    idx = None
    if reorder:  # Fiedler orbital ordering from the spin-averaged integrals; RDMs are permuted back after the solve
        g_avg = 0.25 * (eri[0] + eri[2] + eri[1] + eri[1].transpose(2, 3, 0, 1))
        idx = np.asarray(driver.orbital_reordering(0.5 * (h1[0] + h1[1]), g_avg))
        p4 = np.ix_(idx, idx, idx, idx)
        h1 = tuple(x[np.ix_(idx, idx)] for x in h1)
        eri = (eri[0][p4], eri[1][p4], eri[2][p4])
    driver.initialize_system(n_sites=n, n_elec=nelec[0] + nelec[1], spin=nelec[0] - nelec[1])
    mpo = driver.get_qc_mpo(h1e=h1, g2e=eri, ecore=0.0, iprint=iprint)
    ket = driver.get_random_mps(tag=tag, bond_dim=bond_dim, nroots=1)
    sched = [max(bond_dim // 4, 20)] * 4 + [max(bond_dim // 2, 20)] * 4 + [bond_dim] * 8
    noises = ([1e-4] * 4 + [1e-5] * 4 + [1e-6] * 4 + [0] * 4) if noise else [0]
    e = driver.dmrg(
        mpo,
        ket,
        n_sweeps=n_sweeps,
        bond_dims=sched,
        noises=noises,
        thrds=[1e-9] * len(sched),
        iprint=iprint,
    )
    d1 = driver.get_1pdm(ket)  # (2, n, n): alpha, beta
    d2 = driver.get_2pdm(ket)  # (3, n, n, n, n): aa, ab, bb  with <a+_i a+_j a_l a_k>
    d1 = np.asarray(d1)
    g = [
        np.asarray(x).transpose(0, 3, 1, 2) for x in d2
    ]  # block2 -> Gamma[p,q,r,s] = <a+_p a+_r a_s a_q> (axes verified against FCI to <1e-9)
    if idx is not None:
        inv = np.argsort(idx)
        d1 = np.stack([d1[0][np.ix_(inv, inv)], d1[1][np.ix_(inv, inv)]])
        g = [x[np.ix_(inv, inv, inv, inv)] for x in g]
    return float(e), (d1[0], d1[1]), (g[0], g[1], g[2]), ket
