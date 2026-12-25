"""DMET with a fragment correlation potential u (self-consistent 1-RDM matching), exact (FCI) fragments, Fe2S2 halves.

Outer loop
  1. global UHF of  H + u  (u: block-diagonal over the fragments, spin-dependent, symmetric), started from the previous determinant
  2. Schmidt bath/embedding from that determinant, embedded H built with the BARE one-body operator (u only enters through the determinant)
  3. FCI of each fragment at the current mu -> fragment 1-RDMs
  4. mismatch  dg_x^s = gamma_MF,xx^s - gamma_FCI,xx^s  (fragment-orbital block);  u_x^s <- u_x^s + eta * dg_x^s   (a too-occupied orbital is raised in energy)
  5. stop when max|dg| < tol; report E_DMET (assembled with the bare Hamiltonian) every iteration
Safeguards: damping eta, step clipping, UHF kept in the same broken-symmetry basin (initial density from the previous iteration), mu re-fitted by secant once per iteration.
usage: corr_potential.py [eta=0.5] [iters=12]
"""

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
from dmet_sqd.embedding import pipeline as D
from pyscf import gto, scf

Pool = get_context("fork").Pool
base = os.environ.get("FE2S2_DATA", "data/")
meta = np.load(base + "fe2s2_redo_fragment_metadata.npz")
ERI = np.load(base + "fe2s2_full_eri.npy")
H1 = np.array(meta["full_system_h1e"])
ECORE = float(meta["full_system_ecore"])
N = H1.shape[0]
MOA0, MOB0 = (
    np.load(base + "fe2s2_bsuhf_CORRECT_mo_a.npy"),
    np.load(base + "fe2s2_bsuhf_CORRECT_mo_b.npy"),
)
E_DMRG = -116.60541706529946
FRAGS = [list(range(10)), list(range(10, 20))]


def uhf_with_u(u_a, u_b, dm0):
    mol = gto.M(verbose=0)
    mol.nelectron = 30
    mol.spin = 0
    mol.incore_anyway = True
    mf = scf.UHF(mol)
    mf.get_hcore = lambda *a: np.stack([H1 + u_a, H1 + u_b])
    mf.get_ovlp = lambda *a: np.eye(N)
    mf._eri = ERI
    mf.energy_nuc = lambda *a: ECORE
    mf.conv_tol = 1e-11
    mf.max_cycle = 300
    mf.kernel(dm0=dm0)
    if not mf.converged:
        mf.level_shift = 0.3
        mf.kernel(dm0=mf.make_rdm1())
    return mf


def fci_job(args):
    E, mu = args
    e, d1, d2, _ = D.solve_fci(E, mu)
    t = D.fragment_terms(E, d1, d2)
    nf = E["n_frag"]
    return dict(terms=t, g_a=np.array(d1[0])[:nf, :nf], g_b=np.array(d1[1])[:nf, :nf], e=e)


if __name__ == "__main__":
    eta = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    mu = float(os.environ.get("MU", "-0.007"))
    u_a, u_b = np.zeros((N, N)), np.zeros((N, N))
    dm0 = np.stack([MOA0[:, :15] @ MOA0[:, :15].T, MOB0[:, :15] @ MOB0[:, :15].T])
    hist = []
    for it in range(iters):
        t0 = time.time()
        mf = uhf_with_u(u_a, u_b, dm0)
        dm0 = mf.make_rdm1()
        # Problem with the BARE Hamiltonian but the u-dependent determinant
        P = D.Problem(H1, ERI, ECORE, 30, 0, mf.mo_coeff[0], mf.mo_coeff[1], float(mf.e_tot))
        embs = [D.embed(P, f, 1e-10) for f in FRAGS]
        with Pool(2) as pool:
            res = pool.map(fci_job, [(E, mu) for E in embs])
        e_dmet = D.assemble(P, [r["terms"] for r in res])
        n_tot = sum(r["terms"]["n_frag"] for r in res)
        # mismatch on fragment orbital blocks, mean-field density from the u-determinant (same basis as the fragments)
        dga = [dm0[0][np.ix_(f, f)] - r["g_a"] for f, r in zip(FRAGS, res)]
        dgb = [dm0[1][np.ix_(f, f)] - r["g_b"] for f, r in zip(FRAGS, res)]
        # note: E["frag"] orbitals appear first in the embedding basis in sorted order, and FRAGS are sorted, so the blocks align
        mis = max(max(np.abs(x).max() for x in dga), max(np.abs(x).max() for x in dgb))
        hist.append(
            dict(
                iter=it,
                e_dmet=float(e_dmet),
                err=float(e_dmet - E_DMRG),
                n_total=float(n_tot),
                mismatch=float(mis),
                e_uhf=float(mf.e_tot),
                u_norm=float(np.linalg.norm(u_a) + np.linalg.norm(u_b)),
                sz=float(0.5 * np.trace(dm0[0] - dm0[1])),
                seconds=round(time.time() - t0),
            )
        )
        print(
            f"it {it:2d}: E_DMET(FCI)={e_dmet:.6f} vs DMRG {1e3 * (e_dmet - E_DMRG):+8.2f} mHa  N={n_tot:.3f}  max|dg|={mis:.4f}  E_UHF={mf.e_tot:.6f}  |u|={hist[-1]['u_norm']:.3f}  ({hist[-1]['seconds']}s)",
            flush=True,
        )
        json.dump(
            hist, open(f"corr_potential_eta{eta}_{os.environ.get('TAG', '')}.json", "w"), indent=1
        )
        if mis < 2e-3:
            print("converged")
            break
        for f, a, b in zip(FRAGS, dga, dgb):
            clip = float(os.environ.get("CLIP", "0.1"))
            if os.environ.get("DIAG") == "1":
                a, b = np.diag(np.diag(a)), np.diag(np.diag(b))
            step_a, step_b = np.clip(eta * a, -clip, clip), np.clip(eta * b, -clip, clip)
            u_a[np.ix_(f, f)] += 0.5 * (step_a + step_a.T)
            u_b[np.ix_(f, f)] += 0.5 * (step_b + step_b.T)
        # mu update: secant-free single correction using the population error and a nominal slope
        mu += 0.2 * (30.0 - n_tot) / 30.0
