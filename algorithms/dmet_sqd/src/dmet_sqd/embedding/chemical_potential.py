"""
DMET chemical-potential fit: fixes the electron-number leakage that occurs
when bath orbitals are truncated (dropping small singular values breaks
exact electron-count conservation in the embedded 1-RDM -- see
build_fragment_lucj_fe2s2.py's run log, which found 26.25 electrons in an
18-orbital embedded space that should hold ~15).

Method (global chemical potential, the simpler of the two standard DMET
variants): add a term -mu * sum_i n_i (i.e. -mu * Identity, restricted to
the FRAGMENT's own orbitals only, not the bath) to the embedded one-body
Hamiltonian, then re-run the embedded mean-field (RHF) self-consistently.
Tune mu via 1D root-finding so that the embedded RHF's electron count on
the fragment-only orbitals matches the fragment's correct physical share
of the total system (computed from the FULL system's converged 1-RDM
BEFORE embedding, i.e. trace(rdm1[frag, frag]) -- the fragment-local
occupation implied by the correlated reference, which is what the
embedding is supposed to reproduce).

References:
  - G. Knizia, G. K.-L. Chan, "Density Matrix Embedding: A Simple
    Alternative to Dynamical Mean-Field Theory", Phys. Rev. Lett. 109,
    186404 (2012). arXiv:1204.5783. (Introduces the correlation/chemical
    potential term, their Eq. 5 and surrounding discussion.)
  - S. Wouters, C. A. Jimenez-Hoyos, Q. Sun, G. K.-L. Chan, "A Practical
    Guide to Density Matrix Embedding Theory in Quantum Chemistry",
    J. Chem. Theory Comput. 12, 2706 (2016). doi:10.1021/acs.jctc.6b00316.
    (Section 2.3-2.4: step-by-step chemical-potential fitting procedure,
    global vs. fragment-local variants -- this module implements the
    GLOBAL variant, i.e. one scalar mu per fragment, applied uniformly to
    all of that fragment's own orbitals.)

NOTE on scope: this fits mu to match ELECTRON COUNT on the fragment's own
orbitals (the simplest, most standard target). It does NOT also do the
full DMET self-consistency loop (re-deriving the correlation potential from
a correlated low-level solver and iterating fragment<->global density
matching to convergence) -- that is a further refinement beyond what the
plan scoped for this iteration. This mu-fit is the minimum necessary fix
to get a PHYSICALLY SENSIBLE (not wildly fractional) electron count out of
a truncated-bath embedding, which is what broke in the earlier run.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def embedded_rhf_nelec_fragment(
    h1e_embed: np.ndarray,
    eri_embed: np.ndarray,
    n_embed: int,
    n_elec_embed: int,
    n_frag: int,
    mu: float,
) -> tuple[float, "object"]:
    """Run embedded RHF with a chemical potential -mu applied to the
    fragment's own n_frag orbitals (the first n_frag columns/rows of the
    embedded basis, by the FragmentEmbedding.full_coeffs convention), and
    return (electron count on fragment orbitals only, the mf object)."""
    from pyscf import gto, scf

    mol = gto.M(verbose=0)
    mol.nelectron = n_elec_embed
    mol.spin = 0
    mol.incore_anyway = True

    h1e_mu = h1e_embed.copy()
    h1e_mu[:n_frag, :n_frag] -= mu * np.eye(n_frag)

    mf = scf.RHF(mol)
    mf.get_hcore = lambda *args: h1e_mu
    mf.get_ovlp = lambda *args: np.eye(n_embed)
    mf._eri = eri_embed
    mf.energy_nuc = lambda *args: 0.0
    mf.conv_tol = 1e-10
    mf.max_cycle = 100
    mf = mf.newton()
    mf.max_cycle = 100
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"embedded RHF with mu={mu} did not converge")

    dm = mf.make_rdm1()
    nelec_frag = float(np.trace(dm[:n_frag, :n_frag]))
    return nelec_frag, mf


def fit_chemical_potential(
    h1e_embed: np.ndarray,
    eri_embed: np.ndarray,
    n_embed: int,
    n_elec_embed_guess: int,
    n_frag: int,
    target_nelec_frag: float,
    mu_bracket: tuple[float, float] = (-2.0, 2.0),
    xtol: float = 1e-4,
) -> tuple[float, float, "object"]:
    """Root-find mu such that the embedded RHF's electron count on the
    fragment's own orbitals matches target_nelec_frag.

    n_elec_embed_guess is held FIXED (we are not also varying the total
    embedded electron count here, only how mu redistributes occupation
    between the fragment orbitals and the bath orbitals within that fixed
    total) -- this is the standard DMET chemical-potential fit, which
    adjusts the fragment/bath occupation split, not the grand total.

    Returns (fitted mu, achieved fragment electron count, final mf object).
    """

    def residual(mu: float) -> float:
        nelec_frag, _ = embedded_rhf_nelec_fragment(
            h1e_embed, eri_embed, n_embed, n_elec_embed_guess, n_frag, mu
        )
        return nelec_frag - target_nelec_frag

    lo, hi = mu_bracket
    r_lo, r_hi = residual(lo), residual(hi)
    if r_lo * r_hi > 0:
        raise RuntimeError(
            f"chemical potential root not bracketed in {mu_bracket}: "
            f"residual(lo={lo})={r_lo:.4f}, residual(hi={hi})={r_hi:.4f}. "
            f"Widen mu_bracket."
        )
    mu_fit = brentq(residual, lo, hi, xtol=xtol)
    nelec_achieved, mf_final = embedded_rhf_nelec_fragment(
        h1e_embed, eri_embed, n_embed, n_elec_embed_guess, n_frag, mu_fit
    )
    return mu_fit, nelec_achieved, mf_final
