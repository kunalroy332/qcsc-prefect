"""Option 1 (natural-orbital-projector bath), per the coordinator's
corrected overnight scope: a GENERALIZATION of
dmet_meanfield_bath.classify_environment_orbitals /
route_b_environment_density_bath that accepts a genuinely CORRELATED
(non-idempotent) 1-RDM instead of an idempotent occupied-orbital
coefficient matrix.

Key insight validated by direct source reading (dmet_meanfield_bath.py):
both existing functions build `d_bb = c_env @ c_env.T` -- the
environment-restricted density block -- from occupied-orbital columns,
then diagonalize it. For an idempotent single-determinant density, this
IS the environment block of the 1-RDM (c_env @ c_env.T is exactly the
occupied-projector restricted to env indices). The generalization is
direct: build `d_bb` from the ACTUAL correlated 1-RDM's environment
block instead of reconstructing it from occupied columns, then apply the
IDENTICAL eigenvalue-based classification (eigenvalue near 1 = core,
near 0 = virtual, in between = bath) -- this is exactly the prescription
in both literature references the user shared (Guan & Jiang
arXiv:2607.08178; the LO-DMET/AO-DMET paper, github.com/ccme-tmc/
IPDMET-data, Section 2.1: "diagonalize the environment block of the
1-RDM... eigenvectors with eigenvalue=1 correspond to core orbitals and
eigenvalue in (0,1) correspond to bath orbitals").

CRITICAL VALIDATION (per this project's established discipline, and the
coordinator's explicit instruction): this generalization MUST reduce
EXACTLY to the existing, validated route_b_environment_density_bath when
fed an idempotent density -- verified below as a regression test before
trusting this on any genuinely correlated density.

NOT YET DONE (explicitly deferred per coordinator's hard stop): sampling
or SQD recovery on any embedded Hamiltonian built from this new bath.
This file ONLY builds and validates the bath construction itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from dmet_sqd.embedding.mean_field_bath import MeanFieldBath


def correlated_density_bath(
    rdm1_full: np.ndarray,
    frag_indices: list[int],
    env_indices: list[int],
    n_tol: float = 1e-10,
) -> MeanFieldBath:
    """Generalized Schmidt-type bath construction from a CORRELATED
    (possibly non-idempotent) 1-RDM, one spin channel.

    Args:
        rdm1_full: (norb, norb) 1-RDM in the chemist convention
            D[p,q] = <p^dagger q>, SAME physical basis as frag_indices/
            env_indices refer to (e.g. the embedding/original orbital
            basis, NOT some other solver-internal basis -- caller's
            responsibility to rotate first if needed, exactly as this
            project already does throughout for CCSD/SQD/FCI RDMs).
        frag_indices, env_indices: same convention as the existing
            mean-field bath functions.
        n_tol: eigenvalues within n_tol of 0 or 1 are core/virtual
            (unentangled), same role as the existing functions' n_tol.

    Returns:
        A MeanFieldBath (same type as the existing mean-field
        constructions, so everything downstream -- embedded_hamiltonian_
        with_mu, the energy-assembly formula, etc. -- works unchanged).
    """
    d_bb = rdm1_full[np.ix_(env_indices, env_indices)]
    # Symmetrize defensively (should already be exactly symmetric for a
    # physical 1-RDM, but correlated solvers can leave tiny asymmetric
    # numerical noise -- eigh requires/assumes symmetric input).
    d_bb = 0.5 * (d_bb + d_bb.T)

    n_vals, u_vecs = np.linalg.eigh(d_bb)

    is_core = n_vals > 1.0 - n_tol
    is_virtual = n_vals < n_tol
    is_bath = ~is_core & ~is_virtual

    entanglement_strength = np.minimum(np.abs(n_vals), np.abs(1.0 - n_vals))
    bath_order = np.argsort(entanglement_strength[is_bath])[::-1]
    bath_idx = np.where(is_bath)[0][bath_order]

    bath_coeffs = u_vecs[:, bath_idx]
    lambdas = np.sqrt(np.clip(n_vals[bath_idx], 0.0, 1.0))

    return MeanFieldBath(
        frag_indices=tuple(frag_indices),
        env_indices=tuple(env_indices),
        bath_coeffs=bath_coeffs,
        lambdas=lambdas,
    )


def classify_environment_orbitals_correlated(
    rdm1_full: np.ndarray,
    frag_indices: list[int],
    env_indices: list[int],
    n_tol: float = 1e-10,
) -> dict:
    """Generalized core/bath/virtual classification from a correlated
    1-RDM -- same return-dict shape as dmet_meanfield_bath.
    classify_environment_orbitals, for drop-in use with
    embedded_hamiltonian_with_mu's downstream V_core construction."""
    d_bb = rdm1_full[np.ix_(env_indices, env_indices)]
    d_bb = 0.5 * (d_bb + d_bb.T)
    n_vals, u_vecs = np.linalg.eigh(d_bb)

    is_core = n_vals > 1.0 - n_tol
    is_virtual = n_vals < n_tol
    is_bath = ~is_core & ~is_virtual

    # core orbitals expressed back in the FULL norb-dimensional basis:
    # u_vecs' columns are already in the env-restricted INDEX space
    # (dimension n_env), so embed via zero-padding at env_indices,
    # matching the full_coeffs() convention used elsewhere in this module.
    norb = rdm1_full.shape[0]
    n_core = int(np.sum(is_core))
    core_coeffs_full_basis = np.zeros((norb, n_core))
    core_coeffs_full_basis[env_indices, :] = u_vecs[:, is_core]

    return {
        "n_core": n_core,
        "n_bath": int(np.sum(is_bath)),
        "n_virtual": int(np.sum(is_virtual)),
        "core_coeffs": u_vecs[:, is_core],
        "core_occupations": n_vals[is_core],
        "core_coeffs_full_basis": core_coeffs_full_basis,
    }


def _regression_test_reduces_to_meanfield_case():
    """MANDATORY validation per project discipline: when rdm1_full is
    built from an idempotent occupied-orbital projector (D = C_occ @
    C_occ.T), correlated_density_bath / classify_environment_orbitals_
    correlated must reproduce route_b_environment_density_bath /
    classify_environment_orbitals EXACTLY (same bath subspace, same
    core/bath/virtual counts) -- this is the regression check that
    justifies calling this a true generalization rather than a different,
    incompatible construction."""
    from dmet_sqd.embedding.mean_field_bath import (
        classify_environment_orbitals,
        compare_bath_subspaces,
        route_b_environment_density_bath,
    )

    rng = np.random.default_rng(42)
    norb = 12
    nocc = 5
    frag_indices = [0, 1, 2, 3]
    env_indices = [4, 5, 6, 7, 8, 9, 10, 11]

    # Random orthonormal occupied-orbital coefficient matrix (idempotent
    # density case).
    rand_mat = rng.standard_normal((norb, norb))
    q, _ = np.linalg.qr(rand_mat)
    mo_coeff_occ = q[:, :nocc]
    d_full = mo_coeff_occ @ mo_coeff_occ.T  # idempotent, D^2 = D

    # Existing, validated mean-field construction.
    bath_meanfield = route_b_environment_density_bath(
        mo_coeff_occ, frag_indices, env_indices, n_tol=1e-10
    )
    cls_meanfield = classify_environment_orbitals(
        mo_coeff_occ, frag_indices, env_indices, n_tol=1e-10
    )

    # New, generalized construction fed the SAME density (reconstructed
    # from the idempotent occupied-orbital matrix, as any correlated
    # solver's 1-RDM would be fed in general).
    bath_general = correlated_density_bath(d_full, frag_indices, env_indices, n_tol=1e-10)
    cls_general = classify_environment_orbitals_correlated(
        d_full, frag_indices, env_indices, n_tol=1e-10
    )

    assert cls_meanfield["n_core"] == cls_general["n_core"], (
        cls_meanfield["n_core"],
        cls_general["n_core"],
    )
    assert cls_meanfield["n_bath"] == cls_general["n_bath"], (
        cls_meanfield["n_bath"],
        cls_general["n_bath"],
    )
    assert cls_meanfield["n_virtual"] == cls_general["n_virtual"], (
        cls_meanfield["n_virtual"],
        cls_general["n_virtual"],
    )
    assert bath_meanfield.n_bath == bath_general.n_bath

    # Subspace comparison (not column-by-column, per this project's own
    # established discipline for comparing bath constructions).
    comparison = compare_bath_subspaces(bath_meanfield, bath_general, norb)
    print("Regression test: meanfield vs correlated-density-bath on an IDEMPOTENT density")
    print(f"  n_core: meanfield={cls_meanfield['n_core']}  general={cls_general['n_core']}")
    print(f"  n_bath: meanfield={cls_meanfield['n_bath']}  general={cls_general['n_bath']}")
    print(
        f"  n_virtual: meanfield={cls_meanfield['n_virtual']}  general={cls_general['n_virtual']}"
    )
    print(f"  bath subspace comparison: {comparison}")

    assert comparison["projector_frobenius_diff"] < 1e-10, comparison
    print(
        "  PASS: correlated_density_bath reduces exactly to the validated "
        "mean-field construction on an idempotent density."
    )

    # Idempotency/orthogonality identities on the NEW construction's own output.
    full_coeffs = bath_general.full_coeffs(norb)
    gram = full_coeffs.T @ full_coeffs
    identity_err = np.max(np.abs(gram - np.eye(full_coeffs.shape[1])))
    print(f"  New bath's own full_coeffs Gram-matrix orthonormality error: {identity_err:.3e}")
    assert identity_err < 1e-10, identity_err
    print("  PASS: new bath construction's embedding basis is itself orthonormal.")

    return True


if __name__ == "__main__":
    _regression_test_reduces_to_meanfield_case()
    print("\nAll regression checks passed.")
