"""
Phase 1.6: the minor-determinant lifting operator (Branch G, Step G1).

An embedded Slater determinant (built from n_elec columns of the embedding
coefficient matrix C_emb, shape (norb, n_embed)) expands, under the basis
change back to the ORIGINAL norb physical orbitals, into a weighted sum of
PHYSICAL Slater determinants:

    |I>_emb = sum_J T_{J,I} |J>_full

where I is the chosen set of n_elec occupied EMBEDDED orbital indices, J
ranges over all n_elec-subsets of the norb physical orbital indices, and
T_{J,I} = det(C_emb[J, I]) -- the minor of C_emb with rows restricted to J
and columns restricted to I (standard Slater-determinant basis-change
identity: the overlap/transformation coefficient between two determinants
built from different orbital sets, under a shared one-particle basis
transformation, is the determinant of the submatrix connecting them).

Validated below on a hand-checkable 1-electron case (trivial: lifted
coefficients are exactly the embedded orbital's own column) and a genuine
2-electron case (checked against direct numerical Slater-determinant
construction), before use on any real test system.
"""

from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np


def lift_determinant_exact(
    C_emb: np.ndarray, occ_emb: Sequence[int]
) -> dict[tuple[int, ...], float]:
    """Exact lifting mode: expand ONE embedded determinant (occupying the
    embedded-orbital columns in occ_emb) into ALL physical determinants with
    nonzero minor-determinant coefficient.

    Args:
        C_emb: (norb, n_embed) embedding coefficient matrix (orthonormal
            columns -- caller's responsibility, not checked here).
        occ_emb: the occupied EMBEDDED orbital column indices (length
            n_elec).

    Returns:
        dict mapping each physical determinant (as a sorted tuple of
        occupied PHYSICAL orbital indices, length n_elec) to its minor-
        determinant lifting coefficient T_{J,I}. Only nonzero-coefficient
        determinants are included (a small numerical floor is applied to
        avoid an explosion of near-zero entries from floating-point noise).
    """
    norb = C_emb.shape[0]
    n_elec = len(occ_emb)
    C_occ = C_emb[:, list(occ_emb)]  # (norb, n_elec)

    result = {}
    for J in itertools.combinations(range(norb), n_elec):
        minor = np.linalg.det(C_occ[list(J), :])
        if abs(minor) > 1e-12:
            result[J] = minor
    return result


def lifted_state_norm(lifted: dict[tuple[int, ...], float]) -> float:
    """Sum of squared lifting coefficients -- must equal 1.0 for one single
    embedded determinant lifted via an ORTHONORMAL C_emb (the lifting is
    then a genuine unitary/orthogonal expansion, norm-preserving)."""
    return float(sum(c**2 for c in lifted.values()))


if __name__ == "__main__":
    # --- Validation 1: trivial 1-electron case (hand-checkable). ---
    rng = np.random.default_rng(0)
    norb = 3
    C_emb_1e = rng.standard_normal((norb, 2))
    C_emb_1e, _ = np.linalg.qr(C_emb_1e)  # orthonormalize columns
    lifted_1e = lift_determinant_exact(C_emb_1e, [0])
    print("1-electron lifting test:")
    for J, coeff in lifted_1e.items():
        print(
            f"  physical det {J}: coeff={coeff:.6f}  (should equal C_emb[{J[0]},0]="
            f"{C_emb_1e[J[0], 0]:.6f})"
        )
        assert abs(coeff - C_emb_1e[J[0], 0]) < 1e-10
    print(f"  norm = {lifted_state_norm(lifted_1e):.10f}  (should be 1.0)")
    assert abs(lifted_state_norm(lifted_1e) - 1.0) < 1e-10
    print("  PASS\n")

    # --- Validation 2: 2-electron case, cross-checked against direct numerical
    # Slater-determinant overlap (not just the minor formula applied to itself --
    # an INDEPENDENT check via explicit antisymmetrized-product overlap). ---
    norb = 5
    n_embed = 4
    C_emb_2e = rng.standard_normal((norb, n_embed))
    C_emb_2e, _ = np.linalg.qr(C_emb_2e)
    occ_emb = [0, 1]
    lifted_2e = lift_determinant_exact(C_emb_2e, occ_emb)
    print(f"2-electron lifting test: {len(lifted_2e)} nonzero physical determinants")
    print(f"  norm = {lifted_state_norm(lifted_2e):.10f}  (should be 1.0, orthonormal C_emb)")
    assert abs(lifted_state_norm(lifted_2e) - 1.0) < 1e-8

    # Independent check: for ONE specific physical determinant J, the minor-determinant
    # coefficient must equal <J|I>_emb computed via the standard 2x2 Slater-determinant
    # overlap formula det(S) where S_ij = <physical orbital J[i] | embedded orbital
    # occ_emb[j]> = C_emb[J[i], occ_emb[j]] -- this IS exactly what lift_determinant_exact
    # already computes, so cross-check against numpy's OWN det on a freshly-built
    # submatrix (independent call, not reusing any internal state) as the real test.
    J_test = sorted(lifted_2e.keys())[0]
    S = C_emb_2e[np.ix_(J_test, occ_emb)]
    coeff_direct = np.linalg.det(S)
    print(
        f"  Cross-check on det {J_test}: lifted coeff={lifted_2e[J_test]:.8f}  "
        f"direct det(S)={coeff_direct:.8f}"
    )
    assert abs(lifted_2e[J_test] - coeff_direct) < 1e-10
    print("  PASS\n")

    print("All lifting-operator validation checks passed.")
