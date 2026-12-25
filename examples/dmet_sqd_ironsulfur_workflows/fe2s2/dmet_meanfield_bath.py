"""
SINGLE-SHOT DMET implementation (see DMET_PHASED_PLAN.md for the full
terminology table -- this module implements exactly: fixed UHF
determinant, fixed bath, correlation potential u=0, global chemical
potential mu_glob fit by root-finding).

**REQUIRED PRECONDITION, found via build_broken_symmetry_testcase.py**:
every function here (route_a_occupied_svd_bath, route_b_environment_
density_bath) assumes `mo_coeff_occ` is orthonormal in the PLAIN
dot-product sense: `mo_coeff_occ.T @ mo_coeff_occ == I`. This holds
automatically for FCIDUMP-derived active-space orbitals (always given in
an orthonormal MO basis by convention) -- every test on Fe2S2/FeMoco so
far used exactly that path. It does NOT hold for raw PySCF `mo_coeff`
taken directly from an AO basis calculation: PySCF's mo_coeff is
orthonormal only with respect to the AO OVERLAP matrix S
(`mo_coeff.T @ S @ mo_coeff == I`), which differs from plain
orthonormality whenever the AO basis itself is non-orthogonal (true for
essentially every real Gaussian basis set, e.g. STO-3G). Silently passing
such coefficients in gives WRONG bath orbitals with no error raised (this
was caught only by comparing Route A and Route B results against each
other on a genuinely broken-symmetry test case, where they disagreed
until this was fixed -- see DMET_PHASED_PLAN.md Sec 5 log and
test_dmet_meanfield_bath.py's orthonormality regression test). If feeding
in AO-basis mo_coeff directly, transform first via `S^(1/2) @ mo_coeff`
(see build_broken_symmetry_testcase.py's `scipy_sqrtm` helper).

This replaces
bath_partition.py's earlier CCSD-1-RDM-based construction, which is a
different, separate "correlated-density embedding extension" (per
DMET_PHASED_PLAN.md's terminology) -- not standard single-shot DMET, and
not used by anything in this module.

Implements:
  - Mean-field (Slater determinant) Schmidt-decomposition bath orbitals,
    per spin channel, following Knizia & Chan, Phys. Rev. Lett. 109, 186404
    (2012) [arXiv:1204.5783], Eq. 3-11. TWO equivalent constructions are
    provided and must be cross-validated against each other (never by
    comparing individual orbital columns -- see DMET_PHASED_PLAN.md Sec 5):
      - route_a_occupied_svd_bath: SVD of the fragment-restricted occupied
        MO coefficient block (Eq. 5-11).
      - route_b_environment_density_bath: eigendecomposition of the
        environment-restricted one-particle density block (the
        "equivalent... environment density formulation" in Wouters et al.,
        their Eq. 12 and surrounding discussion).
  - The interacting-bath embedded Hamiltonian with a GLOBAL chemical
    potential mu (one scalar, shared across all fragments, acting only on
    each fragment's own orbitals -- never the bath), per Wouters,
    Jimenez-Hoyos, Sun, Chan, J. Chem. Theory Comput. 12, 2706 (2016)
    [arXiv:1603.08443], Eq. 16-18 for the embedded Hamiltonian and Eq. 36
    for the secant-method root-finding condition on mu
    (N_fragments(mu) = N_occ).
  - This is exactly the "single-shot embedding" variant in Wouters et
    al.'s terminology (Sec 5, "using no correlation potential (u_kl=0) and
    only matching the total number of electrons with a global chemical
    potential mu_glob") -- i.e. mu-only, WITHOUT the outer BFGS
    correlation-potential self-consistency loop (their Algorithm 1,
    line 18, and Eq. 29-35), which is "self-consistent DMET" in
    DMET_PHASED_PLAN.md's terminology and a separate, later phase.

SPIN-RESOLVED CONSTRUCTION: for a broken-symmetry, collinear UHF
determinant |Phi_UHF> = |Phi_alpha>|Phi_beta>, the one-particle density is
block-diagonal in spin (no spin-orbit coupling). This module runs each
Route separately per spin channel (call once with alpha occupied
coefficients, once with beta). NOTE (do not overclaim): DMET does not
*require* two separately-constructed spatial baths -- a full spin-orbital
Schmidt decomposition, or a shared spatial embedding basis with
spin-dependent low-level densities, are also valid equivalent
representations. For this collinear UHF implementation, separate alpha/
beta treatment is simply the clearest and safest choice, not the only
correct one. See DMET_PHASED_PLAN.md Sec 2.

SCOPE CAVEAT ON THE qc-dmet-INSPIRED SELECTION LOGIC IN ROUTE B: the
sort-by-entanglement-strength/select-by-threshold pattern in
route_b_environment_density_bath was adapted from qc-dmet
(S. Wouters, https://github.com/sebwouters/qc-dmet), but qc-dmet's own
construction is restricted/RHF-only and operates on a SPIN-SUMMED 1-RDM
with occupations in [0, 2] (confirmed by direct source inspection of
qcdmet_helper.py's constructbath -- no uhf.py or any unrestricted code
exists in that repo). That [0,2] convention implicitly assumes alpha and
beta occupy the SAME spatial orbitals (true for RHF, false in general for
a genuinely broken-symmetry UHF determinant where mo_coeff differs by
spin). Using a spin-summed density for a broken-symmetry case would
conflate two physically different occupied spaces into one matrix and
diagonalizing THAT does not correspond to either spin channel's own
Schmidt decomposition -- this is precisely the mistake made earlier in
this project (see bath_partition.py, superseded) before this correction.
What we actually reuse from qc-dmet is only the SELECTION ALGORITHM
PATTERN (sort by distance from the nearest occupation boundary, select
the most-entangled modes up to a target count), applied per spin channel
to each spin's own [0,1]-convention density block separately -- never to
a spin-summed matrix. Fe2S2's UHF solution happens to have mo_a == mo_b
exactly (verified: max|mo_a-mo_b|=0.0, i.e. it is actually a restricted
solution found via the UHF code path), so this distinction has not yet
been exercised on a genuinely spin-broken test case; FeMoco's active-space
UHF solution should be checked for this explicitly (via the same
max|mo_a-mo_b| check) before assuming the per-spin construction and the
spin-summed shortcut would give the same answer there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass
class MeanFieldBath:
    """Bath orbitals for one fragment, one spin channel, from the
    Knizia-Chan Eq. 3-11 construction."""

    frag_indices: tuple[int, ...]
    env_indices: tuple[int, ...]
    bath_coeffs: np.ndarray  # (n_env, n_bath) -- bath orbitals in the env basis
    lambdas: np.ndarray  # (n_bath,) singular values, in [0, 1]

    @property
    def n_frag(self) -> int:
        return len(self.frag_indices)

    @property
    def n_bath(self) -> int:
        return self.bath_coeffs.shape[1]

    @property
    def n_embed(self) -> int:
        return self.n_frag + self.n_bath

    def full_coeffs(self, norb: int) -> np.ndarray:
        coeffs = np.zeros((norb, self.n_embed))
        for col, idx in enumerate(self.frag_indices):
            coeffs[idx, col] = 1.0
        for col, idx in enumerate(self.env_indices):
            coeffs[idx, self.n_frag :] = self.bath_coeffs[col, :]
        return coeffs


def route_a_occupied_svd_bath(
    mo_coeff_occ: np.ndarray,
    frag_indices: list[int],
    env_indices: list[int],
    n_tol: float = 1e-10,
) -> MeanFieldBath:
    """ROUTE A (occupied-orbital Schmidt construction) -- DMET bath
    orbitals from a mean-field Slater determinant's occupied MO
    coefficients, for ONE spin channel, per Knizia-Chan Eq. 3-11.

    Equivalently (verified numerically in test_dmet_meanfield_bath.py /
    DMET_PHASED_PLAN.md Sec 5): diagonalizing M^sigma = (C_A^sigma)^dagger
    C_A^sigma gives eigenvalues n_i^sigma = lambda_i^2, where lambda_i are
    this function's SVD singular values of C_A^sigma directly. This
    function uses the SVD form; `route_a_eigendecomposition_check` in this
    module cross-checks the eigendecomposition form gives the same
    n_i^sigma, as an internal self-consistency check (not a Route A vs
    Route B check -- that is `route_b_environment_density_bath` below).

    Args:
        mo_coeff_occ: (norb, nocc) occupied-MO coefficient matrix for ONE
            spin channel (pass mo_coeff[:, :nocc] from a converged
            RHF/UHF/ROHF calculation). For a broken-symmetry UHF
            determinant, call this once with the alpha occupied block and
            once with the beta occupied block -- see module docstring
            Sec 2 (spin-resolved construction) and DMET_PHASED_PLAN.md.
        frag_indices: orbital indices (into the norb basis) in fragment A.
        env_indices: orbital indices in the environment (= all indices not
            in frag_indices, for a two-fragment split with no separate
            unlabeled rest-of-system).
        n_tol: occupation-number tolerance, in the SAME units/meaning as
            Route B's n_tol (i.e. this filters on n_i = lambda_i^2, NOT on
            lambda_i directly -- modes with n_i < n_tol or n_i > 1-n_tol
            are excluded as unentangled; n_i ~ 0 or ~1 both mean "not
            entangled". See Eq. 11's 1/sqrt(1-lambda^2) factor, which
            blows up as lambda->1, i.e. n_i->1). Using the SAME-UNITS
            tolerance as Route B is required for a meaningful Route A vs
            B comparison at a given tolerance -- an earlier version of
            this function took a raw lambda-space tolerance, which caused
            a spurious Route A/B disagreement on real Fe2S2 data purely
            from a lambda-vs-lambda^2 unit mismatch at the filter boundary
            (see DMET_PHASED_PLAN.md Sec 5 validation log). This is a
            NUMERICAL-NOISE-ONLY cutoff for Phase 1 (per
            DMET_PHASED_PLAN.md Sec 3): use 1e-12 to 1e-10 once a clean
            noise floor is established for a given mean-field calculation
            (see phase1_validate_fe2s2.py's empirical determination of the
            right scale for Fe2S2's UHF solution specifically -- do not
            assume 1e-10 is universally tight enough). Physical truncation
            of genuinely-entangled (0 << n_i << 1) modes is the separate
            "compressed-bath extension" (Phase 3), not Phase 1.

    Returns:
        A MeanFieldBath with up to n_frag bath orbitals -- fewer whenever
        some of the fragment's occupied-orbital overlap is exactly (to
        numerical precision) unentangled with the environment, i.e. some
        fragment orbitals are effectively fully occupied/unoccupied on
        their own, with no partial sharing with the environment in this
        determinant. n_bath = n_frag only in the generic case where every
        fragment-overlap mode is partially entangled.
    """
    c_frag = mo_coeff_occ[frag_indices, :]  # (n_frag, nocc)
    u, lam, vh = np.linalg.svd(c_frag, full_matrices=False)
    # BUG FIX #1 (found via Phase 1 Route A/B cross-validation on real
    # Fe2S2 data, DMET_PHASED_PLAN.md Sec 5): lambda_r -> 1 means that
    # occupied combination is ENTIRELY on the fragment (unentangled,
    # unitary overlap with env), not a genuine bath mode -- Eq. 11's bath
    # construction divides by sqrt(1 - lambda_r^2), which blows up there.
    # The filter must be symmetric (0 < n_i < 1), not just lambda_r >
    # some one-sided cutoff -- an asymmetric filter silently let
    # lambda_r ~ 1 modes through as garbage near-singular "bath
    # orbitals", which is exactly what caused Route A's bath COUNT to
    # disagree with Route B's (10 vs 5) on real data.
    #
    # BUG FIX #2: filter in n_i = lambda^2 space (same units as Route B's
    # n_tol), not in raw lambda space -- comparing a lambda-space cutoff
    # against an n_i-space cutoff with the SAME numeric tolerance value
    # caused a second, separate spurious Route A/B disagreement (2 vs 0
    # bath orbitals) purely from the unit mismatch, not a real physics
    # difference. See DMET_PHASED_PLAN.md Sec 5 validation log.
    n_i = lam**2
    keep = (n_i > n_tol) & (n_i < 1.0 - n_tol)
    lam_kept = lam[keep]
    v_kept = vh[keep, :].T  # (nocc, n_bath)

    c_env = mo_coeff_occ[env_indices, :]  # (n_env, nocc)
    # Eq. 11: bath orbital r = sum_mu C[k in B, mu] * V[mu, r] / sqrt(1 - lambda_r^2)
    denom = np.sqrt(np.clip(1.0 - lam_kept**2, 1e-14, None))
    bath_coeffs = (c_env @ v_kept) / denom[np.newaxis, :]

    # normalize defensively (should already be unit-norm from the construction,
    # but guard against the denom clipping above introducing tiny deviations
    # for lambda_r very close to 1).
    norms = np.linalg.norm(bath_coeffs, axis=0)
    bath_coeffs = bath_coeffs / norms[np.newaxis, :]

    return MeanFieldBath(
        frag_indices=tuple(frag_indices),
        env_indices=tuple(env_indices),
        bath_coeffs=bath_coeffs,
        lambdas=lam_kept,
    )


def route_a_eigendecomposition_check(
    mo_coeff_occ: np.ndarray, frag_indices: list[int]
) -> np.ndarray:
    """Internal self-consistency check for Route A: diagonalize
    M^sigma = (C_A^sigma)^dagger C_A^sigma directly (not via SVD of
    C_A^sigma) and return its eigenvalues n_i^sigma, sorted descending.
    These must equal lambda_i^2 from `route_a_occupied_svd_bath`'s SVD, to
    numerical precision -- see DMET_PHASED_PLAN.md Sec 4-5."""
    c_frag = mo_coeff_occ[frag_indices, :]
    m = c_frag.T @ c_frag
    n_vals = np.linalg.eigvalsh(m)
    return np.sort(n_vals)[::-1]


def classify_environment_orbitals(
    mo_coeff_occ: np.ndarray,
    frag_indices: list[int],
    env_indices: list[int],
    n_tol: float = 1e-10,
) -> dict:
    """Classify the environment orbitals into core (fully occupied,
    unentangled), bath (entangled, 0 < n_i < 1), and virtual (fully
    unoccupied, unentangled) -- the N_core/N_bath/N_virtual decomposition
    needed to compute the embedded electron count correctly, per the
    user's correction (see DMET_PHASED_PLAN.md Sec 11): the embedded
    electron count for fragment x and spin sigma is

        N_emb,x^sigma = N_total^sigma - N_core,x^sigma

    NOT a rounded guess at the fragment's own target population. This is
    the practical molecular DMET prescription (Wouters et al., "the
    N_occ - L_A core orbitals... contribute direct and exchange terms to
    the embedded Hamiltonian" -- i.e. they're accounted for via the core
    DENSITY contribution, and what's left for the active/embedded problem
    is exactly N_total minus however many are core).

    Returns a dict with keys 'n_core', 'n_bath', 'n_virtual' (integer
    counts), 'core_coeffs' (the (n_env, n_core) env-basis coefficients of
    the core orbitals), 'core_occupations', and 'core_coeffs_full_basis'
    (ADDITIVE field, added when the core-potential correction to
    embedded_hamiltonian was implemented: the (norb, n_core) orthonormal
    core-orbital coefficients in the SAME full-norb basis mo_coeff_occ
    itself is expressed in -- i.e. physically usable to build the core
    density D_core = C_core @ C_core.T directly in that basis, unlike
    'core_coeffs' which lives in the env-restricted index space only).
    Existing callers that only read n_core/n_bath/n_virtual/core_coeffs
    are unaffected by this new key.

    Construction (verified empirically: orthonormal, and has ~0 overlap
    on frag_indices as expected for a genuinely environment-only,
    unentangled-with-fragment orbital): the env-restricted eigenvectors
    u_vecs[:, is_core] are first re-expressed as linear combinations of
    the ORIGINAL occupied-MO columns (c_env.T @ u_vecs[:, is_core], shape
    (nocc, n_core)), then projected through mo_coeff_occ itself to land
    in the full norb-dimensional basis.
    """
    c_env = mo_coeff_occ[env_indices, :]
    d_bb = c_env @ c_env.T
    n_vals, u_vecs = np.linalg.eigh(d_bb)

    is_core = n_vals > 1.0 - n_tol
    is_virtual = n_vals < n_tol
    is_bath = ~is_core & ~is_virtual

    core_in_occ_space = c_env.T @ u_vecs[:, is_core]
    core_coeffs_full_basis = mo_coeff_occ @ core_in_occ_space

    return {
        "n_core": int(np.sum(is_core)),
        "n_bath": int(np.sum(is_bath)),
        "n_virtual": int(np.sum(is_virtual)),
        "core_coeffs": u_vecs[:, is_core],
        "core_occupations": n_vals[is_core],
        "core_coeffs_full_basis": core_coeffs_full_basis,
    }


def route_b_environment_density_bath(
    mo_coeff_occ: np.ndarray,
    frag_indices: list[int],
    env_indices: list[int],
    n_tol: float = 1e-10,
    n_bath_target: int | None = None,
) -> MeanFieldBath:
    """ROUTE B (environment density block) -- DMET bath orbitals via
    diagonalizing the environment-restricted block of the one-particle
    density matrix, for ONE spin channel, per DMET_PHASED_PLAN.md Sec 4.

    D_BB^sigma = C_env^sigma (C_env^sigma)^dagger   (env-restricted density block)
    D_BB^sigma U^sigma = U^sigma n^sigma             (diagonalize)

    For an idempotent determinant density, eigenvalues strictly between 0
    and 1 identify entangled environment combinations -- these ARE the
    bath orbitals directly (no Eq. 11-style rescaling needed, unlike
    Route A). This is the construction Phase 1 must cross-validate against
    Route A via bath-projector/principal-angle comparison (see
    `compare_bath_subspaces` below), NOT by comparing orbital columns.

    Selection/sort logic adapted from the reference implementation
    qc-dmet (S. Wouters, https://github.com/sebwouters/qc-dmet,
    `qcdmet_helper.py`'s `constructbath`, confirmed by direct source
    inspection to implement exactly this environment-density-block
    construction): rather than a plain boolean "is n_i within (tol,
    1-tol)" mask, sort ALL environment eigenvalues by their distance from
    the nearest occupation boundary (0 or 1), occupations closest to a
    boundary (least entangled) first -- then take up to `n_bath_target`
    (default: all orbitals that clear `n_tol` of BOTH boundaries) from
    the "most entangled" end. This is more robust than a plain mask when
    deciding exactly how many bath orbitals to keep for a FIXED target
    count (relevant for Phase 3's compressed-bath extension), since it
    ranks every orbital by entanglement strength rather than just
    thresholding. qc-dmet itself is restricted/RHF-only (confirmed: no
    uhf.py or UHF/broken-symmetry code anywhere in that repo) and uses a
    spin-SUMMED [0,2] occupation convention; this function adapts the
    same sort-and-select logic to our spin-RESOLVED [0,1] convention
    (DMET_PHASED_PLAN.md Sec 2).

    CROSS-VALIDATED against a second, actively-maintained, UHF-capable
    reference library: gkclab/libdmet_preview (confirmed by source
    inspection of libdmet/routine/slater.py's `_get_emb_basis_eig`, used
    in production for the broken-symmetry AFM/FM DMET calculations in
    Cui, Yang, et al., "Ab initio quantum many-body description of
    superconducting trends in the cuprates," arXiv:2306.16561 / Nat.
    Commun. 16, 1845 (2025)). That function does EXACTLY this
    construction with NO target-count ranking at all -- a plain
    `abs(e) > tol_bath and abs(1-e) > tol_bath` mask, looped `for s in
    range(spin)` over spin channels explicitly (confirming the
    spin-resolved, never spin-summed, construction is the real library's
    own convention too, not just our choice). With `n_bath_target=None`,
    this function's selection reduces to exactly that same two-sided
    mask; `n_bath_target` is an addition beyond what that reference
    function supports, needed for Phase 3 here.

    libdmet_preview's companion `_get_emb_basis_svd` (their Route A) also
    cross-checked numerically against our Route A: it SVDs the
    environment-fragment 1-RDM cross-block C_env @ C_frag^T directly
    (rather than C_frag alone), whose singular values equal
    lambda_i * sqrt(1 - lambda_i^2) for our Route A's lambda_i -- a
    different parameterization of the identical entanglement structure,
    not a different construction (verified by direct numerical
    comparison on a random test case).

    Args:
        mo_coeff_occ: (norb, nocc) occupied-MO coefficients, one spin
            channel (same convention as Route A).
        frag_indices: fragment A's orbital indices.
        env_indices: environment orbital indices.
        n_tol: eigenvalues within n_tol of 0 or 1 are treated as
            unentangled (core/virtual), not bath -- same numerical-noise
            role as Route A's n_tol (Phase 1: keep tight, 1e-12 to
            1e-10).
        n_bath_target: if given, cap the bath count at this many orbitals
            (taking the most-entangled ones first), even if more clear
            the n_tol threshold -- this is the Phase 3 compressed-bath
            knob; leave as None for Phase 1 (uncompressed).

    Returns:
        A MeanFieldBath (same return type as Route A, for direct
        comparison) with `lambdas = sqrt(n_i^sigma)` for the kept
        entangled environment combinations, so that `lambdas**2` means the
        same physical quantity (occupation/entanglement strength) in both
        routes' return values.
    """
    c_env = mo_coeff_occ[env_indices, :]  # (n_env, nocc)
    d_bb = c_env @ c_env.T  # (n_env, n_env), environment-restricted density block

    n_vals, u_vecs = np.linalg.eigh(d_bb)
    # distance from the nearest boundary (0 or 1): small distance = clearly
    # unentangled (core/virtual, n_i near 0 or 1); large distance = clearly
    # entangled (bath, n_i near 0.5). min(n_i, 1-n_i) is 0 at both
    # boundaries and maximal (0.5) at n_i=0.5 -- the correct shape.
    # (BUG FIX: an earlier version used max(-n_i, n_i-1), which has the
    # OPPOSITE polarity -- it is near-zero for mid-range n_i and largest
    # exactly AT the boundaries, which inverted the sort and caused Route
    # B to select the wrong orbitals entirely on real test data. qc-dmet's
    # own analogous expression, max(-eigenvals, eigenvals-2.0) in their
    # [0,2] spin-summed convention, is used there only to sort occupations
    # closest to a boundary to the FRONT for a `tokeep` count-based cutoff
    # applied via slicing from the END of that order -- a different
    # selection scheme than attempted here; adapting it naively to a
    # "take the most-entangled first" sort for a [0,1] convention
    # introduced this sign error. Verified by direct numerical check
    # against known-good test data, not just re-derivation.)
    entanglement_strength = np.minimum(n_vals, 1.0 - n_vals)
    order = np.argsort(entanglement_strength)[::-1]  # most entangled first
    n_sorted = n_vals[order]
    u_sorted = u_vecs[:, order]

    # `entanglement_strength` is used only to SORT (most-entangled first);
    # the keep/drop decision uses the direct two-sided check, matching
    # Route A's filter exactly (n_i strictly between n_tol and 1-n_tol).
    clears_tol = (n_sorted > n_tol) & (n_sorted < 1.0 - n_tol)
    n_candidates = int(np.sum(clears_tol))

    n_keep = n_candidates if n_bath_target is None else min(n_candidates, n_bath_target)
    n_kept = n_sorted[:n_keep]
    bath_coeffs = u_sorted[:, :n_keep]

    # re-sort the kept set descending by occupation for a conventional,
    # comparable ordering (the entanglement-strength sort above is only
    # for SELECTION, not the final reported order).
    final_order = np.argsort(n_kept)[::-1]
    n_kept = n_kept[final_order]
    bath_coeffs = bath_coeffs[:, final_order]

    return MeanFieldBath(
        frag_indices=tuple(frag_indices),
        env_indices=tuple(env_indices),
        bath_coeffs=bath_coeffs,
        lambdas=np.sqrt(np.clip(n_kept, 0.0, 1.0)),
    )


def compare_bath_subspaces(bath_a: MeanFieldBath, bath_b: MeanFieldBath, norb: int) -> dict:
    """Compare two MeanFieldBath results (e.g. Route A vs Route B) by
    SUBSPACE, not by orbital column, per DMET_PHASED_PLAN.md Sec 5: SVD
    results are not unique under (near-)degenerate singular values, so two
    correct implementations can produce visibly different individual
    orbitals spanning the identical subspace.

    Returns a dict with:
        - 'projector_frobenius_diff': ||P_bath_a - P_bath_b||_F, should be
          approx 0 within numerical tolerance (e.g. < 1e-8) if the two
          routes agree.
        - 'principal_angles': the principal angles (radians) between the
          two bath subspaces (via scipy.linalg.subspace_angles on their
          FULL (norb-dimensional) coefficient embeddings, not just the
          env-restricted bath_coeffs, so the comparison is in a common
          ambient space). All angles should be approx 0 if the subspaces
          coincide.
        - 'n_bath_a', 'n_bath_b': bath orbital counts (should match if the
          subspaces truly coincide, though this alone is not sufficient
          evidence -- the projector/angle checks are the real tests).
    """
    from scipy.linalg import subspace_angles

    full_a = bath_a.full_coeffs(norb)[:, bath_a.n_frag :]  # just the bath columns, full-norb basis
    full_b = bath_b.full_coeffs(norb)[:, bath_b.n_frag :]

    p_a = full_a @ full_a.T
    p_b = full_b @ full_b.T
    proj_diff = float(np.linalg.norm(p_a - p_b))

    angles = (
        subspace_angles(full_a, full_b) if full_a.shape[1] and full_b.shape[1] else np.array([])
    )

    return {
        "projector_frobenius_diff": proj_diff,
        "principal_angles": angles,
        "max_principal_angle": float(np.max(angles)) if angles.size else None,
        "n_bath_a": bath_a.n_bath,
        "n_bath_b": bath_b.n_bath,
    }


def embedded_hamiltonian_with_mu(
    h1e: np.ndarray,
    eri: np.ndarray,
    coeffs: np.ndarray,
    n_frag: int,
    mu: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project h1e/eri into the embedded (fragment+bath) basis defined by
    `coeffs` (norb x n_embed, orthonormal columns, fragment columns first),
    then apply the global chemical potential -mu to the fragment's own
    orbitals ONLY (never the bath), per Wouters et al. Eq. 18.
    """
    h1e_embed = coeffs.T @ h1e @ coeffs
    eri_embed = np.einsum(
        "pqrs,pi,qj,rk,sl->ijkl", eri, coeffs, coeffs, coeffs, coeffs, optimize=True
    )
    h1e_embed = h1e_embed.copy()
    h1e_embed[:n_frag, :n_frag] -= mu * np.eye(n_frag)
    return h1e_embed, eri_embed


def fit_global_mu(
    embedded_problems: list[dict],
    n_occ_total: int,
    mu_bracket: tuple[float, float] = (-3.0, 3.0),
    xtol: float = 1e-6,
) -> float:
    """Secant-style root-finding (via Brent's method, more robust than a
    plain secant iteration while solving the same scalar equation) for the
    GLOBAL chemical potential mu, per Wouters et al. Eq. 36:
    N_fragments(mu) - N_occ = 0, i.e. one mu shared by every fragment, each
    fragment solved independently at that mu, summing their own-orbital
    electron counts to match the TRUE total N_occ.

    Args:
        embedded_problems: a list of dicts, one per fragment, each with
            keys: 'h1e' (full-space one-body ints, UNSHIFTED), 'eri'
            (full-space two-body ints), 'coeffs' (embedding coeffs for this
            fragment), 'n_frag', 'n_elec_embed_fn' -- a callable taking mu
            and returning (nelec_on_fragment_orbitals_only, mf_object) by
            solving THAT fragment's embedded RHF with chemical potential mu
            applied. This indirection lets each spin channel/fragment
            define its own embedded-RHF solve while sharing one mu.
        n_occ_total: the TRUE total electron count the sum of all
            fragments' own-orbital electron counts must match.

    Returns:
        the fitted mu.
    """

    def residual(mu: float) -> float:
        total = 0.0
        for prob in embedded_problems:
            nelec_frag, _ = prob["n_elec_embed_fn"](mu)
            total += nelec_frag
        return total - n_occ_total

    lo, hi = mu_bracket
    r_lo, r_hi = residual(lo), residual(hi)
    if r_lo * r_hi > 0:
        raise RuntimeError(
            f"global mu root not bracketed in {mu_bracket}: "
            f"residual(lo)={r_lo:.4f}, residual(hi)={r_hi:.4f}. Widen mu_bracket."
        )
    return brentq(residual, lo, hi, xtol=xtol)
