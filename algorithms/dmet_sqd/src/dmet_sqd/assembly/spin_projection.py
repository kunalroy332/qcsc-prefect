"""Heisenberg mapping and spin projection of broken-symmetry (BS) energies.   H_Heis = E0 - 2 sum_{i<j} J_ij S_i . S_j   (J > 0 ferromagnetic, J < 0 antiferromagnetic).
Why: a BS determinant / BS-type DMET energy is a symmetry-broken state, not an eigenstate of S^2. The exact ground state is a spin eigenstate; when the exchange
splitting is not negligible (the [2Fe-2S] model has a 1.46 mHa singlet-triplet gap, real FeS clusters much more) BS energies must be mapped onto the spin ladder.
Contents
  yamaguchi_j, noodleman_j         two-centre J from E(BS), E(HS)      (Yamaguchi: with <S^2> of both states; Noodleman: ideal Neel / high-spin reference)
  heisenberg_levels                spin-ladder of an arbitrary spin graph: energies, total S (dense diagonalisation in the Sz sector)
  fit_heisenberg_from_configs      least-squares J_ij and E0 from collinear BS/HS energies (Ising energies of spin configurations)
  bs_to_ground_state               fit + diagonalise: predicted spin-ground-state energy and its total S
"""

import itertools

import numpy as np


def yamaguchi_j(e_bs, e_hs, s2_bs, s2_hs):
    """J = (E_BS - E_HS) / (<S^2>_HS - <S^2>_BS)   for H = -2 J S_A.S_B.  Exact for a dimer when BS is the Neel state."""
    return (e_bs - e_hs) / (s2_hs - s2_bs)


def noodleman_j(e_bs, e_hs, s_a, s_b):
    """J = (E_BS - E_HS) / (4 s_A s_B)   (weak-overlap limit of the Neel/high-spin pair)."""
    return (e_bs - e_hs) / (4.0 * s_a * s_b)


def _spin_ops(s):
    d = int(round(2 * s + 1))
    m = s - np.arange(d)  # m = s, s-1, ..., -s
    sz = np.diag(m)
    sp = np.zeros((d, d))
    for i in range(1, d):
        sp[i - 1, i] = np.sqrt(s * (s + 1) - m[i] * (m[i] + 1))
    return sz, sp, sp.T


def _build(J, spins):
    """dense H (without E0) and S^2 in the full product space; sites 0..n-1, J: {(i,j): J_ij}"""
    n = len(spins)
    dims = [int(round(2 * s + 1)) for s in spins]
    D = int(np.prod(dims))
    ops = [_spin_ops(s) for s in spins]

    def site(k, op):
        mats = [np.eye(d) for d in dims]
        mats[k] = op
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    Sz = [site(k, ops[k][0]) for k in range(n)]
    Sp = [site(k, ops[k][1]) for k in range(n)]
    Sm = [site(k, ops[k][2]) for k in range(n)]
    dot = lambda i, j: Sz[i] @ Sz[j] + 0.5 * (Sp[i] @ Sm[j] + Sm[i] @ Sp[j])
    H = np.zeros((D, D))
    for (i, j), v in J.items():
        H -= 2.0 * v * dot(i, j)
    Stz = sum(Sz)
    Stp = sum(Sp)
    Stm = sum(Sm)
    S2 = Stz @ Stz + 0.5 * (Stp @ Stm + Stm @ Stp)
    return H, S2, np.diag(Stz)


def heisenberg_levels(J, spins, sz_total=0.0, tol=1e-8):
    """All levels in the Sz = sz_total sector: returns (energies, total S) sorted by energy. Exact; use for graphs with prod(2s+1) up to a few thousand."""
    H, S2, szd = _build(J, spins)
    sel = np.nonzero(np.abs(szd - sz_total) < 1e-9)[0]
    Hs, S2s = H[np.ix_(sel, sel)], S2[np.ix_(sel, sel)]
    w, v = np.linalg.eigh(
        Hs + 1e-7 * S2s
    )  # tiny S^2 term lifts accidental degeneracies between multiplets so each eigenvector has definite S
    s2 = np.einsum("ik,ij,jk->k", v, S2s, v)
    e = np.einsum("ik,ij,jk->k", v, Hs, v)
    S = 0.5 * (-1 + np.sqrt(1 + 4 * np.clip(s2, 0, None)))
    order = np.argsort(e)
    return e[order], S[order]


def _ising_energy(config, J, spins):
    """energy of the collinear spin configuration (sigma_i = +/-1, local spins s_i): -2 sum J_ij s_i s_j sigma_i sigma_j. Equals <Neel/HS product state|H|same> exactly."""
    return -2.0 * sum(v * spins[i] * spins[j] * config[i] * config[j] for (i, j), v in J.items())


def fit_heisenberg_from_configs(energies, configs, pairs, spins):
    """Least-squares fit of E0 and J_ij (for pairs) to energies of collinear configurations. configs: list of +/-1 tuples. Needs >= len(pairs)+1 independent configs.
    Returns dict(E0, J {pair: value}, residual (rms), rank)."""
    A = np.zeros((len(configs), 1 + len(pairs)))
    A[:, 0] = 1.0
    for r, c in enumerate(configs):
        for k, (i, j) in enumerate(pairs):
            A[r, 1 + k] = -2.0 * spins[i] * spins[j] * c[i] * c[j]
    sol, res, rank, _ = np.linalg.lstsq(A, np.asarray(energies, float), rcond=None)
    rms = float(np.sqrt(np.mean((A @ sol - energies) ** 2)))
    return dict(
        E0=float(sol[0]),
        J={p: float(sol[1 + k]) for k, p in enumerate(pairs)},
        rms=rms,
        rank=int(rank),
    )


def bs_to_ground_state(energies, configs, pairs, spins, sz_total=0.0):
    """Fit J_ij from collinear BS/HS energies, diagonalise the Heisenberg model, and return the predicted spin-ground-state energy and its total S, plus the whole ladder."""
    fit = fit_heisenberg_from_configs(energies, configs, pairs, spins)
    e, S = heisenberg_levels(fit["J"], spins, sz_total)
    return dict(
        fit,
        e_ground=fit["E0"] + float(e[0]),
        S_ground=float(S[0]),
        ladder=[(fit["E0"] + float(a), float(b)) for a, b in zip(e, S)],
    )
