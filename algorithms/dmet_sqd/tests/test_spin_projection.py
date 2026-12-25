import numpy as np

from dmet_sqd.assembly.spin_projection import (
    _ising_energy,
    bs_to_ground_state,
    fit_heisenberg_from_configs,
    heisenberg_levels,
    noodleman_j,
    yamaguchi_j,
)


def test_dimer_ladder_is_lande_and_yamaguchi_recovers_J():
    s, J = 2.0, -0.0007
    e, S = heisenberg_levels({(0, 1): J}, [s, s], 0.0)
    # E(S) = -J [S(S+1) - 2 s(s+1)]  (H = -2J S_A.S_B)
    for en, St in zip(e, S):
        assert abs(en - (-J * (St * (St + 1) - 2 * s * (s + 1)))) < 1e-9
    # Neel (BS) and high-spin energies: Ising energies; <S^2>_BS = 2s for the Neel product state, <S^2>_HS = 2s(2s+1)
    e_bs, e_hs = (
        _ising_energy((1, -1), {(0, 1): J}, [s, s]),
        _ising_energy((1, 1), {(0, 1): J}, [s, s]),
    )
    assert abs(yamaguchi_j(e_bs, e_hs, 2 * s, 2 * s * (2 * s + 1)) - J) < 1e-12
    assert abs(noodleman_j(e_bs, e_hs, s, s) - J) < 1e-12


def test_ground_state_of_antiferromagnetic_dimer_is_singlet_and_below_neel():
    s, J = 2.0, -0.001
    out = bs_to_ground_state(
        [_ising_energy(c, {(0, 1): J}, [s, s]) for c in ((1, -1), (1, 1))],
        [(1, -1), (1, 1)],
        [(0, 1)],
        [s, s],
    )
    assert abs(out["J"][(0, 1)] - J) < 1e-12 and out["S_ground"] < 1e-6
    assert (
        out["e_ground"] < _ising_energy((1, -1), {(0, 1): J}, [s, s]) - 1e-12
    )  # the spin eigenstate is below the BS (Neel) energy


def test_tetramer_fit_round_trip_two_couplings():
    spins = [2.0] * 4
    pairs = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]
    Jt = {
        (0, 1): -0.002,
        (2, 3): -0.002,
        (0, 2): -0.0005,
        (1, 3): -0.0005,
        (0, 3): -0.0005,
        (1, 2): -0.0005,
    }
    cfgs = [c for c in itertools.product((1, -1), repeat=4) if c[0] == 1]
    en = [0.37 + _ising_energy(c, Jt, spins) for c in cfgs]
    fit = fit_heisenberg_from_configs(en, cfgs, pairs, spins)
    # the 8 configurations determine E0 and the 6 couplings up to the gauge fixed by lstsq (rank 7 of 7 is expected for 6 pairs)
    assert fit["rms"] < 1e-12 and abs(fit["E0"] - 0.37) < 1e-9
    for p in pairs:
        assert abs(fit["J"][p] - Jt[p]) < 1e-9
    out = bs_to_ground_state(en, cfgs, pairs, spins)
    e, S = heisenberg_levels(Jt, spins, 0.0)
    assert abs(out["e_ground"] - (0.37 + e[0])) < 1e-9


import itertools
