"""Classical stand-in for the quantum sampler: sample determinants from a low-bond-dimension DMRG wavefunction of the embedded fragment
(block2 sample_csf_coefficients), then apply the same hardware-like post-processing as the LUCJ route: independent readout bit flips and
qiskit-addon-sqd configuration recovery. Output: per-shot alpha/beta integers (bit p = orbital p) after noise+recovery, ranked unique strings.
NOT a quantum sample: it measures how the SQD subspace construction, saturation in sqd_dim and extrapolation behave, not the circuit.
usage (library): sample_strings(h1, eri, n, nelec, bond_dim=100, shots=1_000_000, p_flip=0.0, seed=0) -> dict"""

import os
import tempfile

import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes


def dmrg_samples(h1, eri, n, nelec, bond_dim=100, shots=1_000_000, seed=0, n_threads=None):
    nth = n_threads or int(
        os.environ.get("LSB_DJOB_NUMPROC", os.environ.get("OMP_NUM_THREADS", "4"))
    )
    driver = DMRGDriver(
        scratch=tempfile.mkdtemp(prefix="b2s_"),
        symm_type=SymmetryTypes.SZ,
        n_threads=nth,
        stack_mem=int(float(os.environ.get("B2_STACK_BYTES", "6e9"))),
    )
    h1 = tuple(np.asarray(x) for x in h1)
    eri = tuple(np.asarray(x) for x in eri)
    g_avg = 0.25 * (eri[0] + eri[2] + eri[1] + eri[1].transpose(2, 3, 0, 1))
    idx = np.asarray(
        driver.orbital_reordering(0.5 * (h1[0] + h1[1]), g_avg)
    )  # Fiedler order; sites are mapped back to orbitals below
    p4 = np.ix_(idx, idx, idx, idx)
    h1 = tuple(x[np.ix_(idx, idx)] for x in h1)
    eri = (eri[0][p4], eri[1][p4], eri[2][p4])
    driver.initialize_system(n_sites=n, n_elec=nelec[0] + nelec[1], spin=nelec[0] - nelec[1])
    mpo = driver.get_qc_mpo(h1e=h1, g2e=eri, ecore=0.0, iprint=0)
    ket = driver.get_random_mps(tag="S", bond_dim=bond_dim, nroots=1)
    sched = [max(bond_dim // 4, 20)] * 4 + [max(bond_dim // 2, 20)] * 4 + [bond_dim] * 8
    e = driver.dmrg(
        mpo,
        ket,
        n_sweeps=24,
        bond_dims=sched,
        noises=[1e-4] * 4 + [1e-5] * 4 + [1e-6] * 4 + [0] * 4,
        thrds=[1e-9] * len(sched),
        iprint=0,
    )
    dets, vals = driver.sample_csf_coefficients(
        ket, shots, rand_seed=seed, iprint=0
    )  # (n_dets, n_sites) uint8: 0 empty, 1 alpha, 2 beta, 3 double
    dets = np.asarray(dets)
    a_site, b_site = (dets & 1), ((dets >> 1) & 1)  # check coding below: 1=a, 2=b, 3=2
    a_bits = np.zeros((len(dets), n), dtype=np.int64)
    b_bits = np.zeros_like(a_bits)
    a_bits[:, idx] = a_site
    b_bits[:, idx] = b_site  # site s holds orbital idx[s]
    w = 1 << np.arange(n, dtype=np.int64)
    return float(e), a_bits @ w, b_bits @ w


def _popcnt(x):
    x = np.asarray(x, dtype=np.int64)
    c = np.zeros(x.shape, dtype=np.int64)
    while np.any(x):
        c += x & 1
        x = x >> 1
    return c


def apply_readout_noise(a_int, b_int, norb, p_flip, seed=0):
    """independent bit-flip readout error on every qubit of every shot (bit p of the integer = orbital p)"""
    rng = np.random.default_rng(seed)
    w = (1 << np.arange(norb)).astype(np.int64)
    flips = rng.random((len(a_int), 2 * norb)) < p_flip
    return a_int ^ (flips[:, :norb] * w).sum(axis=1), b_int ^ (flips[:, norb:] * w).sum(axis=1)


def recover_shots(a_n, b_n, norb, nelec, seed=0):
    """keep in-sector shots; repair wrong-Hamming-weight shots with the configuration-recovery routine of qiskit-addon-sqd (numpy-only vendored copy
    `sqd_recovery_vendored.py` is used when the package is not installed), using the mean occupancies of the in-sector shots."""
    try:
        from qiskit_addon_sqd.configuration_recovery import recover_configurations
    except ModuleNotFoundError:
        from dmet_sqd.solvers.sqd_recovery import recover_configurations
    ok = (_popcnt(a_n) == nelec[0]) & (_popcnt(b_n) == nelec[1])
    occ_a = ((a_n[ok][:, None] >> np.arange(norb)) & 1).mean(axis=0)
    occ_b = ((b_n[ok][:, None] >> np.arange(norb)) & 1).mean(axis=0)
    pairs, cnt = np.unique(np.stack([a_n[~ok], b_n[~ok]], axis=1), axis=0, return_counts=True)
    keep_a, keep_b = [a_n[ok]], [b_n[ok]]
    if len(pairs):
        shifts = np.arange(norb - 1, -1, -1)
        abits = ((pairs[:, 0][:, None] >> shifts) & 1).astype(bool)
        bbits = ((pairs[:, 1][:, None] >> shifts) & 1).astype(bool)
        rec, _ = recover_configurations(
            np.concatenate([bbits, abits], axis=1),
            cnt / cnt.sum(),
            (occ_a, occ_b),
            nelec[0],
            nelec[1],
            rand_seed=seed,
        )
        pw = (1 << np.arange(norb - 1, -1, -1)).astype(np.int64)
        keep_b.append((rec[:, :norb].astype(np.int64) * pw).sum(axis=1))
        keep_a.append((rec[:, norb:].astype(np.int64) * pw).sum(axis=1))
    return (
        np.concatenate(keep_a),
        np.concatenate(keep_b),
        dict(in_sector=float(ok.mean()), n_bad_unique=int(len(pairs))),
    )


def sample_strings(
    h1, eri, n, nelec, bond_dim=100, shots=1_000_000, p_flip=0.0, seed=0, n_threads=None
):
    e, a, b = dmrg_samples(h1, eri, n, nelec, bond_dim, shots, seed, n_threads)
    if p_flip > 0:
        a_n, b_n = apply_readout_noise(a, b, n, p_flip, seed)
        a_r, b_r, rep = recover_shots(a_n, b_n, n, nelec, seed=seed)
    else:
        a_r, b_r, rep = a, b, {"in_sector": 1.0}
    ua, ca = np.unique(a_r, return_counts=True)
    ub, cb = np.unique(b_r, return_counts=True)
    return dict(
        e_dmrg=e,
        alpha=a_r,
        beta=b_r,
        ranked_alpha=ua[np.argsort(-ca)],
        ranked_beta=ub[np.argsort(-cb)],
        report=rep,
    )
