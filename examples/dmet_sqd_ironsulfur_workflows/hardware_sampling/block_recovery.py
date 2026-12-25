"""Bridge between our embedded FeMoCo blocks / IBM Phoenix counts and the qcsc-prefect iterative recovery (algorithms/sbd/sbd/sqd.py).
Three pieces, each unit-tested in femoco/tests/test_block_recovery.py:

  1. block_to_uhf_fcidump        embedded block (h1a, h1b, eaa, eab, ebb at a given mu) -> interleaved-spin UHF FCIDUMP read by the SBD -D_UHF build
  2. counts_to_pool              reset-filtered IBM counts (kept_counts.npz: alpha, beta, counts) -> the qiskit BitArray layout sqd.py expects
                                 (bit column i < norb is BETA orbital i from the left, columns norb.. are ALPHA; see subsample_open_shell)
  3. IterativeRecovery           the recovery loop of walker_sqd without Prefect: recover_configurations -> postselect -> subsample_open_shell
                                 (optional same-spin recombination booster) -> exact diagonalisation callback -> new occupancies -> next step,
                                 with S/D/T/Q excitation telemetry and an atomic per-step checkpoint (resume after a time limit).
The diagonaliser is a callback so the loop is testable with a pure-numpy exact solver; on Roquo the callback calls the SBD GPU binary.
"""

import json
import os

import numpy as np


# ------------------------------------------------------------------------------------------------ 1. FCIDUMP
def uhf_fcidump_lines(h1_a, h1_b, h2_aa, h2_ab, h2_bb, norb, nelec, ecore=0.0, thresh=1e-12):
    """interleaved-spin UHF FCIDUMP (alpha = spin-orbital 2p+1, beta = 2p+2, 1-based); tensors in chemist notation (ij|kl), h2_ab[(ij)alpha|(kl)beta].
    Same convention as solver_job_helpers._write_uhf_fcidump (the format read by the SBD -D_UHF build)."""
    na, nb = nelec
    out = [
        " &FCI NORB=%d,NELEC=%d,MS2=%d," % (norb, na + nb, na - nb),
        "  ORBSYM=" + ",".join(["1"] * norb) + ",",
        "  ISYM=1,",
        " &END",
    ]
    so = lambda p, beta: 2 * p + (2 if beta else 1)
    for i in range(norb):
        for j in range(i + 1):
            for beta, h in ((False, h1_a), (True, h1_b)):
                if abs(h[i, j]) > thresh:
                    out.append(
                        "%23.16e %4d %4d %4d %4d" % (h[i, j], so(i, beta), so(j, beta), 0, 0)
                    )
    pairs = [(i, j) for i in range(norb) for j in range(i + 1)]
    for a, (i, j) in enumerate(pairs):
        for b, (k, l) in enumerate(pairs):
            for s1, s2, g in ((False, False, h2_aa), (False, True, h2_ab), (True, True, h2_bb)):
                if (
                    s1 == s2 and b > a
                ):  # same-spin blocks have full 8-fold symmetry -> keep ij >= kl; the mixed aa|bb block has only the
                    continue  # i<->j, k<->l symmetry (bra<->ket maps it to the distinct bb|aa block), so no ij >= kl cut there
                v = g[i, j, k, l]
                if abs(v) > thresh:
                    out.append(
                        "%23.16e %4d %4d %4d %4d" % (v, so(i, s1), so(j, s1), so(k, s2), so(l, s2))
                    )
    out.append("%23.16e %4d %4d %4d %4d" % (ecore, 0, 0, 0, 0))
    return out


def block_to_uhf_fcidump(path, E, mu):
    """write the embedded block `E` (dict from dmet.embed) at chemical potential mu as a UHF FCIDUMP; mu enters as -mu on the fragment diagonal exactly as dmet.with_mu"""
    nf = E["n_frag"]
    h1a, h1b = E["h1_a"].copy(), E["h1_b"].copy()
    h1a[:nf, :nf] -= mu * np.eye(nf)
    h1b[:nf, :nf] -= mu * np.eye(nf)
    lines = uhf_fcidump_lines(
        h1a, h1b, E["eaa"], E["eab"], E["ebb"], E["n"], (E["ne_a"], E["ne_b"])
    )
    open(path, "w").write("\n".join(lines) + "\n")
    return len(lines)


# ------------------------------------------------------------------------------------------------ 2. counts -> pool
def counts_to_bitmatrix(alpha, beta, counts, norb):
    """(alpha ints, beta ints, counts) -> (bitstring_matrix [n_unique, 2*norb] bool, probabilities).  Column layout of sqd.py: columns [:norb] = beta, [norb:] = alpha,
    each stored most-significant orbital first (column i of a half <-> orbital norb-1-i), so that subsample_open_shell's  sum(col_i * 2**(norb-1-i))  returns the integer back."""
    alpha, beta, counts = (
        np.asarray(alpha, dtype=np.int64),
        np.asarray(beta, dtype=np.int64),
        np.asarray(counts, dtype=np.float64),
    )
    shifts = np.arange(norb - 1, -1, -1)
    bits_a = ((alpha[:, None] >> shifts[None, :]) & 1).astype(bool)
    bits_b = ((beta[:, None] >> shifts[None, :]) & 1).astype(bool)
    return np.concatenate([bits_b, bits_a], axis=1), counts / counts.sum()


def strings_from_bitmatrix(bm, norb):
    """the integer strings subsample_open_shell builds from the matrix (used by tests as the inverse of counts_to_bitmatrix)"""
    a = np.zeros(bm.shape[0], dtype=np.int64)
    b = np.zeros(bm.shape[0], dtype=np.int64)
    for i in range(norb):
        b += bm[:, i].astype(np.int64) * 2 ** (norb - 1 - i)
        a += bm[:, norb + i].astype(np.int64) * 2 ** (norb - 1 - i)
    return a, b


# ------------------------------------------------------------------------------------------------ 3. iterative recovery
def excitation_counts(strings, hf, nelec):
    """S/D/T/Q (and higher) excitation-level histogram of a set of determinant strings relative to the Hartree-Fock string `hf`"""
    lev = np.array([bin(int(s) ^ int(hf)).count("1") // 2 for s in strings], dtype=int)
    names = {1: "S", 2: "D", 3: "T", 4: "Q"}
    out = {"HF": int((lev == 0).sum())}
    for k, nm in names.items():
        out[nm] = int((lev == k).sum())
    out["5+"] = int((lev >= 5).sum())
    return out


def converged(energies, tol_mha=0.01, n=2, min_steps=6):
    """Stopping rule of the recovery loop: True when at least `min_steps` steps are done and the last `n` successive energy changes are all below `tol_mha` (mHa)."""
    e = [float(x) for x in energies]
    if len(e) < max(min_steps, n + 1):
        return False
    return all(abs(e[i] - e[i - 1]) * 1e3 < tol_mha for i in range(len(e) - n, len(e)))


class IterativeRecovery:
    """Self-consistent configuration recovery on a saved pool.  diag(ci_a, ci_b) must return (energy, occ_a, occ_b) for the product space ci_a x ci_b (arrays of ints)."""

    def __init__(
        self,
        bitmatrix,
        probs,
        norb,
        nelec,
        diag,
        subspace_k,
        ckpt_path=None,
        recomb_boost=False,
        recomb_max_parents=250,
        seed=0,
        impl=None,
        seed_cisd=0,
        seed_budget_frac=1.0,
        selection="draw",
    ):
        self.bm, self.p, self.norb, self.nelec, self.diag, self.k = (
            bitmatrix,
            probs,
            norb,
            nelec,
            diag,
            subspace_k,
        )
        self.ckpt, self.recomb, self.max_parents, self.rng = (
            ckpt_path,
            recomb_boost,
            recomb_max_parents,
            np.random.default_rng(seed),
        )
        self.impl = impl or _load_impl(seed_cisd, seed_budget_frac, selection)
        self.history = []

    def _initial_occ(self):
        ok = (self.bm[:, self.norb :].sum(1) == self.nelec[0]) & (
            self.bm[:, : self.norb].sum(1) == self.nelec[1]
        )
        w = self.p[ok]
        if w.sum() <= 0:
            raise ValueError("no in-sector shots to start the recovery from")
        occ_a = (self.bm[ok][:, self.norb :] * w[:, None]).sum(0) / w.sum()
        occ_b = (self.bm[ok][:, : self.norb] * w[:, None]).sum(0) / w.sum()
        return occ_a[::-1].copy(), occ_b[
            ::-1
        ].copy()  # columns are MSB-first -> ORBITAL order (orbital 0 first)

    def _save(self, step, occ, best, co_a=None, co_b=None):
        if not self.ckpt:
            return
        tmp = self.ckpt + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(
                f,
                occ_a=occ[0],
                occ_b=occ[1],
                next_step=np.int64(step + 1),
                best_energy=np.float64(best),
                co_a=np.zeros(0, dtype=np.int64) if co_a is None else co_a,
                co_b=np.zeros(0, dtype=np.int64) if co_b is None else co_b,
            )
        os.replace(tmp, self.ckpt)

    def _co_matrix(self, strings):
        """strings (ints) -> boolean matrix (n, norb), most-significant orbital first, the layout sqd.py expects for carryover rows"""
        strings = np.asarray(strings, dtype=np.int64)
        shifts = np.arange(self.norb - 1, -1, -1)
        return ((strings[:, None] >> shifts[None, :]) & 1).astype(bool)

    def run(self, n_steps):
        """diag may return (energy, occ_a, occ_b) or (energy, occ_a, occ_b, carry_a, carry_b); the latter are the high-weight strings per spin of the solved wavefunction, which the repo's subsample forces into the next step (carryover)."""
        occ, start, best = self._initial_occ(), 0, None
        co_a = co_b = np.zeros(0, dtype=np.int64)
        if self.ckpt and os.path.exists(self.ckpt):
            z = np.load(self.ckpt)
            occ, start, best = (
                (z["occ_a"], z["occ_b"]),
                int(z["next_step"]),
                float(z["best_energy"]),
            )
            if "co_a" in z.files:
                co_a, co_b = z["co_a"], z["co_b"]
        for step in range(start, n_steps):
            avg = (
                np.asarray(occ[0], dtype=float).copy(),
                np.asarray(occ[1], dtype=float).copy(),
            )  # qiskit_addon_sqd takes occupations in ORBITAL order (verified on the real routine)
            bm, pr = self.impl.recover(self.bm, self.p, avg, self.nelec, self.rng)
            ci_a, ci_b = self.impl.subsample(
                bm,
                pr,
                self.norb,
                self.nelec,
                self.k,
                self.recomb,
                self.max_parents,
                self.rng,
                self._co_matrix(co_a),
                self._co_matrix(co_b),
            )
            out = self.diag(ci_a, ci_b)
            e, oa, ob = out[:3]
            if len(out) == 5:
                co_a, co_b = np.asarray(out[3], dtype=np.int64), np.asarray(out[4], dtype=np.int64)
            hf_a, hf_b = (1 << self.nelec[0]) - 1, (1 << self.nelec[1]) - 1
            rec = dict(
                step=step,
                energy=float(e),
                dim=int(len(ci_a) * len(ci_b)),
                carry=[int(len(co_a)), int(len(co_b))],
                exc_a=excitation_counts(ci_a, hf_a, self.nelec[0]),
                exc_b=excitation_counts(ci_b, hf_b, self.nelec[1]),
            )
            self.history.append(rec)
            best = e if best is None else min(best, e)
            occ = (np.asarray(oa, dtype=float), np.asarray(ob, dtype=float))
            self._save(step, occ, best, co_a, co_b)
        return best, self.history


def _load_impl(seed_cisd=0, seed_budget_frac=1.0, selection="draw"):
    """binds the repo's functions (qcsc-prefect algorithms/sbd/sbd/sqd.py) when importable, else the vendored recovery + a numpy re-implementation of the subsample"""
    try:
        import sbd.sqd as S
        from qiskit_addon_sqd.configuration_recovery import (
            post_select_by_hamming_weight as _ps,  # noqa: F401
        )
        from qiskit_addon_sqd.configuration_recovery import recover_configurations as rc

        class Impl:
            @staticmethod
            def recover(bm, p, avg, nelec, rng):
                b2, p2 = rc(bm, p, avg, nelec[0], nelec[1], rand_seed=rng)
                return S.postselect_bitstrings(
                    b2, p2, hamming_right=nelec[0], hamming_left=nelec[1]
                )

            @staticmethod
            def subsample(bm, p, norb, nelec, k, recomb, max_parents, rng, co_a=None, co_b=None):
                z = np.zeros((0, norb), dtype=bool)
                co_a = z if co_a is None else co_a
                co_b = z if co_b is None else co_b
                # sqd.py takes the subspace DIMENSION and uses int(sqrt(dim)) strings per spin (minus HF/carryover), so a per-spin count k is passed as k*k + 1 -> k strings per spin
                return S.subsample_open_shell(
                    bm,
                    p,
                    co_a,
                    co_b,
                    k * k + 1,
                    norb,
                    nelec[0],
                    nelec[1],
                    rng=rng,
                    seed_cisd=seed_cisd,
                    seed_budget_frac=seed_budget_frac,
                    recomb_boost=recomb,
                    recomb_max_parents=max_parents,
                    **({} if selection == "draw" else {"selection": selection}),
                )

        return Impl
    except ModuleNotFoundError:
        raise RuntimeError(
            "qcsc-prefect sbd.sqd is not importable here; run in the venv_wf environment"
        )
