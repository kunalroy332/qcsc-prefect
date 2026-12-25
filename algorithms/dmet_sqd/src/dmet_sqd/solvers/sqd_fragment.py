"""
SQD fragment solver for the one-shot DMET loop: quantum sampling is the core of the fragment solve.

Per embedded fragment problem E (from dmet_pipeline.embed), at chemical potential mu:
  1. reference    projected global-UHF determinant (dmet_pipeline.solve_hf) + embedded UCCSD amplitudes
  2. circuit      LUCJ (ffsim UCJOpSpinUnbalanced, n_reps) built from the UCCSD amplitudes, rotated to the embedding basis
  3. sampling     a Sampler returns (alpha_int, beta_int) bitstring arrays:
                    StatevectorSampler  classical noiseless emulation (exact circuit probabilities, multinomial shots)
                    PoolSampler         bitstrings from a saved hardware/simulator pool (packed_bits npz)
                  optional readout noise + qiskit-addon-sqd configuration recovery (NoisyReadout)
  4. subspace     "product": unique alpha strings x unique beta strings
                  "closure": product + one-hop H-connected closure of the sampled determinants, then ranked refinement
  5. diagonalise  H restricted to the subspace (masked direct_uhf contraction, Davidson via eigsh)
  6. RDMs         spin-resolved 1/2-RDMs from the SQD vector -> dmet_pipeline.fragment_terms -> DMET assembly

Dimension limit: the masked backend stores the full (n_alpha_strings x n_beta_strings) CI array, so it is meant for
embeddings up to ~14 orbitals (<= MAX_DIM determinants). Larger fragments need a compact Slater-Condon backend
(only the selected determinants are stored); the interface (solve_sqd) does not change.
"""

import os
import sys
import time

import numpy as np
from pyscf import cc, fci
from pyscf.cc.uccsd import _make_eris_incore
from pyscf.fci import cistring
from scipy.sparse.linalg import LinearOperator, eigsh

from dmet_sqd.embedding import pipeline as D

MAX_DIM = 3.0e7


# --------------------------------------------------------------------------- reference + circuit
def uccsd_amplitudes(E, mu):
    """Embedded projected UHF reference and UCCSD amplitudes (no (T), no lambda)."""
    mf, h1a, h1b = D.solve_hf(E, mu)
    n = E["n"]
    mo_a, mo_b = mf.mo_coeff
    t = lambda C1, C2, C3, C4, g: np.einsum(
        "pqrs,pi,qj,rk,sl->ijkl", g, C1, C2, C3, C4, optimize=True
    )
    gaa, gbb, gab = (
        t(mo_a, mo_a, mo_a, mo_a, E["eaa"]),
        t(mo_b, mo_b, mo_b, mo_b, E["ebb"]),
        t(mo_a, mo_a, mo_b, mo_b, E["eab"]),
    )
    mycc = cc.UCCSD(mf)
    mycc.conv_tol, mycc.conv_tol_normt, mycc.max_cycle, mycc.diis_space = 1e-9, 1e-7, 300, 14

    def ao2mofn(m):
        if isinstance(m, (tuple, list)):
            return gab.reshape(n * n, n * n)
        return (gaa if np.allclose(m, mo_a) else gbb).reshape(n * n, n * n)

    mycc.ao2mo = lambda mo_coeff=None: _make_eris_incore(mycc, mo_coeff, ao2mofn=ao2mofn)
    mycc.kernel()
    if not mycc.converged:
        mycc.level_shift, mycc.max_cycle, mycc.diis_space = 0.2, 1000, 20
        mycc.kernel(mycc.t1, mycc.t2)
    return mf, mycc, (h1a, h1b)


def lucj_probabilities(E, mf, mycc, n_reps=2, frame="embedding"):
    """Exact LUCJ determinant probabilities, shape (n_alpha_strings, n_beta_strings).
    frame="embedding": measured in the localised embedding basis (state rotated by M^sigma);
    frame="mo": measured in the embedded semicanonical MO basis (the frame the LUCJ circuit is built in)."""
    import ffsim

    n, nelec = E["n"], (E["ne_a"], E["ne_b"])
    ucj = ffsim.UCJOpSpinUnbalanced.from_t_amplitudes(mycc.t2, t1=mycc.t1, n_reps=n_reps)
    hf = ffsim.hartree_fock_state(n, nelec)
    st = ffsim.apply_unitary(hf, ucj, norb=n, nelec=nelec)
    if frame == "embedding":
        st = ffsim.apply_orbital_rotation(st, mat=tuple(mf.mo_coeff), norb=n, nelec=nelec)
    p = np.abs(st) ** 2
    return p / p.sum()


# --------------------------------------------------------------------------- samplers (the quantum part)
class StatevectorSampler:
    """Classical emulation of the LUCJ circuit: exact probabilities, finite shots. Replace by a hardware sampler with
    the same return type (alpha_ints, beta_ints) to run the identical pipeline on a device."""

    def __init__(self, n_reps=2, shots=100_000, seed=0, frame="embedding"):
        self.n_reps, self.shots, self.seed, self.frame = n_reps, shots, seed, frame
        self._p = None

    def sample(self, E, mf, mycc, a_strs, b_strs):
        if self._p is None:
            self._p = lucj_probabilities(E, mf, mycc, self.n_reps, self.frame).ravel()
        p = self._p
        rng = np.random.default_rng(self.seed)
        pp = p / p.sum()
        pp[-1] = max(0.0, 1.0 - pp[:-1].sum())
        counts = rng.multinomial(self.shots, pp)
        nz = np.nonzero(counts)[0]
        rep = np.repeat(nz, counts[nz])
        return a_strs[rep // len(b_strs)], b_strs[rep % len(b_strs)]


class PoolSampler:
    """Bitstrings from a saved pool (packed_bits npz, alpha in the low norb bits, beta in the next norb bits)."""

    def __init__(self, path):
        self.path = path

    def sample(self, E, mf, mycc, a_strs, b_strs):
        packed = np.load(self.path)["packed_bits"]
        v = np.zeros(packed.shape[0], dtype=np.int64)
        for j in range(packed.shape[1]):
            v = (v << 8) | packed[:, j].astype(np.int64)
        m = (1 << E["n"]) - 1
        return v & m, (v >> E["n"]) & m


def apply_readout_noise(a_int, b_int, norb, p_flip, seed=0):
    """Independent bit-flip readout error on every qubit of every shot."""
    rng = np.random.default_rng(seed)
    w = (1 << np.arange(norb)).astype(np.int64)
    flips = rng.random((len(a_int), 2 * norb)) < p_flip
    return a_int ^ (flips[:, :norb] * w).sum(axis=1), b_int ^ (flips[:, norb:] * w).sum(axis=1)


def recover_shots(a_n, b_n, norb, nelec, occ_a=None, occ_b=None, seed=0):
    """Keep in-sector shots; repair wrong-Hamming-weight shots with qiskit-addon-sqd configuration recovery using the
    orbital occupancies occ_a/occ_b (default: mean occupancies of the in-sector shots, i.e. the first recovery iteration;
    later iterations pass occupancies from the current SQD wavefunction). Returns (alpha_ints, beta_ints, report)."""
    try:
        from qiskit_addon_sqd.configuration_recovery import recover_configurations
    except ModuleNotFoundError:
        from dmet_sqd.solvers.sqd_recovery import recover_configurations
    ok = (_popcnt(a_n) == nelec[0]) & (_popcnt(b_n) == nelec[1])
    if occ_a is None:
        occ_a = ((a_n[ok][:, None] >> np.arange(norb)) & 1).mean(axis=0)
        occ_b = ((b_n[ok][:, None] >> np.arange(norb)) & 1).mean(axis=0)
    bad = ~ok
    pairs, cnt = np.unique(np.stack([a_n[bad], b_n[bad]], axis=1), axis=0, return_counts=True)
    keep_a, keep_b = [a_n[ok]], [b_n[ok]]
    if len(pairs):
        shifts = np.arange(norb - 1, -1, -1)
        abits = ((pairs[:, 0][:, None] >> shifts) & 1).astype(bool)
        bbits = ((pairs[:, 1][:, None] >> shifts) & 1).astype(bool)
        mat = np.concatenate([bbits, abits], axis=1)  # [beta | alpha], MSB first (addon convention)
        rec, _ = recover_configurations(
            mat, cnt / cnt.sum(), (occ_a, occ_b), nelec[0], nelec[1], rand_seed=seed
        )
        rb, ra = rec[:, :norb], rec[:, norb:]
        pw = (1 << np.arange(norb - 1, -1, -1)).astype(np.int64)
        keep_a.append((ra.astype(np.int64) * pw).sum(axis=1))
        keep_b.append((rb.astype(np.int64) * pw).sum(axis=1))
    return (
        np.concatenate(keep_a),
        np.concatenate(keep_b),
        dict(in_sector=float(ok.mean()), n_bad_unique=int(len(pairs))),
    )


def _popcnt(x):
    x = x.astype(np.uint64)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)


def noisy_readout(a_int, b_int, norb, nelec, p_flip, seed=0):
    """Noise + one recovery pass with sample-derived occupancies (kept for the non-scheduled modes)."""
    a_n, b_n = apply_readout_noise(a_int, b_int, norb, p_flip, seed)
    return recover_shots(a_n, b_n, norb, nelec, seed=seed)


# --------------------------------------------------------------------------- subspace + diagonalisation
class Space:
    def __init__(self, E, mu):
        self.n, self.nelec = E["n"], (E["ne_a"], E["ne_b"])
        h1a, h1b = E["h1_a"].copy(), E["h1_b"].copy()
        nf = E["n_frag"]
        h1a[:nf, :nf] -= mu * np.eye(nf)
        h1b[:nf, :nf] -= mu * np.eye(nf)
        self.h1 = (h1a, h1b)
        self.eri = (E["eaa"], E["eab"], E["ebb"])
        self.a_s = cistring.make_strings(range(self.n), self.nelec[0]).astype(np.int64)
        self.b_s = cistring.make_strings(range(self.n), self.nelec[1]).astype(np.int64)
        self.na, self.nb = len(self.a_s), len(self.b_s)
        if self.na * self.nb > MAX_DIM:
            raise NotImplementedError(
                f"full CI dimension {self.na}x{self.nb} exceeds the masked backend limit; "
                "use a compact Slater-Condon backend for this fragment size"
            )
        self.solver = fci.direct_uhf.FCISolver()
        self.h2e = self.solver.absorb_h1e(self.h1, self.eri, self.n, self.nelec, 0.5)
        self.hdiag = np.asarray(
            self.solver.make_hdiag(self.h1, self.eri, self.n, self.nelec)
        ).reshape(self.na, self.nb)
        self.a_lookup = -np.ones(1 << self.n, dtype=np.int64)
        self.a_lookup[self.a_s] = np.arange(self.na)
        self.b_lookup = -np.ones(1 << self.n, dtype=np.int64)
        self.b_lookup[self.b_s] = np.arange(self.nb)
        self._nbr_a = self._nbr_b = None

    def _neighbours(self, strs, lookup):
        out = []
        for s in strs:
            s = int(s)
            o = [p for p in range(self.n) if (s >> p) & 1]
            v = [p for p in range(self.n) if not (s >> p) & 1]
            idx = [lookup[(s & ~(1 << i)) | (1 << a)] for i in o for a in v]
            out.append(np.array([x for x in idx if x >= 0], dtype=np.int64))
        return out

    def neighbours(self):
        if self._nbr_a is None:
            self._nbr_a = self._neighbours(self.a_s, self.a_lookup)
            self._nbr_b = self._neighbours(self.b_s, self.b_lookup)
        return self._nbr_a, self._nbr_b

    def product_mask(self, a_ints, b_ints):
        ua = np.unique(self.a_lookup[np.unique(a_ints)])
        ub = np.unique(self.b_lookup[np.unique(b_ints)])
        ua, ub = ua[ua >= 0], ub[ub >= 0]
        mask = np.zeros((self.na, self.nb), dtype=bool)
        mask[np.ix_(ua, ub)] = True
        return mask, len(ua), len(ub)

    def sampled_dets(self, a_ints, b_ints):
        ia, ib = self.a_lookup[a_ints], self.b_lookup[b_ints]
        ok = (ia >= 0) & (ib >= 0)
        return np.unique(np.stack([ia[ok], ib[ok]], axis=1), axis=0)

    def closure_mask(self, dets):
        na_, nb_ = self.neighbours()
        mask = np.zeros((self.na, self.nb), dtype=bool)
        for ia, ib in dets:
            sa, sb = na_[ia], nb_[ib]
            mask[ia, ib] = True
            mask[sa, ib] = True
            mask[ia, sb] = True
            if len(sa) and len(sb):
                mask[np.ix_(sa, sb)] = True
        return mask

    def diagonalize(self, mask, c0=None, tol=1e-9):
        ia, ib = np.nonzero(mask)
        n_sel = len(ia)

        def matvec(x):
            f = np.zeros((self.na, self.nb))
            f[ia, ib] = x
            return self.solver.contract_2e(self.h2e, f, self.n, self.nelec)[ia, ib]

        if c0 is None:
            v0 = np.zeros(n_sel)
            v0[np.argmin(self.hdiag[ia, ib])] = 1.0
        else:
            v0 = c0[ia, ib]
            v0 = (
                v0 / np.linalg.norm(v0)
                if np.linalg.norm(v0) > 0
                else np.ones(n_sel) / np.sqrt(n_sel)
            )
        w, vec = eigsh(
            LinearOperator((n_sel, n_sel), matvec=matvec, dtype=np.float64),
            k=1,
            which="SA",
            v0=v0,
            maxiter=800,
            tol=tol,
        )
        c = np.zeros((self.na, self.nb))
        c[ia, ib] = vec[:, 0]
        return float(w[0]), c, n_sel


def to_mo_frame(E, mu, mo):
    """Embedded Hamiltonian H(mu) expressed in the semicanonical MO frame mo=(M^alpha, M^beta). The -mu*N_X term is a projector in the
    embedding basis, so it is added BEFORE the rotation; the returned dict has n_frag = 0 (no further mu shift)."""
    Ma, Mb = (np.asarray(m) for m in mo)
    nf = E["n_frag"]
    ha, hb = E["h1_a"].copy(), E["h1_b"].copy()
    ha[:nf, :nf] -= mu * np.eye(nf)
    hb[:nf, :nf] -= mu * np.eye(nf)
    t = lambda g, A, B: np.einsum("pqrs,pi,qj,rk,sl->ijkl", g, A, A, B, B, optimize=True)
    E2 = dict(E)
    E2.update(
        n_frag=0,
        h1_a=Ma.T @ ha @ Ma,
        h1_b=Mb.T @ hb @ Mb,
        eaa=t(E["eaa"], Ma, Ma),
        ebb=t(E["ebb"], Mb, Mb),
        eab=t(E["eab"], Ma, Mb),
    )
    return E2


def rdms_from_mo_frame(d1, d2, mo):
    """Back-rotate spin-resolved 1-/2-RDMs from the MO frame to the embedding basis."""
    Ma, Mb = (np.asarray(m) for m in mo)
    g = lambda x, A, B: np.einsum("ijkl,pi,qj,rk,sl->pqrs", x, A, A, B, B, optimize=True)
    return (
        (Ma @ d1[0] @ Ma.T, Mb @ d1[1] @ Mb.T),
        (g(d2[0], Ma, Ma), g(d2[1], Ma, Mb), g(d2[2], Mb, Mb)),
    )


def drop_padding_shots(a_int, b_int, E):
    """Shots with an electron on a padding orbital (alpha/beta embedding dimensions differ) are unphysical: drop them."""
    n = E["n"]
    da = sum(1 << p for p in range(E["n_embed_alpha"], n))
    db = sum(1 << p for p in range(E["n_embed_beta"], n))
    ok = ((a_int & da) == 0) & ((b_int & db) == 0)
    return a_int[ok], b_int[ok], float(1.0 - ok.mean())


def solve_sqd(
    E,
    mu,
    sampler,
    mode="closure",
    refine_rounds=4,
    add_per_round=200_000,
    readout_flip=0.0,
    seed=0,
    ref=None,
    backend="compact",
    cfg=None,
    log=print,
):
    """One SQD fragment solve. ref=(mf, mycc) reuses a precomputed reference/UCCSD.
    Returns (e_sqd, (d1a,d1b), (d2aa,d2ab,d2bb), (h1a,h1b), info)."""
    t0 = time.time()
    mf, mycc = ref if ref is not None else uccsd_amplitudes(E, mu)[:2]
    if backend == "compact":
        n = E["n"]
        a_all = cistring.make_strings(range(n), E["ne_a"]).astype(np.int64)
        b_all = cistring.make_strings(range(n), E["ne_b"]).astype(np.int64)
        a_int, b_int = sampler.sample(E, mf, mycc, a_all, b_all)
        a_int, b_int, pad_frac = drop_padding_shots(a_int, b_int, E)
        frame = getattr(sampler, "frame", "embedding")
        E_emb, mu_emb = E, mu
        if frame == "mo":  # strings AND Hamiltonian in the semicanonical MO frame
            E, mu = to_mo_frame(E_emb, mu_emb, mf.mo_coeff), 0.0

        def _out(e, d1, d2, info):
            if frame == "mo":
                d1, d2 = rdms_from_mo_frame(d1, d2, mf.mo_coeff)
                h1 = (E_emb["h1_a"].copy(), E_emb["h1_b"].copy())
                nf = E_emb["n_frag"]
                h1[0][:nf, :nf] -= mu_emb * np.eye(nf)
                h1[1][:nf, :nf] -= mu_emb * np.eye(nf)
            else:
                h1 = None
            return e, d1, d2, h1, info

        info0 = dict(
            shots=int(len(a_int)),
            padding_shot_fraction=pad_frac,
            uccsd_converged=bool(mycc.converged),
        )
        if cfg is not None and cfg.mode == "scheduled":
            from dmet_sqd.solvers import sqd_schedule as SS

            flip = cfg.readout_flip if cfg.readout_flip else readout_flip
            nel = (E["ne_a"], E["ne_b"])
            if flip > 0:
                a_int, b_int = apply_readout_noise(a_int, b_int, n, flip, cfg.seed)
                rec_fn = lambda a, b, oa, ob, sd: recover_shots(a, b, n, nel, oa, ob, sd)[:2]
            else:
                rec_fn = None
            res = SS.scheduled_sqd(E, mu, a_int, b_int, cfg, recover_fn=rec_fn, log=log)
            d1, d2 = res["space"].rdms(res["C"])
            if cfg.save_rdms and cfg.save_wavefunction:
                np.savez_compressed(
                    os.path.join(cfg.save_wavefunction, f"{cfg.tag}_rdms.npz"),
                    d1a=d1[0],
                    d1b=d1[1],
                    d2aa=d2[0],
                    d2ab=d2[1],
                    d2bb=d2[2],
                )
            info0.update(
                stages=res["stages"],
                space=res["stages"][-1]["dim"],
                full_dim=int(len(a_all) * len(b_all)),
                backend="compact-scheduled",
                seconds=round(time.time() - t0, 1),
            )
            e_, d1_, d2_, h1_, inf_ = _out(res["e"], d1, d2, info0)
            return e_, d1_, d2_, (h1_ if h1_ is not None else res["space"].h1), inf_
        if readout_flip > 0:
            a_int, b_int, rep = noisy_readout(
                a_int, b_int, n, (E["ne_a"], E["ne_b"]), readout_flip, seed
            )
            info0.update(rep)
        from dmet_sqd.solvers import compact_sqd as CS

        e, d1, d2, h1, info = CS.solve_sqd_compact(
            E, mu, a_int, b_int, mode=mode, refine_rounds=refine_rounds, add_per_round=add_per_round
        )
        info.update(info0)
        info["full_dim"] = int(len(a_all) * len(b_all))
        info["backend"] = "compact"
        info["seconds"] = round(time.time() - t0, 1)
        info["frame"] = frame
        e_, d1_, d2_, h1_, inf_ = _out(e, d1, d2, info)
        return e_, d1_, d2_, (h1_ if h1_ is not None else h1), inf_
    sp = Space(E, mu)
    a_int, b_int = sampler.sample(E, mf, mycc, sp.a_s, sp.b_s)
    a_int, b_int, pad_frac = drop_padding_shots(a_int, b_int, E)
    info = dict(
        shots=int(len(a_int)),
        padding_shot_fraction=pad_frac,
        uccsd_converged=bool(mycc.converged),
        n_reps=getattr(sampler, "n_reps", None),
    )
    if readout_flip > 0:
        a_int, b_int, rep = noisy_readout(a_int, b_int, sp.n, sp.nelec, readout_flip, seed)
        info.update(rep)
    if mode == "product":
        mask, ua, ub = sp.product_mask(a_int, b_int)
        info.update(n_unique_alpha=ua, n_unique_beta=ub)
    else:
        dets = sp.sampled_dets(a_int, b_int)
        mask = sp.closure_mask(dets)
        info.update(n_sampled_dets=int(len(dets)))
    e, c, n_sel = sp.diagonalize(mask)
    hist = [(n_sel, e)]
    if mode == "closure":
        for _ in range(refine_rounds):
            hpsi = sp.solver.contract_2e(sp.h2e, c, sp.n, sp.nelec)
            score = hpsi**2 / (np.abs(e - sp.hdiag) + 1e-2)
            score[mask] = -1.0
            k = min(add_per_round, int((~mask).sum()))
            if k <= 0:
                break
            mask.ravel()[np.argpartition(score.ravel(), -k)[-k:]] = True
            e_new, c, n_sel = sp.diagonalize(mask, c0=c)
            hist.append((n_sel, e_new))
            done = abs(e_new - e) < 1e-4
            e = e_new
            if done:
                break
    info.update(
        space=int(n_sel),
        full_dim=int(sp.na * sp.nb),
        history=[(int(a), float(b)) for a, b in hist],
        seconds=round(time.time() - t0, 1),
    )
    d1, d2 = sp.solver.make_rdm12s(c, sp.n, sp.nelec)
    return float(e), d1, d2, sp.h1, info
