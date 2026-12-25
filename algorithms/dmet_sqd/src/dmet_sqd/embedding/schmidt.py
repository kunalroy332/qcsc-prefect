"""One-shot DMET with spin-resolved (broken-symmetry UHF) Schmidt baths and spin-dependent embedding bases.

Pure NumPy/SciPy core, no Prefect or PySCF imports at module level (PySCF is only needed by ``solve_hf``'s optional SCF branch and
by tests), so it can run inside any task.  The fragment solver is NOT part of this module: ``embed`` returns the embedded
Hamiltonian ``E`` and the caller solves it (exact FCI, SQD through the SBD solver, ...) and hands RDMs back to ``fragment_terms`` /
``assemble``.

Conventions
-----------
* Orthonormal real orbital basis, chemist integrals ``(pq|rs)``; ``Problem.eri`` is an ``ERI`` provider (dense or Cholesky) so that
  large clusters (N of hundreds of orbitals) never need the dense N^4 tensor.
* Per spin sigma the global UHF determinant has occupied coefficients ``C^sigma (N x N_sigma)``; alpha and beta baths differ.
* ``E["h1_a"/"h1_b"]`` already contain the frozen-core potential; the chemical potential is applied by the solver as ``-mu`` on the
  first ``n_frag`` (fragment) diagonal entries.
* Embedding dimensions of alpha and beta may differ; both are padded to ``n = max`` with decoupled dummy orbitals (energy 1e3).
* Assembly: ``E_DMET = ecore + sum_x (E_x - 1/2 E_cross,x)`` with the alpha-beta term assigned by BOTH electrons' orbitals
  (``1/2 (first-alpha + first-beta)``); assigning it by the alpha electron only is wrong for spin-resolved baths.

Validation gates (see ``check_gates``): G0 embedded HF + e_core == E_UHF;  G1 assembly from HF RDMs == E_UHF;  G2 RDM energy ==
solver energy (``g2_residual``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .linalg_backends import svd as _svd


# ----------------------------------------------------------------------------------------------------------- integrals
class ERI:
    """Interface of a two-electron integral provider, chemist notation ``(pq|rs)``."""

    n: int

    def transform(self, c1, c2, c3, c4):  # -> (n1, n2, n3, n4)
        raise NotImplementedError

    def coulomb(self, d):  # J_pq = sum_rs (pq|rs) d_rs
        raise NotImplementedError

    def exchange(self, d):  # K_pq = sum_rs (pr|qs) d_rs
        raise NotImplementedError

    def to_dense(self):
        eye = np.eye(self.n)
        return self.transform(eye, eye, eye, eye)


class DenseERI(ERI):
    def __init__(self, eri):
        self.eri = np.asarray(eri)
        self.n = self.eri.shape[0]

    def transform(self, c1, c2, c3, c4):
        return np.einsum("pqrs,pi,qj,rk,sl->ijkl", self.eri, c1, c2, c3, c4, optimize=True)

    def coulomb(self, d):
        return np.einsum("pqrs,rs->pq", self.eri, d)

    def exchange(self, d):
        return np.einsum("prqs,rs->pq", self.eri, d)


class CholeskyERI(ERI):
    """``(pq|rs) = sum_Q L[Q,p,q] L[Q,r,s]`` with ``L`` of shape (naux, n, n) (symmetric in p,q).  Memory O(naux n^2)."""

    def __init__(self, chol):
        self.L = np.asarray(chol)
        self.n = self.L.shape[1]

    @staticmethod
    def from_dense(eri, tol=1e-10):
        n = eri.shape[0]
        m = eri.reshape(n * n, n * n)
        w, v = np.linalg.eigh(0.5 * (m + m.T))
        keep = w > tol
        return CholeskyERI((v[:, keep] * np.sqrt(w[keep])).T.reshape(-1, n, n))

    def transform(self, c1, c2, c3, c4):
        a = np.einsum("Qpq,pi,qj->Qij", self.L, c1, c2, optimize=True)
        b = (
            a
            if (c3 is c1 and c4 is c2)
            else np.einsum("Qpq,pi,qj->Qij", self.L, c3, c4, optimize=True)
        )
        return np.einsum("Qij,Qkl->ijkl", a, b, optimize=True)

    def coulomb(self, d):
        return np.einsum("Qpq,Q->pq", self.L, np.einsum("Qrs,rs->Q", self.L, d))

    def exchange(self, d):
        return np.einsum("Qpr,rs,Qqs->pq", self.L, d, self.L, optimize=True)


def as_eri(eri) -> ERI:
    return eri if isinstance(eri, ERI) else DenseERI(eri)


@dataclass
class Problem:
    """Full-system Hamiltonian plus the global UHF determinant (orthonormal basis)."""

    h1: np.ndarray
    eri: ERI
    ecore: float
    nelec: int
    ms2: int
    mo_a: np.ndarray
    mo_b: np.ndarray
    e_uhf: float

    def __post_init__(self):
        self.eri = as_eri(self.eri)
        self.n = self.h1.shape[0]
        self.na, self.nb = (self.nelec + self.ms2) // 2, (self.nelec - self.ms2) // 2
        self.occ_a, self.occ_b = self.mo_a[:, : self.na], self.mo_b[:, : self.nb]


# ----------------------------------------------------------------------------------------------------------- bath
def schmidt_bath(occ, frag, env, n_tol=1e-10, svd_backend="numpy"):
    """Knizia-Chan occupied-orbital Schmidt bath for ONE spin.  Returns (bath_coeffs_env (n_env x n_bath), lambdas).
    ``occ``: (N, N_sigma) occupied coefficients.  Modes with n_i = lambda_i^2 outside (n_tol, 1 - n_tol) are not entangled."""
    _u, lam, vh = _svd(occ[frag, :], backend=svd_backend)
    n_i = lam**2
    keep = (n_i > n_tol) & (n_i < 1.0 - n_tol)
    lam_k, v_k = lam[keep], vh[keep, :].T
    denom = np.sqrt(np.clip(1.0 - lam_k**2, 1e-14, None))
    bath = (occ[env, :] @ v_k) / denom[None, :]
    bath = bath / np.linalg.norm(bath, axis=0)[None, :]
    return bath, lam_k


def classify_environment(occ, env, n_tol=1e-10):
    """Environment orbitals -> core (occupation 1) / bath / virtual (occupation 0) from eigenvalues of the environment density block.
    Returns the number of core orbitals and their coefficients in the full basis."""
    c_env = occ[env, :]
    n_vals, u = np.linalg.eigh(c_env @ c_env.T)
    is_core = n_vals > 1.0 - n_tol
    core_full = occ @ (c_env.T @ u[:, is_core])
    return dict(
        n_core=int(is_core.sum()),
        n_bath=int(((n_vals >= n_tol) & ~is_core).sum()),
        core_full=core_full,
    )


def core_potential(eri: ERI, core_a, core_b):
    """Frozen-core mean-field potential per spin: J(D_a + D_b) - K(D_sigma)."""
    n = eri.n
    if core_a.shape[1] == 0 and core_b.shape[1] == 0:
        return np.zeros((n, n)), np.zeros((n, n))
    da, db = core_a @ core_a.T, core_b @ core_b.T
    j = eri.coulomb(da + db)
    return j - eri.exchange(da), j - eri.exchange(db)


def embed(P: Problem, frag, n_tol=1e-10, svd_backend="numpy"):
    """Spin-resolved Schmidt embedding of fragment ``frag``.  Returns the embedded Hamiltonian dict ``E`` (padded to n = max(n_a, n_b))."""
    frag = sorted(frag)
    fs = set(frag)
    env = [i for i in range(P.n) if i not in fs]
    N = P.n
    out_spin = {}
    for tag, occ in (("a", P.occ_a), ("b", P.occ_b)):
        bath, _lam = schmidt_bath(occ, frag, env, n_tol, svd_backend)
        cls = classify_environment(occ, env, n_tol)
        w = np.zeros((N, len(frag) + bath.shape[1]))
        for col, idx in enumerate(frag):
            w[idx, col] = 1.0
        w[np.ix_(env, np.arange(len(frag), w.shape[1]))] = bath
        out_spin[tag] = (w, cls)
    (wa, ca), (wb, cb) = out_spin["a"], out_spin["b"]
    va, vb = core_potential(P.eri, ca["core_full"], cb["core_full"])
    da_c, db_c = ca["core_full"] @ ca["core_full"].T, cb["core_full"] @ cb["core_full"].T
    e_core = float(
        np.sum(P.h1 * da_c) + np.sum(P.h1 * db_c) + 0.5 * (np.sum(va * da_c) + np.sum(vb * db_c))
    )
    ka, kb = wa.shape[1], wb.shape[1]
    n = max(ka, kb)

    def pad1(h, k):
        out = np.zeros((n, n))
        out[:k, :k] = h
        for i in range(k, n):
            out[i, i] = 1.0e3
        return out

    def pad2(g, ka_, kb_):
        out = np.zeros((n, n, n, n))
        out[:ka_, :ka_, :kb_, :kb_] = g
        return out

    h1a, h1b = wa.T @ (P.h1 + va) @ wa, wb.T @ (P.h1 + vb) @ wb
    h1a_bare, h1b_bare = wa.T @ P.h1 @ wa, wb.T @ P.h1 @ wb
    E = dict(
        frag=frag,
        n_frag=len(frag),
        n_embed_alpha=ka,
        n_embed_beta=kb,
        n=n,
        ne_a=P.na - ca["n_core"],
        ne_b=P.nb - cb["n_core"],
        e_core=e_core,
        n_core_a=ca["n_core"],
        n_core_b=cb["n_core"],
    )
    E["h1_a"], E["h1_b"] = pad1(h1a, ka), pad1(h1b, kb)
    E["h1bare_a"], E["h1bare_b"] = pad1(h1a_bare, ka), pad1(h1b_bare, kb)
    E["eaa"] = pad2(P.eri.transform(wa, wa, wa, wa), ka, ka)
    E["ebb"] = pad2(P.eri.transform(wb, wb, wb, wb), kb, kb)
    E["eab"] = pad2(P.eri.transform(wa, wa, wb, wb), ka, kb)
    Ca, Cb = np.zeros((N, n)), np.zeros((N, n))
    Ca[:, :ka], Cb[:, :kb] = wa, wb
    E["coeffs_a"], E["coeffs_b"] = Ca, Cb
    E["Da0"], E["Db0"] = Ca.T @ (P.occ_a @ P.occ_a.T) @ Ca, Cb.T @ (P.occ_b @ P.occ_b.T) @ Cb
    return E


# ----------------------------------------------------------------------------------------------------------- mean field
def veff(E, Da, Db):
    Va = (
        np.einsum("pqrs,rs->pq", E["eaa"], Da)
        - np.einsum("prqs,rs->pq", E["eaa"], Da)
        + np.einsum("pqrs,rs->pq", E["eab"], Db)
    )
    Vb = (
        np.einsum("pqrs,rs->pq", E["ebb"], Db)
        - np.einsum("prqs,rs->pq", E["ebb"], Db)
        + np.einsum("rspq,rs->pq", E["eab"], Da)
    )
    return Va, Vb


def hf_energy(E, h1a, h1b, Da, Db):
    Va, Vb = veff(E, Da, Db)
    return 0.5 * (np.sum(Da * (2 * h1a + Va)) + np.sum(Db * (2 * h1b + Vb)))


def rdms_hf(Da, Db):
    d2aa = np.einsum("pq,rs->pqrs", Da, Da) - np.einsum("ps,rq->pqrs", Da, Da)
    d2bb = np.einsum("pq,rs->pqrs", Db, Db) - np.einsum("ps,rq->pqrs", Db, Db)
    d2ab = np.einsum("pq,rs->pqrs", Da, Db)
    return (Da, Db), (d2aa, d2ab, d2bb)


def with_mu(E, mu):
    nf = E["n_frag"]
    h1a, h1b = E["h1_a"].copy(), E["h1_b"].copy()
    h1a[:nf, :nf] -= mu * np.eye(nf)
    h1b[:nf, :nf] -= mu * np.eye(nf)
    return h1a, h1b


def projected_reference(E, mu=0.0):
    """Exact embedded image of the global determinant, semicanonicalised by the embedded Fock matrix (no SCF).
    Returns dict(mo=(M_a, M_b), eps, e_hf, brillouin, h1=(h1a, h1b))."""
    h1a, h1b = with_mu(E, mu)
    Va, Vb = veff(E, E["Da0"], E["Db0"])
    mos, eps, brill = [], [], 0.0
    for F, D, ne in ((h1a + Va, E["Da0"], E["ne_a"]), (h1b + Vb, E["Db0"], E["ne_b"])):
        w, v = np.linalg.eigh(D)
        vo, vv = v[:, w > 0.5], v[:, w <= 0.5]
        assert vo.shape[1] == ne, f"projected occupied count {vo.shape[1]} != {ne}"
        eo, uo = np.linalg.eigh(vo.T @ F @ vo)
        ev, uv = np.linalg.eigh(vv.T @ F @ vv)
        co, cv = vo @ uo, vv @ uv
        brill = max(brill, float(np.abs(co.T @ F @ cv).max()) if cv.size and co.size else 0.0)
        mos.append(np.hstack([co, cv]))
        eps.append(np.concatenate([eo, ev]))
    return dict(
        mo=tuple(mos),
        eps=tuple(eps),
        e_hf=float(hf_energy(E, h1a, h1b, E["Da0"], E["Db0"])),
        brillouin=brill,
        h1=(h1a, h1b),
    )


# ----------------------------------------------------------------------------------------------------------- energies
def fragment_terms(E, d1, d2):
    """Fragment energy pieces from spin-resolved RDMs: d1=(gamma_a, gamma_b), d2=(Gamma_aa, Gamma_ab, Gamma_bb) in the embedding basis."""
    (d1a, d1b), (d2aa, d2ab, d2bb) = d1, d2
    nf = E["n_frag"]
    e_full = (
        np.sum(E["h1_a"] * d1a)
        + np.sum(E["h1_b"] * d1b)
        + 0.5 * np.einsum("pqrs,pqrs->", E["eaa"], d2aa)
        + np.einsum("pqrs,pqrs->", E["eab"], d2ab)
        + 0.5 * np.einsum("pqrs,pqrs->", E["ebb"], d2bb)
    )
    e_x = (
        np.sum(E["h1_a"][:nf] * d1a[:nf])
        + np.sum(E["h1_b"][:nf] * d1b[:nf])
        + 0.5 * np.einsum("pqrs,pqrs->", E["eaa"][:nf], d2aa[:nf])
        + 0.5
        * (
            np.einsum("pqrs,pqrs->", E["eab"][:nf], d2ab[:nf])
            + np.einsum("pqrs,pqrs->", E["eab"][:, :, :nf], d2ab[:, :, :nf])
        )
        + 0.5 * np.einsum("pqrs,pqrs->", E["ebb"][:nf], d2bb[:nf])
    )
    va, vb = E["h1_a"] - E["h1bare_a"], E["h1_b"] - E["h1bare_b"]
    e_cross = np.sum(va[:nf] * d1a[:nf]) + np.sum(vb[:nf] * d1b[:nf])
    return dict(
        e_x=float(e_x),
        e_cross=float(e_cross),
        n_frag=float(np.trace(d1a[:nf, :nf]) + np.trace(d1b[:nf, :nf])),
        e_emb_total=float(e_full),
    )


def assemble(P: Problem, parts):
    return P.ecore + sum(t["e_x"] - 0.5 * t["e_cross"] for t in parts)


def g2_residual(E, mu, d1, d2, e_solver):
    """RDM-convention gate: energy rebuilt from the RDMs minus the solver's own energy (should be ~1e-12)."""
    h1a, h1b = with_mu(E, mu)
    (d1a, d1b), (d2aa, d2ab, d2bb) = d1, d2
    e = (
        np.sum(h1a * d1a)
        + np.sum(h1b * d1b)
        + 0.5 * np.einsum("pqrs,pqrs->", E["eaa"], d2aa)
        + np.einsum("pqrs,pqrs->", E["eab"], d2ab)
        + 0.5 * np.einsum("pqrs,pqrs->", E["ebb"], d2bb)
    )
    return float(e - e_solver)


def check_gates(P: Problem, embeddings):
    """G0 (per fragment) and G1 (assembly) at mean-field level.  Returns dict(g0=[...], g1=float)."""
    terms, g0 = [], []
    for E in embeddings:
        ref = projected_reference(E, 0.0)
        g0.append(float(ref["e_hf"] + E["e_core"] + P.ecore - P.e_uhf))
        d1, d2 = rdms_hf(E["Da0"], E["Db0"])
        terms.append(fragment_terms(E, d1, d2))
    return dict(g0=g0, g1=float(assemble(P, terms) - P.e_uhf))


# ----------------------------------------------------------------------------------------------------------- bases
def to_mo_frame(E, mu, mo):
    """H(mu) in the embedded semicanonical MO frame ``mo=(M_a, M_b)``.  The -mu N_X term is a projector in the embedding basis, so it is
    added BEFORE rotating; the returned dict has n_frag = 0 (no further mu shift)."""
    Ma, Mb = (np.asarray(m) for m in mo)
    ha, hb = with_mu(E, mu)

    def t(g, A, B):
        return np.einsum("pqrs,pi,qj,rk,sl->ijkl", g, A, A, B, B, optimize=True)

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
    """Back-rotate spin-resolved RDMs from the MO frame to the embedding basis (needed before ``fragment_terms``)."""
    Ma, Mb = (np.asarray(m) for m in mo)

    def g(x, A, B):
        return np.einsum("ijkl,pi,qj,rk,sl->pqrs", x, A, A, B, B, optimize=True)

    return (Ma @ d1[0] @ Ma.T, Mb @ d1[1] @ Mb.T), (
        g(d2[0], Ma, Ma),
        g(d2[1], Ma, Mb),
        g(d2[2], Mb, Mb),
    )


# ----------------------------------------------------------------------------------------------------------- overlapping fragments
def per_orbital_terms(E, d1, d2):
    """Per-fragment-orbital energy pieces (first ``n_frag`` embedding indices, sorted fragment order):
    e_p = sum_q h~_pq gamma_pq + 1/2 sum (pq|rs) Gamma_pqrs [p first; alpha-beta term symmetrised],  e_cross_p = sum_q v_core,pq gamma_pq,  n_p = gamma^a_pp + gamma^b_pp."""
    (d1a, d1b), (d2aa, d2ab, d2bb) = d1, d2
    nf = E["n_frag"]
    va, vb = E["h1_a"] - E["h1bare_a"], E["h1_b"] - E["h1bare_b"]
    ep, ec, npop = np.zeros(nf), np.zeros(nf), np.zeros(nf)
    for p in range(nf):
        ep[p] = (
            np.sum(E["h1_a"][p] * d1a[p])
            + np.sum(E["h1_b"][p] * d1b[p])
            + 0.5 * np.einsum("qrs,qrs->", E["eaa"][p], d2aa[p])
            + 0.5
            * (
                np.einsum("qrs,qrs->", E["eab"][p], d2ab[p])
                + np.einsum("qrs,qrs->", E["eab"][:, :, p], d2ab[:, :, p])
            )
            + 0.5 * np.einsum("qrs,qrs->", E["ebb"][p], d2bb[p])
        )
        ec[p] = np.sum(va[p] * d1a[p]) + np.sum(vb[p] * d1b[p])
        npop[p] = d1a[p, p] + d1b[p, p]
    return dict(frag=list(E["frag"]), ep=ep, ec=ec, npop=npop)


def multiplicity(n, fragments):
    m = np.zeros(n)
    for f in fragments:
        m[list(f)] += 1
    if not (m >= 1).all():
        raise ValueError("fragments must cover every orbital")
    return m


def assemble_overlap(P: Problem, orbital_terms):
    """E = ecore + sum_x sum_{p in x} (e_p - 1/2 e_cross_p) / m_p, and N = sum_x sum_{p in x} n_p / m_p  (m_p = number of fragments containing p).
    With disjoint fragments this equals ``assemble``."""
    m = multiplicity(P.n, [t["frag"] for t in orbital_terms])
    e = P.ecore + sum(
        float(np.sum((t["ep"] - 0.5 * t["ec"]) / m[t["frag"]])) for t in orbital_terms
    )
    n_el = sum(float(np.sum(t["npop"] / m[t["frag"]])) for t in orbital_terms)
    return e, n_el


def check_gates_overlap(P: Problem, embeddings):
    """G1 for overlapping fragments: the weighted assembly from HF RDMs must return E_UHF (every embedding reproduces the global HF per-orbital energies)."""
    terms = []
    for E in embeddings:
        d1, d2 = rdms_hf(E["Da0"], E["Db0"])
        terms.append(per_orbital_terms(E, d1, d2))
    e, n_el = assemble_overlap(P, terms)
    return dict(g1=float(e - P.e_uhf), n_electrons=float(n_el))


def coupling_participation(W, set_a, set_b):
    """For a bipartition (set_a, set_b) and a symmetric orbital coupling matrix W (e.g. |gamma^a|+|gamma^b|, exchange, MI): the cut weight each orbital contributes,
    participation_p = sum_{q in other side} W_pq.  Returns dict(orbital -> value); a rule for choosing the orbitals to share is to take the largest of these on each side."""
    pa = {p: float(sum(W[p, q] for q in set_b)) for p in set_a}
    pb = {q: float(sum(W[q, p] for p in set_a)) for q in set_b}
    return pa, pb
