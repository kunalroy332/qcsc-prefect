"""
Generic one-shot DMET pipeline (mean-field Schmidt bath from a global UHF determinant, UCCSD fragment solver) with the
validation gates learned on Fe2S2:
  G0  embedded HF energy + e_core_const + ecore_full == global UHF energy         (embedding is exact at mean-field level)
  G1  E_DMET assembled from HF RDMs of every fragment == global UHF energy         (assembly formula is right)
  G2  energy rebuilt from each fragment's CCSD RDMs == its CCSD energy             (RDM convention is right)
  G3  sum of fragment populations (fit mu so it equals N_electrons)               (mu is NOT inherited from another setup)
Assembly:  E_DMET = ecore + sum_x ( E_x - 0.5 * E_cross,x ),
  E_x = sum_{p in x} [ (h+vcore)_pq g_pq ] + 1/2 sum_{p in x} (pq|rs) Gamma_pqrs ,  E_cross,x = sum_{p in x} vcore_pq g_pq
(for two fragments this is identical to baseline_b1_final_sqd_assembly: E_xA + E_xB - mean(E_cross)).
"""

import os
import sys
import time

import numpy as np
from pyscf import cc, gto, scf  # noqa: E402
from pyscf.cc.uccsd import _make_eris_incore  # noqa: E402

from dmet_sqd.embedding.embedded_hamiltonian import build_embedding_from_bath  # noqa: E402
from dmet_sqd.embedding.mean_field_bath import (
    classify_environment_orbitals,
    route_a_occupied_svd_bath,
)  # noqa: E402


class Problem:
    """Full-system Hamiltonian + global UHF determinant (orthonormal orbital basis)."""

    def __init__(self, h1, eri4, ecore, nelec, ms2, mo_a, mo_b, e_uhf):
        self.h1, self.eri, self.ecore, self.e_uhf = h1, eri4, ecore, e_uhf
        self.n = h1.shape[0]
        self.na, self.nb = (nelec + ms2) // 2, (nelec - ms2) // 2
        self.nelec = nelec
        self.occ_a, self.occ_b = mo_a[:, : self.na], mo_b[:, : self.nb]


def embed(P, frag, n_tol=1e-10):
    frag = sorted(frag)
    env = [i for i in range(P.n) if i not in set(frag)]
    ba = route_a_occupied_svd_bath(P.occ_a, frag, env, n_tol)
    bb = route_a_occupied_svd_bath(P.occ_b, frag, env, n_tol)
    ca = classify_environment_orbitals(P.occ_a, frag, env, n_tol)
    cb = classify_environment_orbitals(P.occ_b, frag, env, n_tol)
    e = build_embedding_from_bath(P.h1, P.eri, ba, bb, ca, cb, P.n, P.na, P.nb)
    na_e, nb_e = e["n_embed_alpha"], e["n_embed_beta"]
    n = max(na_e, nb_e)
    out = dict(
        frag=frag,
        n_frag=len(frag),
        n_embed_alpha=na_e,
        n_embed_beta=nb_e,
        n=n,
        ne_a=e["n_emb_alpha"],
        ne_b=e["n_emb_beta"],
        e_core=e["e_core_const"],
        n_core_a=ca["n_core"],
        n_core_b=cb["n_core"],
    )

    def pad1(h, k):
        H = np.zeros((n, n))
        H[:k, :k] = h
        for i in range(k, n):
            H[i, i] = 1.0e3
        return H

    def pad2(g, ka, kb):
        G = np.zeros((n, n, n, n))
        G[:ka, :ka, :kb, :kb] = g
        return G

    ka, kb = na_e, nb_e
    out["h1_a"] = pad1(e["h1e_embed"], ka)
    out["h1_b"] = pad1(e["h1e_embed_b"], kb)
    out["h1bare_a"] = pad1(e["h1e_bare_embed"], ka)
    out["h1bare_b"] = pad1(e["h1e_bare_embed_b"], kb)
    for i in range(ka, n):
        out["h1bare_a"][i, i] = 1.0e3
    out["eaa"] = pad2(e["eri_embed_aa"][:ka, :ka, :ka, :ka], ka, ka)
    out["ebb"] = pad2(e["eri_embed_bb"][:kb, :kb, :kb, :kb], kb, kb)
    out["eab"] = pad2(e["eri_embed_ab"][:ka, :ka, :kb, :kb], ka, kb)
    Ca, Cb = np.zeros((P.n, n)), np.zeros((P.n, n))
    Ca[:, :ka], Cb[:, :kb] = e["coeffs_alpha"], e["coeffs_beta"]
    out["Da0"] = Ca.T @ (P.occ_a @ P.occ_a.T) @ Ca
    out["Db0"] = Cb.T @ (P.occ_b @ P.occ_b.T) @ Cb
    return out


def _veff(E, Da, Db):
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
    Va, Vb = _veff(E, Da, Db)
    return 0.5 * (np.sum(Da * (2 * h1a + Va)) + np.sum(Db * (2 * h1b + Vb)))


def rdms_hf(Da, Db):
    d2aa = np.einsum("pq,rs->pqrs", Da, Da) - np.einsum("ps,rq->pqrs", Da, Da)
    d2bb = np.einsum("pq,rs->pqrs", Db, Db) - np.einsum("ps,rq->pqrs", Db, Db)
    d2ab = np.einsum("pq,rs->pqrs", Da, Db)
    return (Da, Db), (d2aa, d2ab, d2bb)


def fragment_terms(E, d1, d2):
    (d1a, d1b), (d2aa, d2ab, d2bb) = d1, d2
    nf = E["n_frag"]
    e_full = (
        np.sum(E["h1_a"] * d1a)
        + np.sum(E["h1_b"] * d1b)  # NOTE: caller passes mu-free h1 via E for terms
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
            np.einsum("pqrs,pqrs->", E["eab"][:nf], d2ab[:nf])  # alpha electron's orbital p in x
            + np.einsum("pqrs,pqrs->", E["eab"][:, :, :nf], d2ab[:, :, :nf])
        )  # beta electron's orbital r in x
        + 0.5 * np.einsum("pqrs,pqrs->", E["ebb"][:nf], d2bb[:nf])
    )
    va, vb = E["h1_a"] - E["h1bare_a"], E["h1_b"] - E["h1bare_b"]
    e_cross = np.sum(va[:nf] * d1a[:nf]) + np.sum(vb[:nf] * d1b[:nf])
    n_frag = np.trace(d1a[:nf, :nf]) + np.trace(d1b[:nf, :nf])
    return dict(
        e_x=float(e_x), e_cross=float(e_cross), n_frag=float(n_frag), e_emb_total=float(e_full)
    )


def solve_hf(E, mu=0.0, dm0=None, projected=True):
    """projected=True (default): the reference is the exact embedded image of the global UHF determinant (its density Da0/Db0),
    with the occupied and virtual blocks semicanonicalised by the embedded Fock matrix. No SCF is run: the global determinant is
    already stationary to ~1e-5 and re-solving per fragment can land on a different/unconverged solution. The Brillouin residual
    max|F_ov| is returned in mf.brillouin. projected=False runs the embedded SCF seeded from the projected density."""
    n, nf = E["n"], E["n_frag"]
    h1a, h1b = E["h1_a"].copy(), E["h1_b"].copy()
    h1a[:nf, :nf] -= mu * np.eye(nf)
    h1b[:nf, :nf] -= mu * np.eye(nf)
    mol = gto.M(verbose=0)
    mol.nelectron = E["ne_a"] + E["ne_b"]
    mol.spin = E["ne_a"] - E["ne_b"]
    mol.incore_anyway = True

    class MF(scf.uhf.UHF):
        def get_veff(self, mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
            Va, Vb = _veff(E, np.asarray(dm)[0], np.asarray(dm)[1])
            return np.stack([Va, Vb])

        def energy_nuc(self):
            return 0.0

    mf = MF(mol)
    mf.get_hcore = lambda *a: np.stack([h1a, h1b])
    mf.get_ovlp = lambda *a: np.eye(n)
    mf.max_cycle = 300
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-9
    mf.diis_space = 12
    if projected:
        Va, Vb = _veff(E, E["Da0"], E["Db0"])
        Fa, Fb = h1a + Va, h1b + Vb
        mo, occ, eps, brill = [], [], [], 0.0
        for F, D, ne in ((Fa, E["Da0"], E["ne_a"]), (Fb, E["Db0"], E["ne_b"])):
            w, v = np.linalg.eigh(D)  # eigenvalues ~1 (occupied) / ~0 (virtual)
            vo, vv = v[:, w > 0.5], v[:, w <= 0.5]
            assert vo.shape[1] == ne, f"projected occupied count {vo.shape[1]} != {ne}"
            eo, uo = np.linalg.eigh(vo.T @ F @ vo)
            ev, uv = np.linalg.eigh(vv.T @ F @ vv)
            co, cv = vo @ uo, vv @ uv
            brill = max(brill, float(np.abs(co.T @ F @ cv).max()))
            mo.append(np.hstack([co, cv]))
            eps.append(np.concatenate([eo, ev]))
            o = np.zeros(n)
            o[:ne] = 1.0
            occ.append(o)
        mf.mo_coeff = np.stack(mo)
        mf.mo_occ = np.stack(occ)
        mf.mo_energy = np.stack(eps)
        mf.converged = True
        mf.brillouin = brill
        Da, Db = mf.make_rdm1()
        mf.e_tot = float(hf_energy(E, h1a, h1b, Da, Db))
        return mf, h1a, h1b
    dm0 = np.stack([E["Da0"], E["Db0"]]) if dm0 is None else dm0
    mf.kernel(dm0=dm0)
    if not mf.converged:
        mf.level_shift = 0.3
        mf.kernel(dm0=mf.make_rdm1())
    mf.brillouin = float("nan")
    return mf, h1a, h1b


def solve_ccsd(E, mu=0.0):
    mf, h1a, h1b = solve_hf(E, mu)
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
    mycc.conv_tol = 1e-10
    mycc.conv_tol_normt = 1e-7
    mycc.max_cycle = 300
    mycc.diis_space = 14

    def ao2mofn(m):
        if isinstance(m, (tuple, list)):
            return gab.reshape(n * n, n * n)
        return (gaa if np.allclose(m, mo_a) else gbb).reshape(n * n, n * n)

    mycc.ao2mo = lambda mo_coeff=None: _make_eris_incore(mycc, mo_coeff, ao2mofn=ao2mofn)
    mycc.kernel()
    if not mycc.converged:  # retry: damped, more iterations, restart from current amplitudes
        mycc.level_shift = 0.2
        mycc.max_cycle = 1000
        mycc.diis_space = 20
        mycc.kernel(mycc.t1, mycc.t2)
    mycc.e_t_corr = float(mycc.ccsd_t()) if getattr(mycc, "do_t", True) else 0.0
    mycc.solve_lambda()
    d1 = mycc.make_rdm1()
    d2 = mycc.make_rdm2()
    d1a = mo_a @ d1[0] @ mo_a.T
    d1b = mo_b @ d1[1] @ mo_b.T
    d2aa = np.einsum("pqrs,ip,jq,kr,ls->ijkl", d2[0], mo_a, mo_a, mo_a, mo_a, optimize=True)
    d2ab = np.einsum("pqrs,ip,jq,kr,ls->ijkl", d2[1], mo_a, mo_a, mo_b, mo_b, optimize=True)
    d2bb = np.einsum("pqrs,ip,jq,kr,ls->ijkl", d2[2], mo_b, mo_b, mo_b, mo_b, optimize=True)
    return mf, mycc, (d1a, d1b), (d2aa, d2ab, d2bb), (h1a, h1b)


def assemble(P, parts):
    return P.ecore + sum(t["e_x"] - 0.5 * t["e_cross"] for t in parts)


def solve_fci(E, mu=0.0):
    """Exact embedded solve (direct_uhf FCI) -- use only for embedded dimension <= ~16 orbitals."""
    from pyscf import fci

    n, nf = E["n"], E["n_frag"]
    h1a, h1b = E["h1_a"].copy(), E["h1_b"].copy()
    h1a[:nf, :nf] -= mu * np.eye(nf)
    h1b[:nf, :nf] -= mu * np.eye(nf)
    s = fci.direct_uhf.FCISolver()
    s.conv_tol = 1e-10
    s.max_cycle = 300
    s.max_space = 16
    nel = (E["ne_a"], E["ne_b"])
    e, c = s.kernel((h1a, h1b), (E["eaa"], E["eab"], E["ebb"]), n, nel, verbose=0)
    c = np.asarray(c)
    d1, d2 = s.make_rdm12s(c, n, nel)
    return float(e), d1, d2, (h1a, h1b)
