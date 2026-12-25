"""Cumulant-partitioned DMET energy E[gamma_x, K_x] (Sec. II B, Eq. 13 of Nusspickel/Booth-group "Effective reconstruction of expectation values from ab initio quantum embedding",
King's College London) for the spin-unrestricted Schmidt-bath embeddings of pkg/dmet.py.

Standard (democratic) DMET energy used so far:  E = E_core + sum_x (e_x - e_cross,x/2), built from the democratically partitioned 2-RDM.  Here the 2-RDM is rebuilt as
    Gamma = [mean-field product form of the democratically partitioned 1-RDM gamma] + sum_x P^x K~^x ,
K~^x = cluster 2-RDM minus the product form of the cluster 1-RDM (the connected part, non-zero only inside the embedding space), P^x = symmetric four-index projection onto the fragment orbitals
of cluster x ((P K)_pqrs = (1/4)([p in x]+[q in x]+[r in x]+[s in x]) K_pqrs in the embedding basis, where the fragment orbitals are the first n_frag basis vectors).
With the full-system integrals:   E = E_const + sum_s tr(h gamma_s) + 1/2 rho.J(rho) - 1/2 sum_s gamma_s.K(gamma_s) + sum_x 1/2 sum (pq|rs)_x (P K~^x)
(spin-resolved; same-spin product form gamma_pq gamma_rs - gamma_ps gamma_rq, opposite spin gamma_pq gamma_rs).
A single fragment covering all orbitals returns the exact energy of the cluster state (gate).
usage (module): cumulant_energy(P, embeddings, rdms) -> dict(E, n_total, e_democratic_parts)
   embeddings: list of dmet.embed(...) dicts; rdms: list of (d1=(ga,gb), d2=(gaa,gab,gbb)) in the embedding basis for the SAME mu."""

import numpy as np


def cluster_full_density(P, E, d1, spin):
    """cluster 1-RDM in the full orbital basis: C d1 C^T + frozen core density"""
    C = E["coeffs_a"] if spin == 0 else E["coeffs_b"]
    occ = P.occ_a if spin == 0 else P.occ_b
    Docc = occ @ occ.T
    D0 = C.T @ Docc @ C
    core = Docc - C @ D0 @ C.T
    return C @ d1[spin] @ C.T + core


def cumulant_energy(P, embeddings, rdms):
    N = P.n
    gam = [np.zeros((N, N)), np.zeros((N, N))]
    for E, (d1, d2) in zip(embeddings, rdms):
        s = np.zeros(N)
        s[E["frag"]] = 1.0
        W = 0.5 * (s[:, None] + s[None, :])
        for sp in (0, 1):
            gam[sp] += W * cluster_full_density(P, E, d1, sp)
    ga, gb = gam
    rho = ga + gb
    e1 = float(np.sum(P.h1 * rho))
    e2_mf = 0.5 * float(np.sum(rho * P.eri.coulomb(rho))) - 0.5 * float(
        np.sum(ga * P.eri.exchange(ga)) + np.sum(gb * P.eri.exchange(gb))
    )
    ek = 0.0
    for E, (d1, d2) in zip(embeddings, rdms):
        n, nf = E["n"], E["n_frag"]
        (d1a, d1b), (d2aa, d2ab, d2bb) = d1, d2
        Kaa = d2aa - (np.einsum("pq,rs->pqrs", d1a, d1a) - np.einsum("ps,rq->pqrs", d1a, d1a))
        Kbb = d2bb - (np.einsum("pq,rs->pqrs", d1b, d1b) - np.einsum("ps,rq->pqrs", d1b, d1b))
        Kab = d2ab - np.einsum("pq,rs->pqrs", d1a, d1b)
        ind = (np.arange(n) < nf).astype(float)
        w4 = 0.25 * (
            ind[:, None, None, None]
            + ind[None, :, None, None]
            + ind[None, None, :, None]
            + ind[None, None, None, :]
        )
        ek += 0.5 * float(
            np.einsum("pqrs,pqrs->", E["eaa"], w4 * Kaa)
            + 2.0 * np.einsum("pqrs,pqrs->", E["eab"], w4 * Kab)
            + np.einsum("pqrs,pqrs->", E["ebb"], w4 * Kbb)
        )
    return dict(
        E=float(P.ecore + e1 + e2_mf + ek),
        n_total=float(np.trace(rho)),
        e1=e1,
        e2_mf=e2_mf,
        e_cumulant=ek,
    )


def cumulant_variants(P, embeddings, rdms):
    """Variants of the cumulant-partitioned energy, evaluated on the same fragment RDMs (no new solves):
      'proj4'   the projection used so far: weight (1/4) sum_{pqrs} [index in fragment]   (Eq. 13 of the King's College paper, symmetric four-index projection)
      'proj2'   weight 1/2 ([p in x] + [r in x]) -- projects only the first index of each electron pair (fragment owns the electron pair if one of the two electrons is on it)
      'proj1'   weight [p in x] -- the first index only (the 'row' projection)
      'whole'   weight 1 for the whole cluster block (no fragment projection: every fragment contributes its full cumulant; double counts the bath region)
      'dem2'    democratic energy built from the cumulant-free product form: mean-field product of the democratic gamma only (K = 0); isolates how much the correlation remainder contributes
    Returns dict variant -> energy."""
    N = P.n
    gam = [np.zeros((N, N)), np.zeros((N, N))]
    for E, (d1, d2) in zip(embeddings, rdms):
        s = np.zeros(N)
        s[E["frag"]] = 1.0
        W = 0.5 * (s[:, None] + s[None, :])
        for sp in (0, 1):
            gam[sp] += W * cluster_full_density(P, E, d1, sp)
    ga, gb = gam
    rho = ga + gb
    e1 = float(np.sum(P.h1 * rho))
    e2 = 0.5 * float(np.sum(rho * P.eri.coulomb(rho))) - 0.5 * float(
        np.sum(ga * P.eri.exchange(ga)) + np.sum(gb * P.eri.exchange(gb))
    )
    out = {"dem2": float(P.ecore + e1 + e2)}
    for name in ("proj4", "proj2", "proj1", "whole"):
        ek = 0.0
        for E, (d1, d2) in zip(embeddings, rdms):
            n, nf = E["n"], E["n_frag"]
            (d1a, d1b), (d2aa, d2ab, d2bb) = d1, d2
            Kaa = d2aa - (np.einsum("pq,rs->pqrs", d1a, d1a) - np.einsum("ps,rq->pqrs", d1a, d1a))
            Kbb = d2bb - (np.einsum("pq,rs->pqrs", d1b, d1b) - np.einsum("ps,rq->pqrs", d1b, d1b))
            Kab = d2ab - np.einsum("pq,rs->pqrs", d1a, d1b)
            ind = (np.arange(n) < nf).astype(float)
            if name == "proj4":
                w4 = 0.25 * (
                    ind[:, None, None, None]
                    + ind[None, :, None, None]
                    + ind[None, None, :, None]
                    + ind[None, None, None, :]
                )
            elif name == "proj2":
                w4 = (
                    0.5
                    * (ind[:, None, None, None] + ind[None, None, :, None])
                    * np.ones((n, n, n, n))
                )
            elif name == "proj1":
                w4 = ind[:, None, None, None] * np.ones((n, n, n, n))
            else:
                w4 = np.ones((n, n, n, n))
            ek += 0.5 * float(
                np.einsum("pqrs,pqrs->", E["eaa"], w4 * Kaa)
                + 2.0 * np.einsum("pqrs,pqrs->", E["eab"], w4 * Kab)
                + np.einsum("pqrs,pqrs->", E["ebb"], w4 * Kbb)
            )
        out[name] = float(P.ecore + e1 + e2 + ek)
    return out


def cumulant_eq18(P, embeddings, rdms):
    """Eq. 18 variant: mean-field (UHF) reference density gamma0 for the product part of the two-body matrix.
    E = E_core + E_HF[gamma0] + sum_s tr(F_s[gamma0] (gamma_s - gamma0_s)) + sum_x 1/2 sum (pq|rs)_x (P^x K^x),  K^x = Gamma^x - Gamma_MF[gamma0_x, dgamma^x]  (cluster basis; gamma0_x = UHF density in the embedding basis)."""
    N = P.n
    gam = [np.zeros((N, N)), np.zeros((N, N))]
    for E, (d1, d2) in zip(embeddings, rdms):
        s = np.zeros(N)
        s[E["frag"]] = 1.0
        W = 0.5 * (s[:, None] + s[None, :])
        for sp in (0, 1):
            gam[sp] += W * cluster_full_density(P, E, d1, sp)
    ga, gb = gam
    d0 = (P.occ_a @ P.occ_a.T, P.occ_b @ P.occ_b.T)
    J = P.eri.coulomb(d0[0] + d0[1])
    Fa0 = P.h1 + J - P.eri.exchange(d0[0])
    Fb0 = P.h1 + J - P.eri.exchange(d0[1])
    eHF = 0.5 * float(np.sum(d0[0] * (P.h1 + Fa0)) + np.sum(d0[1] * (P.h1 + Fb0)))
    e = P.ecore + eHF + float(np.sum(Fa0 * (ga - d0[0])) + np.sum(Fb0 * (gb - d0[1])))
    pr = lambda x, y, same: (
        (np.einsum("pq,rs->pqrs", x, y) - np.einsum("ps,rq->pqrs", x, y))
        if same
        else np.einsum("pq,rs->pqrs", x, y)
    )
    for E, (d1, d2) in zip(embeddings, rdms):
        n, nf = E["n"], E["n_frag"]
        (d1a, d1b), (d2aa, d2ab, d2bb) = d1, d2
        D0a = E["coeffs_a"].T @ d0[0] @ E["coeffs_a"]
        D0b = E["coeffs_b"].T @ d0[1] @ E["coeffs_b"]
        dA, dB = d1a - D0a, d1b - D0b
        Maa = pr(D0a, D0a, 1) + pr(D0a, dA, 1) + pr(dA, D0a, 1)
        Mbb = pr(D0b, D0b, 1) + pr(D0b, dB, 1) + pr(dB, D0b, 1)
        Mab = pr(D0a, D0b, 0) + pr(D0a, dB, 0) + pr(dA, D0b, 0)
        ind = (np.arange(n) < nf).astype(float)
        w4 = 0.25 * (
            ind[:, None, None, None]
            + ind[None, :, None, None]
            + ind[None, None, :, None]
            + ind[None, None, None, :]
        )
        e += 0.5 * float(
            np.einsum("pqrs,pqrs->", E["eaa"], w4 * (d2aa - Maa))
            + 2.0 * np.einsum("pqrs,pqrs->", E["eab"], w4 * (d2ab - Mab))
            + np.einsum("pqrs,pqrs->", E["ebb"], w4 * (d2bb - Mbb))
        )
    return float(e)
