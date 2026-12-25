"""Wavefunction-based linear functional E[Psi_x] of Nusspickel, Ibrahim and Booth (arXiv:2210.14561, Sec. III, Eqs. 21-25 and 35-37), for embedded
clusters with a UHF reference.

A correlated cluster state (a CI vector over alpha and beta strings in the semicanonical frame of the cluster) is written as C1/C2 amplitudes relative to
the embedded UHF determinant (lowest na alpha and nb beta orbitals).  The fragment projector acts symmetrically on the occupied indices only:
    (P C1)_i^a      = sum_k P_ik c_k^a
    (P C2)_ij^ab    = 1/2 sum_k (P_ik c_kj^ab + P_jk c_ik^ab)        (alpha index with the alpha projector, beta index with the beta projector)
and the energy is the linear functional E = E_HF + sum_x [ sum F_ia (P C1)_ia + 1/4 sum (P C2)_ij^ab <ij||ab> + ... ].

Determinant conventions: gauge "alphafirst" (spin-orbital index k for alpha, n+k for beta; pyscf) or "inter" (index 2k for alpha, 2k+1 for beta; the SBD
diagonalizer).  The eigenvalue identity of the reference row,  E_sol - E_ref = sum_J H_{ref,J} c_J / c_ref,  validates any extraction.
"""

import numpy as np


def _exc(strings, nocc, n, ref):
    out = {1: [], 2: []}
    for idx, s in enumerate(strings):
        s = int(s)
        if s == ref:
            continue
        holes = [k for k in range(nocc) if not (s >> k) & 1]
        parts = [k for k in range(nocc, n) if (s >> k) & 1]
        if len(holes) in (1, 2) and len(parts) == len(holes):
            out[len(holes)].append((idx, holes, parts))
    return out


def _sgn_ops(R, holes, parts):
    """sign of  a+_{p1} a+_{p2} a_{h2} a_{h1} |R>  (holes applied in the order given, particles in reverse order of the list)."""
    s = 1
    for p in holes:
        s *= -1 if bin(R & ((1 << p) - 1)).count("1") % 2 else 1
        R ^= 1 << p
    for p in reversed(parts):
        s *= -1 if bin(R & ((1 << p) - 1)).count("1") % 2 else 1
        R |= 1 << p
    return s


class Frame:
    """string bookkeeping for one cluster: strings sa, sb (python ints, bit k = frame orbital k), reference row/column, excitation lists and signs."""

    def __init__(self, sa, sb, n, na, nb, gauge="alphafirst"):
        self.n, self.na, self.nb, self.gauge = n, na, nb, gauge
        self.sa = [int(x) for x in sa]
        self.sb = [int(x) for x in sb]
        refa, refb = (1 << na) - 1, (1 << nb) - 1
        self.ia0 = self.sa.index(refa)
        self.ib0 = self.sb.index(refb)
        self.Ea = _exc(self.sa, na, n, refa)
        self.Eb = _exc(self.sb, nb, n, refb)
        so = (lambda k, s: 2 * k + s) if gauge == "inter" else (lambda k, s: k + n * s)
        self.so = so
        self.R0 = sum(1 << so(k, 0) for k in range(na)) + sum(1 << so(k, 1) for k in range(nb))

    def sg(self, hs, ps):
        so = self.so
        return _sgn_ops(self.R0, [so(k, s) for k, s in hs], [so(k, s) for k, s in ps])


def extract_amplitudes(C, fr):
    """C1/C2 amplitudes (intermediate normalization) of the CI matrix C[alpha string, beta string]."""
    n, na, nb = fr.n, fr.na, fr.nb
    cref = float(C[fr.ia0, fr.ib0])
    nva, nvb = n - na, n - nb
    t1a = np.zeros((na, nva))
    t1b = np.zeros((nb, nvb))
    t2aa = np.zeros((na, na, nva, nva))
    t2bb = np.zeros((nb, nb, nvb, nvb))
    t2ab = np.zeros((na, nb, nva, nvb))
    for idx, h, p in fr.Ea[1]:
        t1a[h[0], p[0] - na] = fr.sg([(h[0], 0)], [(p[0], 0)]) * C[idx, fr.ib0] / cref
    for idx, h, p in fr.Eb[1]:
        t1b[h[0], p[0] - nb] = fr.sg([(h[0], 1)], [(p[0], 1)]) * C[fr.ia0, idx] / cref
    for idx, h, p in fr.Ea[2]:
        i, j = h
        a, b = p[0] - na, p[1] - na
        c = fr.sg([(i, 0), (j, 0)], [(p[0], 0), (p[1], 0)]) * C[idx, fr.ib0] / cref
        t2aa[i, j, a, b] = c
        t2aa[j, i, a, b] = -c
        t2aa[i, j, b, a] = -c
        t2aa[j, i, b, a] = c
    for idx, h, p in fr.Eb[2]:
        i, j = h
        a, b = p[0] - nb, p[1] - nb
        c = fr.sg([(i, 1), (j, 1)], [(p[0], 1), (p[1], 1)]) * C[fr.ia0, idx] / cref
        t2bb[i, j, a, b] = c
        t2bb[j, i, a, b] = -c
        t2bb[i, j, b, a] = -c
        t2bb[j, i, b, a] = c
    if fr.Ea[1] and fr.Eb[1]:
        Ia = np.array([e[0] for e in fr.Ea[1]])
        Ib = np.array([e[0] for e in fr.Eb[1]])
        sub = np.asarray(C[np.ix_(Ia, Ib)])
        for r, (_, ha, pa) in enumerate(fr.Ea[1]):
            for s_, (_, hb, pb) in enumerate(fr.Eb[1]):
                t2ab[ha[0], hb[0], pa[0] - na, pb[0] - nb] = (
                    fr.sg([(ha[0], 0), (hb[0], 1)], [(pa[0], 0), (pb[0], 1)]) * sub[r, s_] / cref
                )
    return dict(t1a=t1a, t1b=t1b, t2aa=t2aa, t2bb=t2bb, t2ab=t2ab, cref=cref)


def vector_from_amplitudes(t, fr):
    """CI matrix (reference coefficient 1) containing only the reference, singles and doubles given by the amplitudes (inverse of extract_amplitudes)."""
    C = np.zeros((len(fr.sa), len(fr.sb)))
    C[fr.ia0, fr.ib0] = 1.0
    na, nb = fr.na, fr.nb
    for idx, h, p in fr.Ea[1]:
        C[idx, fr.ib0] = fr.sg([(h[0], 0)], [(p[0], 0)]) * t["t1a"][h[0], p[0] - na]
    for idx, h, p in fr.Eb[1]:
        C[fr.ia0, idx] = fr.sg([(h[0], 1)], [(p[0], 1)]) * t["t1b"][h[0], p[0] - nb]
    for idx, h, p in fr.Ea[2]:
        C[idx, fr.ib0] = (
            fr.sg([(h[0], 0), (h[1], 0)], [(p[0], 0), (p[1], 0)])
            * t["t2aa"][h[0], h[1], p[0] - na, p[1] - na]
        )
    for idx, h, p in fr.Eb[2]:
        C[fr.ia0, idx] = (
            fr.sg([(h[0], 1), (h[1], 1)], [(p[0], 1), (p[1], 1)])
            * t["t2bb"][h[0], h[1], p[0] - nb, p[1] - nb]
        )
    for ia, ha, pa in fr.Ea[1]:
        for ib, hb, pb in fr.Eb[1]:
            C[ia, ib] = (
                fr.sg([(ha[0], 0), (hb[0], 1)], [(pa[0], 0), (pb[0], 1)])
                * t["t2ab"][ha[0], hb[0], pa[0] - na, pb[0] - nb]
            )
    return C


def project_amplitudes(t, Pa, Pb):
    """symmetric projection of the amplitudes on their occupied indices (Eqs. 23-24)."""
    return dict(
        t1a=np.einsum("ik,ka->ia", Pa, t["t1a"]),
        t1b=np.einsum("ik,ka->ia", Pb, t["t1b"]),
        t2aa=0.5
        * (np.einsum("ik,kjab->ijab", Pa, t["t2aa"]) + np.einsum("jk,ikab->ijab", Pa, t["t2aa"])),
        t2bb=0.5
        * (np.einsum("ik,kjab->ijab", Pb, t["t2bb"]) + np.einsum("jk,ikab->ijab", Pb, t["t2bb"])),
        t2ab=0.5
        * (np.einsum("ik,kjab->ijab", Pa, t["t2ab"]) + np.einsum("jl,ilab->ijab", Pb, t["t2ab"])),
        cref=t.get("cref", 1.0),
    )


def integral_blocks(h1a, h1b, eaa, eab, ebb, na, nb):
    """Fock occupied-virtual blocks and antisymmetrized <ij||ab> of a cluster Hamiltonian (chemist ERIs (pq|rs), orbitals ordered occupied first)."""
    oa, ob = np.arange(na), np.arange(nb)
    Fa = (
        h1a[:na, na:]
        + sum(eaa[:na, na:, j, j] - eaa[:na, j, j, na:] for j in oa)
        + sum(eab[:na, na:, j, j] for j in ob)
    )
    Fb = (
        h1b[:nb, nb:]
        + sum(ebb[:nb, nb:, j, j] - ebb[:nb, j, j, nb:] for j in ob)
        + sum(eab[j, j, :nb, nb:] for j in oa)
    )
    X = eaa[:na, na:, :na, na:]
    d_aa = np.einsum("iajb->ijab", X) - np.einsum("ibja->ijab", X)
    X = ebb[:nb, nb:, :nb, nb:]
    d_bb = np.einsum("iajb->ijab", X) - np.einsum("ibja->ijab", X)
    d_ab = np.einsum("iajb->ijab", eab[:na, na:, :nb, nb:])
    return Fa, Fb, d_aa, d_bb, d_ab


def correlation_energy(t, blocks):
    Fa, Fb, d_aa, d_bb, d_ab = blocks
    return float(
        np.sum(Fa * t["t1a"])
        + np.sum(Fb * t["t1b"])
        + 0.25 * np.sum(t["t2aa"] * d_aa)
        + 0.25 * np.sum(t["t2bb"] * d_bb)
        + np.sum(t["t2ab"] * d_ab)
    )


def reference_energy(h1a, h1b, eaa, eab, ebb, na, nb):
    oa, ob = np.arange(na), np.arange(nb)
    return float(
        sum(h1a[i, i] for i in oa)
        + sum(h1b[i, i] for i in ob)
        + 0.5 * sum(eaa[i, i, j, j] - eaa[i, j, j, i] for i in oa for j in oa)
        + 0.5 * sum(ebb[i, i, j, j] - ebb[i, j, j, i] for i in ob for j in ob)
        + sum(eab[i, i, j, j] for i in oa for j in ob)
    )


def fragment_projector(M, nf, nocc):
    """P_ik = sum over fragment cluster orbitals c of M[c,i] M[c,k] for the occupied frame orbitals i,k (M: frame orbitals in the cluster basis, fragment first)."""
    return M[:nf, :nocc].T @ M[:nf, :nocc]


def c_to_t(t):
    """exponential-form (T) amplitudes from the C amplitudes (intermediate normalization, singles and doubles):
    t2_ij^ab = c2_ij^ab - (t_i^a t_j^b - t_i^b t_j^a) for equal spins, and  c2_ij^ab - t_i^a t_j^b  for opposite spins."""
    a, b = t["t1a"], t["t1b"]
    prod_aa = np.einsum("ia,jb->ijab", a, a) - np.einsum("ib,ja->ijab", a, a)
    prod_bb = np.einsum("ia,jb->ijab", b, b) - np.einsum("ib,ja->ijab", b, b)
    prod_ab = np.einsum("ia,jb->ijab", a, b)
    return dict(
        t1a=a,
        t1b=b,
        t2aa=t["t2aa"] - prod_aa,
        t2bb=t["t2bb"] - prod_bb,
        t2ab=t["t2ab"] - prod_ab,
        cref=t.get("cref", 1.0),
    )


def t_energy(T, blocks):
    """correlation energy <Phi|H exp(T)|Phi> - E_HF of exponential-form amplitudes T1, T2 (any T):  F t1 + 1/4 (t2 + t1^t1) <ij||ab> (+ opposite spin)."""
    Fa, Fb, d_aa, d_bb, d_ab = blocks
    a, b = T["t1a"], T["t1b"]
    prod_aa = np.einsum("ia,jb->ijab", a, a) - np.einsum("ib,ja->ijab", a, a)
    prod_bb = np.einsum("ia,jb->ijab", b, b) - np.einsum("ib,ja->ijab", b, b)
    prod_ab = np.einsum("ia,jb->ijab", a, b)
    return float(
        np.sum(Fa * a)
        + np.sum(Fb * b)
        + 0.25 * np.sum((T["t2aa"] + prod_aa) * d_aa)
        + 0.25 * np.sum((T["t2bb"] + prod_bb) * d_bb)
        + np.sum((T["t2ab"] + prod_ab) * d_ab)
    )


def rdm1_from_amplitudes(t):
    """spin-resolved one-particle density matrices (global orbital basis, occupied first) of |Psi> = |Phi> + C1 + C2 (intermediate normalization, reference coefficient 1),
    normalized by <Psi|Psi> = 1 + sum t1^2 + 1/4 sum t2aa^2 + 1/4 sum t2bb^2 + sum t2ab^2.  Returns (gamma_alpha, gamma_beta, norm2, weights) with the weights of the
    reference, singles and doubles in the normalized state.  Valid for any amplitudes: the result is the 1-RDM of an explicit N-electron wavefunction (N-representable)."""
    a, b, aa, bb, ab = t["t1a"], t["t1b"], t["t2aa"], t["t2bb"], t["t2ab"]
    no_a, nv_a = a.shape
    no_b, nv_b = b.shape
    w1 = float(np.sum(a**2) + np.sum(b**2))
    w2 = float(0.25 * np.sum(aa**2) + 0.25 * np.sum(bb**2) + np.sum(ab**2))
    N = 1.0 + w1 + w2
    # alpha
    goo = -(a @ a.T + 0.5 * np.einsum("ikab,jkab->ij", aa, aa) + np.einsum("ilab,jlab->ij", ab, ab))
    gvv = a.T @ a + 0.5 * np.einsum("ijac,ijbc->ab", aa, aa) + np.einsum("ilad,ilbd->ab", ab, ab)
    gov = a + np.einsum("jb,ijab->ia", a, aa) + np.einsum("lb,ilab->ia", b, ab)
    ga = np.zeros((no_a + nv_a,) * 2)
    ga[:no_a, :no_a] = np.eye(no_a) + goo / N
    ga[no_a:, no_a:] = gvv / N
    ga[:no_a, no_a:] = gov / N
    ga[no_a:, :no_a] = (gov / N).T
    # beta
    goo = -(b @ b.T + 0.5 * np.einsum("jkab,lkab->jl", bb, bb) + np.einsum("ijab,ilab->jl", ab, ab))
    gvv = b.T @ b + 0.5 * np.einsum("ijac,ijbc->ab", bb, bb) + np.einsum("ijab,ijad->bd", ab, ab)
    gov = b + np.einsum("kc,jkbc->jb", b, bb) + np.einsum("ia,ijab->jb", a, ab)
    gb = np.zeros((no_b + nv_b,) * 2)
    gb[:no_b, :no_b] = np.eye(no_b) + goo / N
    gb[no_b:, no_b:] = gvv / N
    gb[:no_b, no_b:] = gov / N
    gb[no_b:, :no_b] = (gov / N).T
    return ga, gb, N, dict(w0=1.0 / N, w1=w1 / N, w2=w2 / N)


def spin_square_from_amplitudes(T, S_ab):
    """<S^2> of the normalized wavefunction |Phi> + C1 + C2 (amplitudes T in intermediate normalization), from its alpha-beta two-particle density:
        <S^2> = Sz (Sz+1) + N_beta - sum_{pqrs} S_ps S_qr <a+_p(alpha) a+_r(beta) a_s(beta) a_q(alpha)>,    S = C_alpha^T C_beta
    (spatial orbitals orthonormal in a common basis).  The two-particle density is that of the UCISD wavefunction with the same amplitudes (pyscf)."""
    from pyscf import gto, scf
    from pyscf.ci import ucisd

    na, nva = T["t1a"].shape
    nb, nvb = T["t1b"].shape
    n = na + nva
    N2 = (
        1.0
        + np.sum(T["t1a"] ** 2)
        + np.sum(T["t1b"] ** 2)
        + 0.25 * np.sum(T["t2aa"] ** 2)
        + 0.25 * np.sum(T["t2bb"] ** 2)
        + np.sum(T["t2ab"] ** 2)
    )
    s = 1.0 / np.sqrt(N2)
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", verbose=0)
    mf = scf.UHF(mol)
    mf.mo_coeff = np.array([np.eye(n)] * 2)
    mf.mo_occ = np.array(
        [np.r_[np.ones(na), np.zeros(n - na)], np.r_[np.ones(nb), np.zeros(n - nb)]]
    )
    ci = ucisd.UCISD(mf)
    vec = ucisd.amplitudes_to_cisdvec(
        s, (T["t1a"] * s, T["t1b"] * s), (T["t2aa"] * s, T["t2ab"] * s, T["t2bb"] * s)
    )
    dm2ab = ci.make_rdm2(vec, (n, n), (na, nb))[1]
    sz = 0.5 * (na - nb)
    return float(sz * (sz + 1) + nb - np.einsum("ps,qr,pqrs->", S_ab, S_ab, dm2ab))
