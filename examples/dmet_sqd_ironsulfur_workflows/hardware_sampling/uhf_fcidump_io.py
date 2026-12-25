"""Read a UHF FCIDUMP written by block_recovery.uhf_fcidump_lines (interleaved spin orbitals: alpha = 2p+1, beta = 2p+2) back into arrays, and rotate it to another orbital frame.
h1a, h1b, eaa, eab, ebb in chemist notation (pq|rs) with the full permutation symmetry restored; eab[p,q,r,s] = (p_a q_a | r_b s_b)."""

import numpy as np


def read_uhf_fcidump(path):
    lines = open(path).read().split("\n")
    hdr = " ".join(lines[:4])
    n = int(hdr.split("NORB=")[1].split(",")[0])
    nelec = int(hdr.split("NELEC=")[1].split(",")[0])
    ms2 = int(hdr.split("MS2=")[1].split(",")[0])
    h1 = [np.zeros((n, n)), np.zeros((n, n))]
    g = {k: np.zeros((n,) * 4) for k in ("aa", "ab", "bb")}
    ecore = 0.0
    for ln in lines[4:]:
        if not ln.strip():
            continue
        v, i, j, k, l = ln.split()
        v = float(v)
        i, j, k, l = int(i), int(j), int(k), int(l)
        if (i, j, k, l) == (0, 0, 0, 0):
            ecore = v
            continue
        pi, pj, bi, bj = (i - 1) // 2, (j - 1) // 2, (i - 1) % 2, (j - 1) % 2
        if k == 0 and l == 0:
            h1[bi][pi, pj] = v
            h1[bi][pj, pi] = v
            continue
        pk, pl, bk = (k - 1) // 2, (l - 1) // 2, (k - 1) % 2
        key = {(0, 0): "aa", (0, 1): "ab", (1, 1): "bb"}[(bi, bk)]
        for a, b in ((pi, pj), (pj, pi)):
            for c, d in ((pk, pl), (pl, pk)):
                g[key][a, b, c, d] = v
                if key != "ab":
                    g[key][c, d, a, b] = v
    na = (nelec + ms2) // 2
    return dict(
        norb=n,
        nelec=(na, nelec - na),
        ecore=ecore,
        h1a=h1[0],
        h1b=h1[1],
        eaa=g["aa"],
        eab=g["ab"],
        ebb=g["bb"],
    )


def rotate(H, Ua, Ub):
    """express the Hamiltonian in the orbitals  phi'_q = sum_p U[p,q] phi_p  (columns of Ua / Ub orthonormal)"""
    t = lambda g, A, B, C, D: np.einsum("pqrs,pi,qj,rk,sl->ijkl", g, A, B, C, D, optimize=True)
    return dict(
        H,
        h1a=Ua.T @ H["h1a"] @ Ua,
        h1b=Ub.T @ H["h1b"] @ Ub,
        eaa=t(H["eaa"], Ua, Ua, Ua, Ua),
        eab=t(H["eab"], Ua, Ua, Ub, Ub),
        ebb=t(H["ebb"], Ub, Ub, Ub, Ub),
    )


def determinant_energy(H, occ_a, occ_b):
    ia, ib = list(occ_a), list(occ_b)
    e = sum(H["h1a"][i, i] for i in ia) + sum(H["h1b"][i, i] for i in ib)
    e += 0.5 * sum(H["eaa"][i, i, j, j] - H["eaa"][i, j, j, i] for i in ia for j in ia) + 0.5 * sum(
        H["ebb"][i, i, j, j] - H["ebb"][i, j, j, i] for i in ib for j in ib
    )
    e += sum(H["eab"][i, i, j, j] for i in ia for j in ib)
    return float(e) + H["ecore"]
