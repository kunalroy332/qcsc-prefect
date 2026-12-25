"""Fast Eq.18 cover evaluator: per-block per-mu contributions cached (gamma, ek18, e_x, n_frag); per cover only J/K contractions on the summed density.
Same math as cumulant_assemble.py energies() (e18 branch)."""

import json
import os
import sys

import numpy as np
from pyscf import ao2mo

here = os.path.dirname(os.path.abspath(__file__))
EREF = -22140.409107
NEL = 113.0
MUS = [-0.08, -0.04, 0.0, 0.04, 0.08]
Z = np.load(os.environ.get("STATE", os.path.join(here, "femoco_state_bs7_235.npz")))
ecore = float(Z["ecore"])
h1 = Z["h1"]
n = h1.shape[0]
ERI = ao2mo.restore(1, Z["eri8"], n)
Ma, Mb = Z["mo_a"], Z["mo_b"]
na, nb = int(Z["na"]), int(Z["nb"])
occ_a, occ_b = Ma[:, :na], Mb[:, :nb]
Docc = (occ_a @ occ_a.T, occ_b @ occ_b.T)


def _F(d0):
    Jm = np.einsum("pqrs,rs->pq", ERI, d0[0] + d0[1])
    return h1 + Jm - np.einsum("prqs,rs->pq", ERI, d0[0]), h1 + Jm - np.einsum(
        "prqs,rs->pq", ERI, d0[1]
    )


Fa0, Fb0 = _F(Docc)
eHF0 = 0.5 * float(np.sum(Docc[0] * (h1 + Fa0)) + np.sum(Docc[1] * (h1 + Fb0)))
BASE = ecore + eHF0 + float(np.sum(Fa0 * (-Docc[0])) + np.sum(Fb0 * (-Docc[1])))
_cache = {}


def block(path_info, mask, mu):
    key = (mask, mu, path_info["path"])
    if key in _cache:
        return _cache[key]
    if path_info["kind"] == "npz":
        z = np.load(path_info["path"])
        frag = [int(i) for i in z["frag"]]
        nf = int(z["nf"])
        k = int(z["n"])
        ca, cb, eaa, eab, ebb = z["coeffs_a"], z["coeffs_b"], z["eaa"], z["eab"], z["ebb"]
        d1 = (z["d1a"], z["d1b"])
        d2 = (z["d2aa"], z["d2ab"], z["d2bb"])
        n_frag = float(z["n_frag"])
        e_x = float(z["e_x"] - 0.5 * z["e_cross"])
        gmax = float(np.max(np.abs(z["g2"]))) if "g2" in z.files else float("nan")
    else:
        sys.path.insert(0, here)
        import sqd_observables as Q

        d = path_info["path"]
        f = np.load(d + "/frame.npz")
        nn = f["h1a"].shape[0]
        d1, d2 = Q.read_sbd_rdms(d, nn)
        d1, d2 = Q.back_rotate(d1, d2, (f["mo_a"], f["mo_b"]))
        E = Q.embedding_from_frame(f)
        t = Q.fragment_energy_terms(E, d1, d2)
        frag = [int(i) for i in f["frag"]]
        nf = int(f["n_frag"])
        k = f["h1a"].shape[0]
        ca, cb, eaa, eab, ebb = (
            f["coeffs_a"],
            f["coeffs_b"],
            f["emb_eaa"],
            f["emb_eab"],
            f["emb_ebb"],
        )
        n_frag = t["n_frag"]
        e_x = t["e_x"] - 0.5 * t["e_cross"]
        gmax = float("nan")
    s = np.zeros(n)
    s[frag] = 1.0
    W = 0.5 * (s[:, None] + s[None, :])
    gam = []
    for (
        C,
        Dc,
    ) in ((ca, Docc[0]), (cb, Docc[1])):
        pass
    for sp, (C, Dc) in enumerate(((ca, Docc[0]), (cb, Docc[1]))):
        D0 = C.T @ Dc @ C
        core = Dc - C @ D0 @ C.T
        gam.append(W * (C @ d1[sp] @ C.T + core))
    (d1a, d1b), (d2aa, d2ab, d2bb) = d1, d2
    ind = (np.arange(k) < nf).astype(float)
    w4 = 0.25 * (
        ind[:, None, None, None]
        + ind[None, :, None, None]
        + ind[None, None, :, None]
        + ind[None, None, None, :]
    )
    D0a = ca.T @ Docc[0] @ ca
    D0b = cb.T @ Docc[1] @ cb
    dA, dB = d1a - D0a, d1b - D0b
    pr = lambda x, y, same: (
        (np.einsum("pq,rs->pqrs", x, y) - np.einsum("ps,rq->pqrs", x, y))
        if same
        else np.einsum("pq,rs->pqrs", x, y)
    )
    Maa = pr(D0a, D0a, 1) + pr(D0a, dA, 1) + pr(dA, D0a, 1)
    Mbb = pr(D0b, D0b, 1) + pr(D0b, dB, 1) + pr(dB, D0b, 1)
    Mab = pr(D0a, D0b, 0) + pr(D0a, dB, 0) + pr(dA, D0b, 0)
    ek = 0.5 * float(
        np.einsum("pqrs,pqrs->", eaa, w4 * (d2aa - Maa))
        + 2.0 * np.einsum("pqrs,pqrs->", eab, w4 * (d2ab - Mab))
        + np.einsum("pqrs,pqrs->", ebb, w4 * (d2bb - Mbb))
    )
    r = dict(ga=gam[0], gb=gam[1], ek=ek, n_frag=n_frag, e_x=e_x, nfrag_orb=len(frag), gmax=gmax)
    _cache[key] = r
    return r


def interp(mus, E, N):
    for i in range(len(mus) - 1):
        if (N[i] - NEL) * (N[i + 1] - NEL) <= 0 and N[i] != N[i + 1]:
            w = (NEL - N[i]) / (N[i + 1] - N[i])
            return (E[i] + w * (E[i + 1] - E[i]) - EREF) * 1e3
    return None


def e18_at(masks, mu, INDEX):
    bl = [block(INDEX[str(m)][str(mu)], m, mu) for m in masks]
    ga = sum(b["ga"] for b in bl)
    gb = sum(b["gb"] for b in bl)
    # exchange only needed for e18 via Fa0 (precomputed) -> e18 = BASE + sum Fa0.ga + Fb0.gb + ek; (no ERI contraction needed per cover)
    e18 = BASE + float(np.sum(Fa0 * ga) + np.sum(Fb0 * gb)) + sum(b["ek"] for b in bl)
    return e18, sum(b["n_frag"] for b in bl), sum(b["e_x"] for b in bl)


def score(masks, INDEX, mus=MUS):
    E, N = [], []
    for mu in mus:
        e, nt, _ = e18_at(masks, mu, INDEX)
        E.append(e)
        N.append(nt)
    return dict(
        err18=interp(mus, E, N),
        E18=[(x - EREF) * 1e3 for x in E],
        N=N,
        spread18=(max(E) - min(E)) * 1e3,
    )
