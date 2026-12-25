"""Overlapping fragments with democratic orbital weights (Fe2S2, exact fragments).

Fragments may share orbitals. For an orbital p belonging to m_p fragments each fragment x contributes its per-orbital energy e_p^(x) with weight 1/m_p, so the
assembled energy is  E = ecore + sum_x sum_{p in x} (1/m_p) [ e_p^(x) - 1/2 e_cross,p^(x) ].  Orbitals in one fragment have weight 1 (reduces to the standard assembly).
Per-orbital energy:  e_p = sum_q h~_pq gamma_pq + 1/2 sum (pq|rs) Gamma_pqrs [p first]  with the alpha-beta term symmetrised (first index alpha / first index beta).
Fragments here: A = [0..a_end], B = [b_start..19] with a_end >= b_start - 1 (overlap = a_end - b_start + 1 orbitals). The embedding must stay <= 16 orbitals for exact FCI.
usage: overlap_fragments.py [nproc]   (default overlaps 1 and 2 around the contiguous halves)
"""

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
from dmet_sqd.embedding import pipeline as D

Pool = get_context("fork").Pool
base = os.environ.get("FE2S2_DATA", "data/")
meta = np.load(base + "fe2s2_redo_fragment_metadata.npz")
ERI = np.load(base + "fe2s2_full_eri.npy")
P = D.Problem(
    meta["full_system_h1e"],
    ERI,
    float(meta["full_system_ecore"]),
    30,
    0,
    np.load(base + "fe2s2_bsuhf_CORRECT_mo_a.npy"),
    np.load(base + "fe2s2_bsuhf_CORRECT_mo_b.npy"),
    -116.5126916985,
)
E_DMRG = -116.60541706529946


def per_orbital_terms(E, d1, d2):
    """arrays over the fragment orbitals (first n_frag embedding indices): e_p and e_cross_p."""
    (d1a, d1b), (d2aa, d2ab, d2bb) = d1, d2
    nf = E["n_frag"]
    ep = np.zeros(nf)
    ec = np.zeros(nf)
    va, vb = E["h1_a"] - E["h1bare_a"], E["h1_b"] - E["h1bare_b"]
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
    return ep, ec


def job(args):
    name, k, frag, mu = args
    E = D.embed(P, frag, 1e-10)
    if E["n"] > 16:
        return name, k, None
    e, d1, d2, _ = D.solve_fci(E, mu)
    ep, ec = per_orbital_terms(E, d1, d2)
    t = D.fragment_terms(E, d1, d2)  # consistency: sum(ep) must equal e_x
    npop = np.array([d1[0][p, p] + d1[1][p, p] for p in range(E["n_frag"])])
    return (
        name,
        k,
        dict(
            frag=sorted(frag),
            ep=ep,
            ec=ec,
            npop=npop,
            check=float(ep.sum() - t["e_x"]),
            n=E["n"],
            n_frag=float(t["n_frag"]),
        ),
    )


if __name__ == "__main__":
    mu = float(os.environ.get("MU", "-0.007"))
    mi = np.load("fe2s2_true_mi.npy")
    A0, B0 = list(range(10)), list(range(10, 20))
    addA = max(B0, key=lambda j: mi[j, A0].sum())
    addB = max(A0, key=lambda i: mi[i, B0].sum())  # most MI-coupled orbital across the boundary
    rng = np.random.default_rng(3)
    rA, rB = int(rng.choice(B0)), int(rng.choice(A0))
    cfgs = {
        "overlap1": (range(0, 10), range(9, 20)),
        "overlap2": (range(0, 11), range(9, 20)),
        "no_overlap": (range(0, 10), range(10, 20)),
        "mi_overlap2": (A0 + [addA], B0 + [addB]),
        "random_overlap2": (A0 + [rA], B0 + [rB]),
    }
    print(
        "MI-guided additions: A gets",
        addA,
        " B gets",
        addB,
        "; random control: A gets",
        rA,
        " B gets",
        rB,
        flush=True,
    )
    only = os.environ.get("ONLY")
    if only:
        cfgs = {k: v for k, v in cfgs.items() if k in only.split(",")}
    jobs = [(nm, k, sorted(f), mu) for nm, fr in cfgs.items() for k, f in enumerate(fr)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        res = pool.map(job, jobs, chunksize=1)
    out = []
    for nm, fr in cfgs.items():
        parts = [next(t for n_, k, t in res if n_ == nm and k == kk) for kk in (0, 1)]
        if any(t is None for t in parts):
            print(nm, "skipped: embedding > 16 orbitals")
            continue
        mult = np.zeros(20)
        for t in parts:
            mult[t["frag"]] += 1
        assert (mult >= 1).all()
        e = P.ecore + sum(float(np.sum((t["ep"] - 0.5 * t["ec"]) / mult[t["frag"]])) for t in parts)
        n_tot = sum(float(np.sum(t["npop"] / mult[t["frag"]])) for t in parts)
        out.append(
            dict(
                name=nm,
                overlap=int((mult > 1).sum()),
                n_total=n_tot,
                fragments=[t["frag"] for t in parts],
                e_dmet=float(e),
                err_vs_dmrg=float(e - E_DMRG),
                embed=[t["n"] for t in parts],
                checks=[t["check"] for t in parts],
            )
        )
        print(
            f"{nm:11s} overlap {out[-1]['overlap']} orbitals: E_DMET(FCI) = {e:.6f}  vs DMRG {1e3 * (e - E_DMRG):+8.2f} mHa  N={n_tot:.3f} embed {out[-1]['embed']}  sum-check {out[-1]['checks']}",
            flush=True,
        )
    json.dump(
        out, open("overlap_fragments_results%s.json" % os.environ.get("TAG", ""), "w"), indent=1
    )
