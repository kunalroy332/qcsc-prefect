"""Partition / bath strategy loop on Fe2S2 (20 orbitals): objective = E_DMET with EXACT (FCI) fragments minus DMRG, i.e. everything that is not
the solver. Each strategy is a (partition, bath-tolerance) pair; results are appended to strategy_results.json so the manuscript table is generated
from data. usage: strategy_loop.py [nproc]
Partition strategies (two fragments of 10 orbitals unless stated):
  halves        contiguous [0:10] / [10:20] (baseline)
  uhf_cut       balanced bipartition minimising the cut of w_pq = |gamma^a_pq| + |gamma^b_pq| (UHF density coupling), Kernighan-Lin style swaps
  ccsd_cut      same with the full-system CCSD density
  exch_cut      cut of the exchange coupling K_pq = (pq|qp)
  shift_k       contiguous window starting at orbital k (control: is the contiguous choice special?)
  random_i      random balanced partitions (control)
Bath: mean-field Route-A Schmidt bath, n_tol = 1e-10.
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
N = P.n
dm = np.load(base + "fe2s2_fullsystem_ccsd_density.npz")
Da, Db = P.occ_a @ P.occ_a.T, P.occ_b @ P.occ_b.T


def balanced_cut(W, seed=0, k=10):
    """min-cut balanced bipartition by random start + best-improvement pair swaps."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(20):
        side = np.zeros(N, dtype=bool)
        side[rng.permutation(N)[:k]] = True
        improved = True
        while improved:
            improved = False
            cur = W[np.ix_(side, ~side)].sum()
            bi = None
            for i in np.nonzero(side)[0]:
                for j in np.nonzero(~side)[0]:
                    s2 = side.copy()
                    s2[i], s2[j] = False, True
                    c = W[np.ix_(s2, ~s2)].sum()
                    if c < cur - 1e-12:
                        cur, bi = c, (i, j)
            if bi:
                side[bi[0]], side[bi[1]] = False, True
                improved = True
        c = W[np.ix_(side, ~side)].sum()
        if best is None or c < best[0] - 1e-12:
            best = (c, side.copy())
    return sorted(np.nonzero(best[1])[0].tolist()), sorted(np.nonzero(~best[1])[0].tolist())


def candidates():
    W_uhf = np.abs(Da) + np.abs(Db)
    np.fill_diagonal(W_uhf, 0)
    W_cc = np.abs(dm["dm_a_full"]) + np.abs(dm["dm_b_full"])
    np.fill_diagonal(W_cc, 0)
    K = np.abs(np.einsum("pqqp->pq", ERI))
    np.fill_diagonal(K, 0)
    out = {"halves": ([*range(10)], [*range(10, 20)])}
    out["uhf_cut"] = balanced_cut(W_uhf, 1)
    out["ccsd_cut"] = balanced_cut(W_cc, 2)
    out["exch_cut"] = balanced_cut(K, 3)
    for k in (5, 15):
        idx = [(k + i) % N for i in range(10)]
        out[f"shift_{k}"] = (sorted(idx), sorted(set(range(N)) - set(idx)))
    for i in range(3):
        r = np.random.default_rng(100 + i).permutation(N)
        out[f"random_{i}"] = (sorted(r[:10].tolist()), sorted(r[10:].tolist()))
    return out


def job(args):
    name, k, frag, mu = args
    E = D.embed(P, frag, 1e-10)
    if E["n"] > 16:
        return name, k, None
    t0 = time.time()
    e, d1, d2, _ = D.solve_fci(E, mu)
    t = D.fragment_terms(E, d1, d2)
    t.update(e_fci=e, n_embed=E["n"], seconds=time.time() - t0)
    return name, k, t


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    mu = float(os.environ.get("MU", "-0.007"))
    cands = candidates()
    for n_, (a, b) in cands.items():
        print(n_, a, b, flush=True)
    jobs = [(n_, k, f, mu) for n_, parts in cands.items() for k, f in enumerate(parts)]
    t0 = time.time()
    with Pool(nproc) as pool:
        res = pool.map(job, jobs, chunksize=1)
    by = {}
    for name, k, t in res:
        by.setdefault(name, {})[k] = t
    rows = []
    for name, d in by.items():
        if any(v is None for v in d.values()):
            rows.append(dict(name=name, skipped="embedding > 16 orbitals", partition=cands[name]))
            continue
        terms = [d[0], d[1]]
        e = D.assemble(P, terms)
        rows.append(
            dict(
                name=name,
                partition=cands[name],
                e_dmet=float(e),
                err_vs_dmrg=float(e - E_DMRG),
                n_total=float(sum(t["n_frag"] for t in terms)),
                n_embed=[d[0]["n_embed"], d[1]["n_embed"]],
                mu=mu,
            )
        )
        print(
            f"{name:10s} E_DMET(FCI)={e:.6f}  vs DMRG {1e3 * (e - E_DMRG):+8.2f} mHa  N={rows[-1]['n_total']:.3f}  embed {rows[-1]['n_embed']}",
            flush=True,
        )
    json.dump(rows, open("strategy_results.json", "w"), indent=1)
    print(f"done in {time.time() - t0:.0f}s")
