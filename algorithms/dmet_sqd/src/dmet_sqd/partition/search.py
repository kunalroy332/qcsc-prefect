"""Search fragmentations that minimise the mean-field Schmidt entanglement across all cuts,
  cost = sum over fragments and spins of sum_i n_i (1 - n_i)   (n_i = lambda_i^2, SVD of the fragment rows of the occupied block),
with a hard cap on the embedded dimension (fragment + bath) so each fragment stays solvable by UCCSD.
usage: python -m dmet_sqd.partition.search <out.json> [nproc]
environment: UHF_FILE (npz with mo_a, mo_b, occ_a, occ_b), GROUPS_CSV (columns group, display_index), DMAX, KS, SMAX"""

import csv
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

u = np.load(os.environ["UHF_FILE"])
OCC_A, OCC_B = u["mo_a"][:, u["occ_a"] > 0.5], u["mo_b"][:, u["occ_b"] > 0.5]
N = OCC_A.shape[0]
DMAX = int(os.environ.get("DMAX", "30"))


def frag_cost(frag):
    f = sorted(frag)
    tot = 0.0
    nb = []
    for occ in (OCC_A, OCC_B):
        lam = np.linalg.svd(occ[f, :], compute_uv=False)
        n = lam**2
        m = (n > 1e-10) & (n < 1 - 1e-10)
        tot += float(np.sum(n[m] * (1 - n[m])))
        nb.append(int(m.sum()))
    dim = len(f) + max(nb)
    return tot, dim


def total_cost(parts):
    c = 0.0
    dims = []
    for p in parts:
        t, d = frag_cost(p)
        c += t + 5.0 * max(0, d - DMAX)
        dims.append(d)
    return c, dims


def anneal(args):
    k, seed, smin, smax, steps = args
    rng = np.random.default_rng(seed)
    order = rng.permutation(N)
    parts = [list(order[i::k]) for i in range(k)]
    cache = [frag_cost(p) for p in parts]

    def cst(t_d):
        return t_d[0] + 5.0 * max(0, t_d[1] - DMAX)

    cur = sum(cst(c) for c in cache)
    best = (cur, [list(p) for p in parts])
    for s in range(steps):
        T = 2.0 * (0.003 / 2.0) ** (s / steps)
        i = int(rng.integers(k))
        if rng.random() < 0.5 and len(parts[i]) > smin:  # move one orbital
            j = int(rng.integers(k))
            if j == i or len(parts[j]) >= smax:
                continue
            o = parts[i][int(rng.integers(len(parts[i])))]
            ni, nj = [x for x in parts[i] if x != o], parts[j] + [o]
        else:  # swap two orbitals
            j = int(rng.integers(k))
            if j == i:
                continue
            a, b = (
                parts[i][int(rng.integers(len(parts[i])))],
                parts[j][int(rng.integers(len(parts[j])))],
            )
            ni, nj = [x for x in parts[i] if x != a] + [b], [x for x in parts[j] if x != b] + [a]
        ci, cj = frag_cost(ni), frag_cost(nj)
        new = cur - cst(cache[i]) - cst(cache[j]) + cst(ci) + cst(cj)
        if new < cur or rng.random() < np.exp(-(new - cur) / T):
            parts[i], parts[j], cache[i], cache[j], cur = ni, nj, ci, cj, new
            if cur < best[0]:
                best = (cur, [sorted(int(x) for x in p) for p in parts])
    c, dims = total_cost(best[1])
    return dict(k=k, seed=seed, cost=c, dims=dims, parts=best[1])


if __name__ == "__main__":
    out = sys.argv[1]
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    t0 = time.time()
    cands = []
    rows = list(csv.DictReader(open(os.environ["GROUPS_CSV"])))
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(int(r["display_index"]))
    gp = [sorted(v) for v in groups.values()]
    c, d = total_cost(gp)
    cands.append(dict(name="chemical_groups", k=len(gp), cost=c, dims=d, parts=gp))
    chain = [list(range(i, min(i + 10, N))) for i in range(0, N, 10)]
    c, d = total_cost(chain)
    cands.append(dict(name="chain_blocks_of_10", k=len(chain), cost=c, dims=d, parts=chain))
    KS = [int(x) for x in os.environ.get("KS", "4,5,6,8,10,12").split(",")]
    SMAX = int(os.environ.get("SMAX", "0"))
    jobs = [(k, s, max(3, N // k - 4), SMAX or N // k + 5, 40000) for k in KS for s in range(8)]
    with get_context("fork").Pool(nproc) as pool:
        res = pool.map(anneal, jobs)
    for k in KS:
        r = min([x for x in res if x["k"] == k], key=lambda x: x["cost"])
        r["name"] = f"anneal_k{k}"
        cands.append(r)
    for c in cands:
        print(
            f"{c['name']:22s} k={c['k']:2d} cost={c['cost']:8.3f} max_dim={max(c['dims'])} sizes={sorted(len(p) for p in c['parts'])}"
        )
    json.dump(cands, open(out, "w"))
    for c in cands:
        json.dump(c["parts"], open(out.replace(".json", f"_{c['name']}.json"), "w"))
    print(f"done in {time.time() - t0:.0f}s")
