"""Raw hardware counts -> sector statistics -> configuration recovery -> ranked alpha/beta strings (the ladder's _strings.npz format) + overlap with the DMRG-sampler ranking.
usage: hw_recover.py <rawcounts.npz> <out_strings.npz> [dmrg_strings.npz] [--reset-test <test_counts.npz>]"""

import sys

import numpy as np
from dmet_sqd.solvers.dmrg_sampler import _popcnt, recover_shots

raw = np.load(sys.argv[1])
norb = int(raw["norb"])
na, nb = [int(x) for x in raw["nelec"]]
a_n = np.repeat(raw["alpha"], raw["counts"])
b_n = np.repeat(raw["beta"], raw["counts"])
N = len(a_n)
ina = _popcnt(a_n) == na
inb = _popcnt(b_n) == nb
print(
    "shots %d | alpha in sector %.3f beta %.3f both %.4f (uniform-noise baseline both: %.4f)"
    % (
        N,
        ina.mean(),
        inb.mean(),
        (ina & inb).mean(),
        (np.math.comb(norb, na) / 2**norb) * (np.math.comb(norb, nb) / 2**norb)
        if hasattr(np, "math")
        else float("nan"),
    )
)
a_r, b_r, rep = recover_shots(a_n, b_n, norb, (na, nb), seed=0)
print("recovery:", rep, "| shots after recovery:", len(a_r))
ua, ca = np.unique(a_r, return_counts=True)
ub, cb = np.unique(b_r, return_counts=True)
ra, rb = ua[np.argsort(-ca)], ub[np.argsort(-cb)]
print(
    "unique strings after recovery: alpha %d beta %d (full space %d per spin)"
    % (len(ra), len(rb), __import__("math").comb(norb, na))
)
np.savez(sys.argv[2], e_dmrg=0.0, ranked_alpha=ra, ranked_beta=rb)
if len(sys.argv) > 3 and not sys.argv[3].startswith("--"):
    z = np.load(sys.argv[3])
    da, db = z["ranked_alpha"], z["ranked_beta"]
    from math import comb

    full = comb(norb, na)
    print(
        "overlap of the top-k hardware strings with the top-k DMRG-sampler strings (random baseline k/full):"
    )
    for k in (50, 100, 200, 400, 800, 2000, 5000, 10000):
        if k > min(len(ra), len(da)):
            break
        oa = len(set(ra[:k].tolist()) & set(da[:k].tolist())) / k
        ob = len(set(rb[:k].tolist()) & set(db[:k].tolist())) / k
        print("  k=%5d  alpha %.3f  beta %.3f   (random %.3f)" % (k, oa, ob, k / full))
