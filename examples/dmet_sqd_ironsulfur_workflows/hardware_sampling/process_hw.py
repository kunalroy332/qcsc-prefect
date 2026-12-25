"""Recovery of every production sample + comparison with the DMRG-sampler strings and with a noise-only control. Saves <tag>_strings.npz (ladder format) and prod/ALL_recovery.json."""

import glob
import json
import os
import sys

import numpy as np
from dmet_sqd.solvers.dmrg_sampler import _popcnt, apply_readout_noise, recover_shots

d = sys.argv[1] if len(sys.argv) > 1 else "prod"
out = {}
import re


def rank(a, b):
    ua, ca = np.unique(a, return_counts=True)
    ub, cb = np.unique(b, return_counts=True)
    return ua[np.argsort(-ca)], ub[np.argsort(-cb)]


def cover(r, dref, m=91):
    pos = {int(x): i for i, x in enumerate(r)}
    rk = np.array([pos.get(int(x), 10**9) for x in dref[:m]])
    return [float((rk < k).mean()) for k in (100, 1000, 5000)]


for jf in [f for f in sorted(glob.glob(os.path.join(d, "*_stats.json"))) if "ALL_" not in f]:
    s = json.load(open(jf))
    tag = s["tag"]
    z = np.load(os.path.join(d, tag + "_kept_counts.npz"))
    norb = int(z["norb"])
    na, nb = [int(x) for x in z["nelec"]]
    a = np.repeat(z["alpha"], z["counts"])
    b = np.repeat(z["beta"], z["counts"])
    ar, br, rep = recover_shots(a, b, norb, (na, nb), seed=0)
    ra, rb = rank(ar, br)
    np.savez(os.path.join(d, tag + "_strings.npz"), e_dmrg=0.0, ranked_alpha=ra, ranked_beta=rb)
    from math import comb

    rec = dict(
        tag=tag,
        norb=norb,
        full_per_spin=comb(norb, na),
        in_sector_kept=rep["in_sector"],
        unique_alpha=int(len(ra)),
        unique_beta=int(len(rb)),
        shots_after_recovery=int(len(ar)),
    )
    import re

    key = re.sub(r"_r\d$", "", tag).split("_")
    mask, mu = key[0][1:], key[1][2:]
    ref = "dmrg_ref/g%s_mu%s_p0.0_strings.npz" % (mask, mu)
    if os.path.exists(ref) and norb == 19:
        dm = np.load(ref)
        rec["cover_hw_alpha"] = cover(ra, dm["ranked_alpha"])
        rec["cover_hw_beta"] = cover(rb, dm["ranked_beta"])
        # noise-only control: HF + iid flips tuned to the same in-sector rate
        hfa, hfb = (1 << na) - 1, (1 << nb) - 1
        N = min(len(a), 300000)
        target = rep["in_sector"]
        best = None
        for p in np.linspace(0.05, 0.5, 46):
            ca_, cb_ = apply_readout_noise(
                np.full(2000, hfa, dtype=np.int64),
                np.full(2000, hfb, dtype=np.int64),
                norb,
                p,
                seed=1,
            )
            f = ((_popcnt(ca_) == na) & (_popcnt(cb_) == nb)).mean()
            if best is None or abs(f - target) < abs(best[1] - target):
                best = (p, f)
        na_, nb_ = apply_readout_noise(
            np.full(N, hfa, dtype=np.int64), np.full(N, hfb, dtype=np.int64), norb, best[0], seed=2
        )
        cr_a, cr_b, _ = recover_shots(na_, nb_, norb, (na, nb), seed=0)
        qa, qb = rank(cr_a, cr_b)
        rec["control_flip_p"] = float(best[0])
        rec["control_unique"] = [int(len(qa)), int(len(qb))]
        rec["cover_ctl_alpha"] = cover(qa, dm["ranked_alpha"])
        rec["cover_ctl_beta"] = cover(qb, dm["ranked_beta"])
    out[tag] = rec
    print(
        tag,
        {
            k: (np.round(v, 3).tolist() if isinstance(v, list) else v)
            for k, v in rec.items()
            if k != "tag"
        },
        flush=True,
    )
json.dump(out, open(os.path.join(d, "ALL_recovery.json"), "w"), indent=1)
