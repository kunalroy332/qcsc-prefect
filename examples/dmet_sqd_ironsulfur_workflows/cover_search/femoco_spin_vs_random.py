"""Evaluate the spin-aligned candidate partitions (cands_spin078.json) from the DMRG fragment library and compare them with random partitions at equal fragment count.
usage: femoco_spin_vs_random.py <libdir> <cands.json> <random_all.npz> <out_prefix>"""

import glob
import json
import os
import pickle
import sys

import numpy as np

libdir, candf, randf, outp = sys.argv[1:5]
J = json.load(open("femoco_groups20.json"))
NG = len(J["names"])
sizes = [len(g) for g in J["groups"]]
ECORE = float(np.load("femoco_state_bsn078.npz")["ecore"])
E_REF = -22140.409107
NEL = 113.0
lib = {}
for f in glob.glob(libdir + "/*.pkl"):
    t = pickle.load(open(f, "rb"))
    lib.setdefault(t["mask"], {})[t["mu"]] = (
        float(np.sum(t["ep"] - 0.5 * t["ec"])),
        float(np.sum(t["npop"])),
        t["n"],
    )
MUS = sorted({mu for v in lib.values() for mu in v})
ok = {m for m, v in lib.items() if len(v) == len(MUS)}
EV = {m: np.array([lib[m][mu][0] for mu in MUS]) for m in ok}
NV = {m: np.array([lib[m][mu][1] for mu in MUS]) for m in ok}


def evaluate(part):
    e = ECORE + sum(EV[m] for m in part)
    n = sum(NV[m] for m in part)
    for k in range(len(MUS) - 1):
        if (n[k] - NEL) * (n[k + 1] - NEL) <= 0 and n[k] != n[k + 1]:
            w = (NEL - n[k]) / (n[k + 1] - n[k])
            return float(e[k] + w * (e[k + 1] - e[k]) - E_REF) * 1e3
    return None


C = json.load(open(candf))
rows = []
for k, lst in C.items():
    for c in lst:
        if all(m in ok for m in c["masks"]):
            err = evaluate(c["masks"])
            rows.append(
                dict(
                    k=int(k),
                    n_blocks=len(c["masks"]),
                    err=err,
                    max_frag=max(c["sizes"]),
                    bracketed=err is not None,
                )
            )
        else:
            rows.append(
                dict(
                    k=int(k),
                    n_blocks=len(c["masks"]),
                    err=None,
                    max_frag=max(c["sizes"]),
                    bracketed=False,
                    missing=True,
                )
            )
json.dump(rows, open(outp + "_spin_candidates.json", "w"), indent=0)
print(
    "candidates:",
    len(rows),
    "evaluated",
    sum(r["err"] is not None for r in rows),
    "missing blocks",
    sum(r.get("missing", False) for r in rows),
    "unbracketed",
    sum((not r.get("missing", False)) and r["err"] is None for r in rows),
)
for k in sorted({r["k"] for r in rows}):
    e = [r["err"] for r in rows if r["k"] == k and r["err"] is not None]
    print(
        "  k=%2d: %2d evaluated, median %+8.1f, range [%+8.1f, %+8.1f] mHa; max fragment %s"
        % (
            k,
            len(e),
            np.median(e) if e else np.nan,
            min(e) if e else np.nan,
            max(e) if e else np.nan,
            sorted({r["max_frag"] for r in rows if r["k"] == k}),
        )
    )
