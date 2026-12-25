"""Stability of the finalist partitions under the DMRG bond dimension and the reference state.
For each finalist (part/finalists3.json) assemble E(N=113) from lib_<state>_D250 (screen), lib_<state>_D500 and lib_<state>_D1000 and print the error against the reference, the shift D250->D500->D1000,
the largest block-wise change, and the same for BS7-235 against BS8-237. Writes part/fin3_eval.json.   usage: fin3_eval.py"""

import glob
import json
import os
import pickle

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
EREF = -22140.409107
mus = [-0.08, -0.04, 0.0, 0.04, 0.08]
J = json.load(open(os.path.join(here, "femoco_groups20.json")))
names = J["names"]
sizes = [len(g) for g in J["groups"]]
fin = json.load(open(os.path.join(here, "part/finalists3.json")))["candidates"]
ECORE = {
    s: float(np.load(os.path.join(here, f))["ecore"])
    for s, f in (("bs7", "femoco_state_bs7_235.npz"), ("bs8", "femoco_state_bs8_237.npz"))
}


def load(d):
    lib = {}
    for f in glob.glob(os.path.join(here, d, "*.pkl")):
        t = pickle.load(open(f, "rb"))
        lib.setdefault(t["mask"], {})[t["mu"]] = (
            float(np.sum(t["ep"] - 0.5 * t["ec"])),
            float(np.sum(t["npop"])),
        )
    return lib


LIB = {
    (s, t): load("lib_%s_%s" % (s, t)) for s in ("bs7", "bs8") for t in ("D250", "D500", "D1000")
}


def assemble(state, tag, masks):
    lib = LIB[(state, tag)]
    if not all(m in lib and len(lib[m]) == 5 for m in masks):
        return None
    E = np.array([ECORE[state] + sum(lib[m][u][0] for m in masks) for u in mus])
    N = np.array([sum(lib[m][u][1] for m in masks) for u in mus])
    for i in range(4):
        if (N[i] - 113) * (N[i + 1] - 113) <= 0 and N[i] != N[i + 1]:
            w = (113 - N[i]) / (N[i + 1] - N[i])
            return float(E[i] + w * (E[i + 1] - E[i]) - EREF) * 1e3, N.tolist()
    return None


out = []
print(
    "%-4s %-8s %-8s %12s %12s %12s   %s"
    % ("k", "state", "sizes", "D250", "D500", "D1000", "(error vs reference, mHa)")
)
for c in fin:
    row = dict(k=c["k"], sizes=sorted(c["sizes"], reverse=True), masks=c["masks"], err={})
    for s in ("bs7", "bs8"):
        for t in ("D250", "D500", "D1000"):
            r = assemble(s, t, c["masks"])
            row["err"]["%s_%s" % (s, t)] = r[0] if r else None
        e = row["err"]
        print(
            "%-4d %-8s %-8s %12s %12s %12s"
            % (
                c["k"],
                s,
                "/".join(map(str, row["sizes"][:3])) + "..",
                *[
                    "%+.1f" % e["%s_%s" % (s, t)] if e["%s_%s" % (s, t)] is not None else "pending"
                    for t in ("D250", "D500", "D1000")
                ],
            )
        )
    out.append(row)
# block-wise change D250 -> D500 -> D1000 (bs7) for the big blocks
for tag in ("D500", "D1000"):
    ch = []
    for m, v in LIB[("bs7", tag)].items():
        if m in LIB[("bs7", "D250")] and len(v) == 5 and len(LIB[("bs7", "D250")][m]) == 5:
            ch.append(
                (
                    sum(sizes[i] for i in range(20) if m >> i & 1),
                    max(abs(v[u][0] - LIB[("bs7", "D250")][m][u][0]) for u in mus) * 1e3,
                )
            )
    if ch:
        print(
            "block-wise max |dE| between D250 and %s (BS7), by fragment size:" % tag,
            {s: round(max(x for z, x in ch if z == s), 1) for s in sorted({z for z, _ in ch})},
        )
json.dump(out, open(os.path.join(here, "part/fin3_eval.json"), "w"))
