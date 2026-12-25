"""Evaluate the grouping study: for every grouping (part/groupings.json) assemble E(N=113) at D250 and D500 (BS7-235), print the error against the reference, the D250->D500 shift, the
block-wise convergence (largest |dE| of any block between the two levels, electron-number change) and the embedded size.  Writes part/grp_eval.json."""

import glob
import json
import os
import pickle

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
EREF = -22140.409107
mus = [-0.08, -0.04, 0.0, 0.04, 0.08]
ecore = float(np.load(os.path.join(here, "femoco_state_bs7_235.npz"))["ecore"])
G = json.load(open(os.path.join(here, "part/groupings.json")))


def load(d):
    lib = {}
    for f in glob.glob(os.path.join(here, d, "*.pkl")):
        t = pickle.load(open(f, "rb"))
        lib.setdefault(t["mask"], {})[t["mu"]] = (
            float(np.sum(t["ep"] - 0.5 * t["ec"])),
            float(np.sum(t["npop"])),
            t["n"],
        )
    return lib


L = {t: load("lib_bs7_" + t) for t in ("D250", "D500", "D1000")}


def asm(tag, ms):
    lib = L[tag]
    if not all(m in lib and len(lib[m]) == 5 for m in ms):
        return None
    E = np.array([ecore + sum(lib[m][u][0] for m in ms) for u in mus])
    N = np.array([sum(lib[m][u][1] for m in ms) for u in mus])
    for i in range(4):
        if (N[i] - 113) * (N[i + 1] - 113) <= 0 and N[i] != N[i + 1]:
            w = (113 - N[i]) / (N[i + 1] - N[i])
            return float(E[i] + w * (E[i + 1] - E[i]) - EREF) * 1e3
    return float("nan")


out = {}
print(
    "%-5s %-14s %9s %9s %9s %8s | max block |dE| 250->500 (mHa) | max block |dN| (e) | cut"
    % ("name", "sizes", "D250", "D500", "D1000", "shift")
)
for k, g in G.items():
    ms = g["masks"]
    e = {t: asm(t, ms) for t in L}
    bl = bn = None
    if all(
        m in L["D250"] and m in L["D500"] and len(L["D250"][m]) == 5 and len(L["D500"][m]) == 5
        for m in ms
    ):
        bl = max(abs(L["D500"][m][u][0] - L["D250"][m][u][0]) for m in ms for u in mus) * 1e3
        bn = max(abs(L["D500"][m][u][1] - L["D250"][m][u][1]) for m in ms for u in mus)
    f = lambda x: "pending" if x is None else "%+.1f" % x
    sh = "" if (e["D250"] is None or e["D500"] is None) else "%+.1f" % (e["D500"] - e["D250"])
    print(
        "%-5s %-14s %9s %9s %9s %8s | %12s | %10s | %.4f"
        % (
            k,
            "/".join(map(str, g["sizes"])),
            f(e["D250"]),
            f(e["D500"]),
            f(e["D1000"]),
            sh,
            "%.0f" % bl if bl is not None else "-",
            "%.3f" % bn if bn is not None else "-",
            g["cut"],
        )
    )
    out[k] = dict(
        err=e,
        block_max_dE_mha=bl,
        block_max_dN=bn,
        sizes=g["sizes"],
        cut=g["cut"],
        blocks=g["blocks"],
    )
json.dump(out, open(os.path.join(here, "part/grp_eval.json"), "w"))
