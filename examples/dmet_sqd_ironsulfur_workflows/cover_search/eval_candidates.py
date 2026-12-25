"""Assemble the DMET energy at N=113 for every candidate partition (cands_big_bs7.json) from the library; reports error vs the literature reference, the largest embedding and the number of blocks.
usage: eval_candidates.py <lib_dir> <cands.json> <out.json>"""

import glob
import json
import os
import pickle
import sys

import numpy as np

libdir, cand, out = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__))
J = json.load(open(os.path.join(here, "femoco_groups20.json")))
names = J["names"]
sizes = [len(g) for g in J["groups"]]
ecore = float(
    np.load(os.path.join(here, os.environ.get("STATE_FILE", "femoco_state_bs7_235.npz")))["ecore"]
)
EREF = -22140.409107
lib = {}
for f in glob.glob(libdir + "/*.pkl"):
    t = pickle.load(open(f, "rb"))
    lib.setdefault(t["mask"], {})[t["mu"]] = (
        float(np.sum(t["ep"] - 0.5 * t["ec"])),
        float(np.sum(t["npop"])),
        t["n"],
    )
mus = [-0.08, -0.04, 0.0, 0.04, 0.08]
C = json.load(open(cand))
rows = []
for k, plist in C.items():
    for p in plist:
        ms = p["masks"]
        if not all(m in lib and len(lib[m]) == 5 for m in ms):
            rows.append(dict(k=int(k), masks=ms, complete=False))
            continue
        E = np.array([ecore + sum(lib[m][u][0] for m in ms) for u in mus])
        N = np.array([sum(lib[m][u][1] for m in ms) for u in mus])
        e = None
        for i in range(4):
            if (N[i] - 113) * (N[i + 1] - 113) <= 0 and N[i] != N[i + 1]:
                w = (113 - N[i]) / (N[i + 1] - N[i])
                e = float(E[i] + w * (E[i + 1] - E[i]))
                break
        rows.append(
            dict(
                k=int(k),
                masks=ms,
                complete=True,
                bracketed=e is not None,
                err_mha=(e - EREF) * 1e3 if e is not None else None,
                sizes=p["sizes"],
                max_embed=max(lib[m][0.0][2] for m in ms),
                blocks=p["blocks"],
            )
        )
json.dump(rows, open(out, "w"))
ok = [r for r in rows if r.get("bracketed")]
print(
    "candidates %d, complete %d, bracketed %d"
    % (len(rows), sum(r["complete"] for r in rows), len(ok))
)
for k in sorted({r["k"] for r in ok}):
    v = np.array([r["err_mha"] for r in ok if r["k"] == k])
    print(
        "  %d blocks: n=%3d  median %+8.1f  min|err| %7.1f  within 10 mHa: %d  within 1.6: %d  best: %+.1f"
        % (
            k,
            len(v),
            np.median(v),
            abs(v).min(),
            (abs(v) < 10).sum(),
            (abs(v) < 1.6).sum(),
            v[abs(v).argmin()],
        )
    )
