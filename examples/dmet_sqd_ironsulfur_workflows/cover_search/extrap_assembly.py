"""Extrapolate every block of a partition to infinite DMRG bond dimension and assemble the DMET energy with an error bar.
For each block b and chemical potential mu, the fragment term t_b(D) = sum_p (ep - ec/2) and the electron number n_b(D) are fitted against 1/D (linear, from the two largest D) and against 1/D^2 -- the
spread of the two extrapolations and the distance to the last point are the error bar.  The solver energy e_frag(D) is fitted the same way against 1/D.
The assembled error at N = 113 is computed (a) at every D, (b) with the extrapolated terms.  A partition whose extrapolated error stays far from the reference is not accurate; one that moves towards it was under-converged.
usage: extrap_assembly.py <state tag bs7|bs8> <partitions.json: list of dicts with 'masks'> <out.json>     libs read: lib_<tag>_D250, D500, D1000, D2000b (if present)"""

import glob
import json
import os
import pickle
import sys

import numpy as np

tag, pfile, out = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__))
EREF = -22140.409107
mus = [-0.08, -0.04, 0.0, 0.04, 0.08]
ecore = float(
    np.load(
        os.path.join(
            here, {"bs7": "femoco_state_bs7_235.npz", "bs8": "femoco_state_bs8_237.npz"}[tag]
        )
    )["ecore"]
)
Ds = {"D250": 250, "D500": 500, "D1000": 1000, "D2000b": 2000}
LIB = {}
for k in Ds:
    d = os.path.join(here, "lib_%s_%s" % (tag, k))
    if not os.path.isdir(d):
        continue
    lib = {}
    for f in glob.glob(d + "/*.pkl"):
        t = pickle.load(open(f, "rb"))
        lib.setdefault(t["mask"], {})[t["mu"]] = (
            float(np.sum(t["ep"] - 0.5 * t["ec"])),
            float(np.sum(t["npop"])),
        )
    LIB[k] = lib
P = json.load(open(pfile))
P = list(P.values()) if isinstance(P, dict) else P


def vals(m, mu, key):
    """list of (D, term, N) available for this block"""
    return [(Ds[k], *LIB[k][m][mu]) for k in LIB if m in LIB[k] and mu in LIB[k][m]]


def extrap(pts, col):
    """value at 1/D -> 0 from linear fits in 1/D (two largest D) and in 1/D^2 (two largest D); returns (central, half-spread, last)"""
    pts = sorted(pts)
    x = np.array([1.0 / p[0] for p in pts])
    y = np.array([p[col] for p in pts])
    if len(pts) < 2:
        return y[-1], np.nan, y[-1]
    a = y[-1] + (y[-1] - y[-2]) * x[-1] / (x[-2] - x[-1])
    b = y[-1] + (y[-1] - y[-2]) * x[-1] ** 2 / (x[-2] ** 2 - x[-1] ** 2)
    return 0.5 * (a + b), 0.5 * abs(a - b), y[-1]


def interp(E, N):
    for i in range(len(mus) - 1):
        if (N[i] - 113) * (N[i + 1] - 113) <= 0 and N[i] != N[i + 1]:
            w = (113 - N[i]) / (N[i + 1] - N[i])
            return float(E[i] + w * (E[i + 1] - E[i]) - EREF) * 1e3
    return float("nan")


res = []
for p in P:
    ms = p["masks"]
    row = dict(masks=ms, per_D={}, extrap=None)
    ok = all(all(len(vals(m, mu, 0)) > 0 for mu in mus) for m in ms)
    if not ok:
        res.append(row)
        continue
    for k, D in Ds.items():
        if k in LIB and all(m in LIB[k] and len(LIB[k][m]) == 5 for m in ms):
            E = np.array([ecore + sum(LIB[k][m][mu][0] for m in ms) for mu in mus])
            N = np.array([sum(LIB[k][m][mu][1] for m in ms) for mu in mus])
            row["per_D"][D] = interp(E, N)
    Ee = np.zeros(5)
    Ne = np.zeros(5)
    Es = np.zeros(5)
    Ns = np.zeros(5)
    for i, mu in enumerate(mus):
        for m in ms:
            pts = vals(m, mu, 1)
            e, es, _ = extrap(pts, 1)
            n, ns, _ = extrap(pts, 2)
            Ee[i] += e
            Es[i] += es
            Ne[i] += n
            Ns[i] += ns
    row["extrap"] = interp(ecore + Ee, Ne)
    # error bar: assemble with the terms moved by +-spread in the direction that is worst (all blocks together), and with N shifted by +-spread
    lo = interp(ecore + Ee - Es, Ne - Ns)
    hi = interp(ecore + Ee + Es, Ne + Ns)
    row["extrap_range"] = [min(lo, hi), max(lo, hi)]
    res.append(row)
json.dump(res, open(out, "w"))
for r in res:
    if r["extrap"] is None:
        print("masks", r["masks"][:3], "..: incomplete")
        continue
    print(
        "blocks %d  sizes?  per-D error (mHa): %s   extrapolated %+.1f  [%+.1f, %+.1f]"
        % (
            len(r["masks"]),
            {k: round(v, 1) for k, v in r["per_D"].items()},
            r["extrap"],
            *r["extrap_range"],
        )
    )
