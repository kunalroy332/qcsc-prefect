"""Assemble the [4Fe-4S] P1 DMET-SQD energy from the per-fragment ladders (sat5/*.json + their _D<size>/observables.json):
  E_DMET(level, mu) = E_core + sum_x ( e_x - e_cross,x / 2 )   with the small fragments at their exact (full-space) value and the two 38-qubit fragments at the common subspace level,
  interpolated linearly in N between the two chemical potentials to N = 54;
  extrapolated value: per big fragment and mu, fit  x(D) = x_inf + a D^-p  (3 parameters; falls back to x_inf + a/D if the fit is not monotone) on the largest rungs, then the same assembly.
usage: assemble_dmet_sqd.py [variant p0.0|p0.01] [--last m]"""

import glob
import json
import os
import sys

import numpy as np
from scipy.optimize import curve_fit

D0 = np.load("fe4s4_bsuhf.npz")
ECORE = float(D0["ecore"])
E_REF = -327.246726
variant = sys.argv[1] if len(sys.argv) > 1 else "p0.0"
MUS = (-0.0087, 0.0)
BIG = (3, 12)
SMALL = (272, 32, 64, 640)
LAST = int(sys.argv[sys.argv.index("--last") + 1]) if "--last" in sys.argv else 4


def load_ladder(mask, mu):
    """merge every json of this (fragment, mu, variant) (CPU 'f' and GPU 'g' runs); returns {(ka, kb): dict(x, n, d, e, full)}"""
    pts = {}
    for pre in ("f", "g"):
        base = f"sat5/{pre}{mask}_mu{mu}_{variant}"
        if not os.path.exists(base + ".json"):
            continue
        r = json.load(open(base + ".json"))
        for p in r.get("points", []):
            if p.get("energy") is None:
                continue
            od = f"{base}_D{p['d_actual']}/observables.json"
            if not os.path.exists(od):
                continue
            o = json.load(open(od))
            et = o.get("energy_terms")
            if not et:
                continue
            pts[(p["k_alpha"], p["k_beta"])] = dict(
                x=et["e_x"] - 0.5 * et["e_cross"],
                n=et["n_frag"],
                d=p["d_actual"],
                e=p["energy"],
                full=bool(p.get("exact_full_space")),
                s2=o.get("s2"),
            )
    return pts


def extrap(ds, xs):
    ds, xs = np.asarray(ds, float), np.asarray(xs, float)
    try:
        f = lambda d, x0, a, p: x0 + a * d ** (-p)
        (x0, a, p), _ = curve_fit(
            f,
            ds,
            xs,
            p0=[xs[-1], xs[0] - xs[-1], 0.5],
            bounds=([-np.inf, -np.inf, 0.05], [np.inf, np.inf, 3.0]),
            maxfev=20000,
        )
        return float(x0), float(p)
    except Exception:
        A = np.polyfit(1.0 / ds, xs, 1)
        return float(A[1]), 1.0


lad = {(m, mu): load_ladder(m, mu) for m in BIG + SMALL for mu in MUS}
missing = [(m, mu) for (m, mu), v in lad.items() if not v]
print(
    f"variant {variant}: ladders found for",
    {k: len(v) for k, v in lad.items() if v},
    "; missing:",
    missing,
)
if missing:
    sys.exit()
small = {}
for mu in MUS:
    xs = 0.0
    ns = 0.0
    for m in SMALL:
        full = [v for v in lad[(m, mu)].values() if v["full"]] or [
            max(lad[(m, mu)].values(), key=lambda v: v["d"])
        ]  # the last rung of a small-fragment ladder is the full space by construction
        xs += full[0]["x"]
        ns += full[0]["n"]
    small[mu] = (xs, ns)
levels = sorted(
    set.intersection(*[set(lad[(m, mu)]) for m in BIG for mu in MUS]), key=lambda k: k[0] * k[1]
)
print(
    "\n%-24s %12s %9s %9s %12s"
    % ("level (strings/spin) D", "E_DMET(54) Ha", "err mHa", "dE/step", "N(mu1,mu2)")
)
prev = None
for lv in levels:
    Es, Ns = [], []
    for mu in MUS:
        Es.append(ECORE + small[mu][0] + sum(lad[(m, mu)][lv]["x"] for m in BIG))
        Ns.append(small[mu][1] + sum(lad[(m, mu)][lv]["n"] for m in BIG))
    if not (Ns[0] <= 54 <= Ns[1] or Ns[1] <= 54 <= Ns[0]):
        print("   level", lv, "does not bracket N=54:", Ns)
        continue
    e54 = Es[0] + (Es[1] - Es[0]) * (54 - Ns[0]) / (Ns[1] - Ns[0])
    print(
        "%-24s %12.6f %+9.2f %9s %s"
        % (
            "%d x %d  (D=%.2e)" % (lv[0], lv[1], lad[(BIG[0], MUS[0])][lv]["d"]),
            e54,
            (e54 - E_REF) * 1e3,
            "%+.3f" % ((e54 - prev) * 1e3) if prev is not None else "-",
            "%.3f,%.3f" % tuple(Ns),
        )
    )
    prev = e54
# extrapolated
Es, Ns, info = [], [], []
for mu in MUS:
    x_inf = 0.0
    n_last = small[mu][1]
    for m in BIG:
        pts = sorted(lad[(m, mu)].values(), key=lambda v: v["d"])[-LAST:]
        x0, p = extrap([v["d"] for v in pts], [v["x"] for v in pts])
        x_inf += x0
        n_last += pts[-1]["n"]
        info.append((m, mu, round(p, 2), [v["d"] for v in pts][-1]))
    Es.append(ECORE + small[mu][0] + x_inf)
    Ns.append(n_last)
if Ns[0] <= 54 <= Ns[1]:
    e54 = Es[0] + (Es[1] - Es[0]) * (54 - Ns[0]) / (Ns[1] - Ns[0])
    print(
        "\nEXTRAPOLATED (last %d rungs of each big fragment, x(D)=x_inf+a D^-p): E_DMET(54) = %.6f Ha, error %+.2f mHa vs %.6f ; fitted exponents p: %s"
        % (LAST, e54, (e54 - E_REF) * 1e3, E_REF, [(m, mu, p) for m, mu, p, _ in info])
    )
else:
    print("extrapolated N values do not bracket 54:", Ns)
