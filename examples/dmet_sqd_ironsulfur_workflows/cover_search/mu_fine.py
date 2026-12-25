"""Fine-mu scan from the stored five-point data (no new solves): for the top covers, fit N(mu) and the assembled error E(mu) locally (3-point quadratic and 5-point quartic),
find mu* with N(mu*) = 113, and print N, error and local slopes on a 0.001 grid around mu*.  usage: mu_fine.py <cum json with mus,N,E_cum18,E_cum> [cover name]"""

import json
import sys

import numpy as np

R = json.load(open(sys.argv[1]))
want = sys.argv[2] if len(sys.argv) > 2 else None


def root(p, target):
    r = np.roots(np.polyadd(p, [-target]))
    r = r[np.isreal(r)].real
    r = r[(r > -0.04) & (r < 0.08)]
    return float(r[np.argmin(abs(r - 0.008))]) if len(r) else None


for c in R:
    if want and c["name"] != want:
        continue
    if "E_cum18" not in c:
        continue
    mu = np.array(c["mus"])
    N = np.array(c["N"])
    out = {}
    for lab, sel, deg in (("3pt quad", [1, 2, 3], 2), ("5pt quartic", [0, 1, 2, 3, 4], 4)):
        pn = np.polyfit(mu[sel], N[sel], deg)
        m = root(pn, 113.0)
        e18 = np.polyval(np.polyfit(mu[sel], np.array(c["E_cum18"])[sel], deg), m)
        e13 = np.polyval(np.polyfit(mu[sel], np.array(c["E_cum"])[sel], deg), m)
        out[lab] = (m, e18, e13, pn)
    print("cover %s  masks %s" % (c["name"], c["masks"]))
    for lab, (m, e18, e13, pn) in out.items():
        print(
            "  %-12s mu* = %+.5f   Eq18 error at N=113: %+7.2f mHa   Eq13: %+7.2f mHa"
            % (lab, m, e18, e13)
        )
    m0, _, _, pn = out["3pt quad"]
    pe = np.polyfit(mu[[1, 2, 3]], np.array(c["E_cum18"])[[1, 2, 3]], 2)
    print(
        "  dN/dmu at mu*: %.2f e per unit mu  -> 0.001 in mu = %.3f e;  dE18/dmu: %.0f mHa per unit mu -> 0.001 in mu = %.2f mHa (at fixed mu)"
        % (
            np.polyval(np.polyder(pn), m0),
            0.001 * np.polyval(np.polyder(pn), m0),
            np.polyval(np.polyder(pe), m0),
            0.001 * np.polyval(np.polyder(pe), m0),
        )
    )
    print("   mu      N(mu)    Eq18(mu) error [fixed mu]")
    for x in np.arange(round(m0, 3) - 0.004, round(m0, 3) + 0.0051, 0.001):
        print("  %+.3f  %8.4f  %+8.2f" % (x, np.polyval(pn, x), np.polyval(pe, x)))
    if want:
        break
