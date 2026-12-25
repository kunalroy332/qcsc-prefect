"""Prepare a FeMoco BS-UHF reference for the DMET library: femoco_state_<tag>.npz with h1, eri8, ecore, ordered UHF orbitals (occupied first), energies.
usage: femoco_prepare.py <bs_states/bsn_NNN.npz> <tag>"""

import sys

import numpy as np

s = np.load(sys.argv[1])
d = np.load("../femoco_ham.npz")


def order(mo, occ):
    idx = np.argsort(-(occ > 0.5).astype(int), kind="stable")
    return mo[:, idx]


np.savez(
    f"femoco_state_{sys.argv[2]}.npz",
    h1=d["h1"],
    eri8=d["eri8"],
    ecore=float(d["ecore"]),
    mo_a=order(s["mo_a"], s["occ_a"]),
    mo_b=order(s["mo_b"], s["occ_b"]),
    na=int((s["occ_a"] > 0.5).sum()),
    nb=int((s["occ_b"] > 0.5).sum()),
    e_uhf=float(s["e_uhf"]),
)
print(
    "saved",
    sys.argv[2],
    float(s["e_uhf"]),
    int((s["occ_a"] > 0.5).sum()),
    int((s["occ_b"] > 0.5).sum()),
)
