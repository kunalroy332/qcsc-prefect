"""Atom-group partition scan on Fe2S2. Exchange integrals K_pq=|(pq|qp)| cluster the 20 orbitals into atom-like groups:
  Fe1 d {2..6}, Fe2 d {13..17}, bridging S_b p {7,9,11}, bridging S_a p {8,10,12}, terminal T1 {0,1}, T2 {18,19}.
All 31 two-fragment partitions that keep these groups intact (Fe1 fixed in fragment A), plus 12 random balanced partitions that cut groups (control).
Each fragment solved with DMRG (D=500, spin-dependent embedding) at three chemical potentials so the DMET energy can be interpolated to N=30.
usage: group_scan.py <task 1..N>"""

import os
import pickle
import sys
import time

import numpy as np
from dmet_sqd.embedding import pipeline as D
from dmet_sqd.solvers import dmrg_fragment as DF

base = os.environ.get("FE2S2_DATA", "data/")
meta = np.load(base + "fe2s2_redo_fragment_metadata.npz")
ERI = np.load(base + "fe2s2_full_eri.npy")
P = D.Problem(
    meta["full_system_h1e"],
    ERI,
    float(meta["full_system_ecore"]),
    30,
    0,
    np.load(base + "fe2s2_bsuhf_CORRECT_mo_a.npy"),
    np.load(base + "fe2s2_bsuhf_CORRECT_mo_b.npy"),
    -116.5126916985,
)
GROUPS = {
    "Fe1": [2, 3, 4, 5, 6],
    "Fe2": [13, 14, 15, 16, 17],
    "Sb": [7, 9, 11],
    "Sa": [8, 10, 12],
    "T1": [0, 1],
    "T2": [18, 19],
}
NAMES = list(GROUPS)
PARTS = {}
for mask in range(32):  # Fe1 always in A; bit i set -> group NAMES[i+1] in A
    A = list(GROUPS["Fe1"])
    B = []
    for i, g in enumerate(NAMES[1:]):
        (A if (mask >> i) & 1 else B).extend(GROUPS[g])
    if B:
        PARTS[
            "grp_" + "".join(g for i, g in enumerate(NAMES) if (i == 0 or (mask >> (i - 1)) & 1))
        ] = (sorted(A), sorted(B))
for s in range(12):
    r = np.random.default_rng(500 + s).permutation(20)
    PARTS[f"rand_{s}"] = (sorted(r[:10].tolist()), sorted(r[10:].tolist()))
MUS = (-0.007, 0.0, 0.01)
TASKS = [(n, k, mu) for n in PARTS for k in (0, 1) for mu in MUS]
if __name__ == "__main__":
    if sys.argv[1] == "count":
        print(len(TASKS))
        sys.exit()
    n, k, mu = TASKS[int(sys.argv[1]) - 1]
    E = D.embed(P, PARTS[n][k], 1e-10)
    nf = E["n_frag"]
    h1a, h1b = E["h1_a"].copy(), E["h1_b"].copy()
    h1a[:nf, :nf] -= mu * np.eye(nf)
    h1b[:nf, :nf] -= mu * np.eye(nf)
    t0 = time.time()
    e, d1, d2, _ = DF.solve_dmrg(
        (h1a, h1b),
        (E["eaa"], E["eab"], E["ebb"]),
        E["n"],
        (E["ne_a"], E["ne_b"]),
        bond_dim=int(os.environ.get("BOND", "500")),
    )
    t = D.fragment_terms(E, d1, d2)
    t.update(name=n, k=k, mu=mu, n=E["n"], e_frag=e, frag=PARTS[n][k], seconds=time.time() - t0)
    os.makedirs("grp_out", exist_ok=True)
    pickle.dump(t, open(f"grp_out/{n}_{k}_mu{mu}.pkl", "wb"))
    print(
        f"{n} frag{k} mu={mu}: embed {E['n']} E={e:.6f} N_frag={t['n_frag']:.4f} ({t['seconds']:.0f}s)",
        flush=True,
    )
