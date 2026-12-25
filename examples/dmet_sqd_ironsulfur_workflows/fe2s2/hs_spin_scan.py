"""Fe2S2 high-spin (Sz=4) DMET scan for the Heisenberg/Yamaguchi test: the same partitions as the BS group scan, fragments solved with DMRG (D=BOND, reordered) from the high-spin UHF determinant
fe2s2_hs.npz (both irons up, 19 alpha + 11 beta electrons), five chemical potentials, spin outputs as in group_spin_scan.py. usage: hs_spin_scan.py <task>|count"""

import os
import pickle
import sys
import time

import group_scan as G
import numpy as np
from dmet_sqd.assembly.observables import fragment_spin_terms, local_spin, spin_free_rdms
from dmet_sqd.embedding import pipeline as D
from dmet_sqd.solvers import dmrg_fragment as DF

z = np.load(os.environ.get("HS_NPZ", "fe2s2_hs.npz"))
P = D.Problem(z["h1"], z["eri"], float(z["ecore"]), 30, 8, z["mo_a"], z["mo_b"], float(z["e_uhf"]))
NAMES = (
    [n for n in G.PARTS if n.startswith("grp_")]
    if os.environ.get("HS_ALL")
    else ["grp_Fe1SbT1", "grp_Fe1Fe2T1", "grp_Fe1Fe2", "grp_Fe1Sa"]
)  # HS_ALL=1: all 31 atom-intact partitions
if os.environ.get("HS_ONLY"):
    NAMES = os.environ["HS_ONLY"].split(",")
MUS = (
    tuple(float(x) for x in os.environ["HS_MUS"].split(","))
    if os.environ.get("HS_MUS")
    else (-0.02, -0.007, 0.0, 0.01, 0.02)
)  # the HS chemical potential for N=30 is state dependent: wider grid
TASKS = [(n, k, mu) for n in NAMES for k in (0, 1) for mu in MUS]
if __name__ == "__main__":
    if sys.argv[1] == "count":
        print(len(TASKS))
        sys.exit()
    n, k, mu = TASKS[int(sys.argv[1]) - 1]
    E = D.embed(P, G.PARTS[n][k], 1e-10)
    nf = E["n_frag"]
    frag = list(E["frag"])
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
        reorder=True,
    )
    t = D.fragment_terms(E, d1, d2)
    st = fragment_spin_terms(E, d1, d2)
    g1, Gm = spin_free_rdms(d1, d2)
    pos = {g: i for i, g in enumerate(frag)}
    grp = {
        a: local_spin(g1, Gm, [pos[x] for x in o])
        for a, o in G.GROUPS.items()
        if all(x in pos for x in o)
    }
    gsz = {
        a: 0.5 * float(sum(d1[0][pos[x], pos[x]] - d1[1][pos[x], pos[x]] for x in o))
        for a, o in G.GROUPS.items()
        if all(x in pos for x in o)
    }
    fe12 = (
        local_spin(g1, Gm, [pos[x] for x in G.GROUPS["Fe1"]], [pos[x] for x in G.GROUPS["Fe2"]])
        if ("Fe1" in grp and "Fe2" in grp)
        else None
    )
    t.update(
        name=n,
        k=k,
        mu=mu,
        n=E["n"],
        e_frag=e,
        frag=frag,
        seconds=time.time() - t0,
        spin_terms={a: (b.tolist() if hasattr(b, "tolist") else b) for a, b in st.items()},
        local_s2_fragment=local_spin(g1, Gm, range(nf)),
        local_s2_groups=grp,
        group_sz=gsz,
        s_fe1_fe2=fe12,
        s2_embedding=float(local_spin(g1, Gm, range(E["n"]))),
    )
    out = os.environ.get("HS_OUT", "hs_out")
    os.makedirs(out, exist_ok=True)
    pickle.dump(t, open(f"{out}/{n}_{k}_mu{mu}.pkl", "wb"))
    print(
        f"HS {n} frag{k} mu={mu}: embed {E['n']} E={e:.6f} N_frag={t['n_frag']:.4f} ({t['seconds']:.0f}s)",
        flush=True,
    )
