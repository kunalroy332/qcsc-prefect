"""Fe2S2 atom-group partition scan WITH spin observables. Same partitions/fragments as group_scan.py (31 atom-intact + 12 random balanced), DMRG (D=BOND, Fiedler-reordered)
fragments at five chemical potentials; saves per (partition, fragment, mu): DMET energy pieces, per-orbital spin terms, fragment local moment <S_X^2>, local moments of the atom groups
inside the fragment, and <S_Fe1.S_Fe2> when both iron shells are in the fragment. usage: group_spin_scan.py <task 1..N>   (count -> N)"""

import os
import pickle
import sys
import time

import group_scan as G  # PARTS, GROUPS, P (module level only defines; main is guarded)
import numpy as np
from dmet_sqd.assembly.observables import fragment_spin_terms, local_spin, spin_free_rdms
from dmet_sqd.embedding import pipeline as D
from dmet_sqd.solvers import dmrg_fragment as DF

MUS = (-0.02, -0.007, 0.0, 0.01, 0.02)
TASKS = [(n, k, mu) for n in G.PARTS for k in (0, 1) for mu in MUS]
if __name__ == "__main__":
    if sys.argv[1] == "count":
        print(len(TASKS))
        sys.exit()
    n, k, mu = TASKS[int(sys.argv[1]) - 1]
    E = D.embed(G.P, G.PARTS[n][k], 1e-10)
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
        name: local_spin(g1, Gm, [pos[x] for x in orbs])
        for name, orbs in G.GROUPS.items()
        if all(x in pos for x in orbs)
    }
    gsz = {
        name: 0.5 * float(sum(d1[0][pos[x], pos[x]] - d1[1][pos[x], pos[x]] for x in orbs))
        for name, orbs in G.GROUPS.items()
        if all(x in pos for x in orbs)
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
    os.makedirs("spin_out", exist_ok=True)
    pickle.dump(t, open(f"spin_out/{n}_{k}_mu{mu}.pkl", "wb"))
    print(
        f"{n} frag{k} mu={mu}: embed {E['n']} E={e:.6f} N_frag={t['n_frag']:.4f} S2loc={t['local_s2_fragment']:.3f} ({t['seconds']:.0f}s)",
        flush=True,
    )
