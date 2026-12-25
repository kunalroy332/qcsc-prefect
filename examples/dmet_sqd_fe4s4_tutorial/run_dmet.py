"""End-to-end DMET tutorial on the [4Fe-4S] cluster (36 orbitals, 54 electrons, broken-symmetry UHF reference).

Steps (each prints what it does):
  1. load the Hamiltonian and the spin-resolved broken-symmetry UHF determinant
  2. cut the 36 orbitals into fragments (iron d shells, sulfur p triplets, terminal pairs) and build the spin-resolved Schmidt embeddings
  3. validation gates: the embedding must reproduce the UHF energy exactly (G0, G1)
  4. solve every embedded fragment at two chemical potentials mu with the chosen solver (fci | dmrg | sqd)
  5. interpolate the fragment energies linearly in N to the physical electron number and assemble E_DMET

usage:  python run_dmet.py [--solver fci|dmrg|sqd] [--fragments atoms|s1] [--bond 100] [--shots 20000]
With --solver fci and the default 'atoms' fragments (10 fragments of at most 5 orbitals, at most 10 embedded orbitals) everything runs in seconds on a laptop; the error is
large because the cuts pass through the iron-sulfur bonds. Partition 's1' (the one of the paper, error of about 1 mHa) has embedded problems of up to 16 orbitals and needs
--solver dmrg or --solver sqd on a workstation or cluster.
"""

import argparse
import os
import time
import warnings

import numpy as np
from dmet_sqd.embedding import schmidt as dmet

# Apple Accelerate raises spurious floating-point warnings in matrix products whose results are fine (the gates below check them)
warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
# orbital groups of the 36 [4Fe-4S] orbitals: four Fe d shells, four S p triplets, two terminal pairs
GROUPS = [
    [2, 3, 4, 5, 6],
    [7, 8, 9, 10, 11],
    [24, 25, 26, 27, 28],
    [29, 30, 31, 32, 33],
    [12, 13, 16],
    [14, 15, 17],
    [18, 20, 21],
    [19, 22, 23],
    [0, 1],
    [34, 35],
]
NAMES = ["Fe1", "Fe2", "Fe3", "Fe4", "S1", "S2", "S3", "S4", "T0", "T3"]
E_BENCHMARK = -327.246726  # full-system DMRG extrapolated to D -> infinity (BS1), Ha
PARTITIONS = {
    "atoms": [[i] for i in range(10)],  # 10 fragments, each at most 5 orbitals
    "s1": [
        [1, 4],
        [3, 6],
        [0, 5, 8],
        [2, 7, 9],
    ],  # partition s1 of the paper: Fe2+S1, Fe4+S3, Fe1+S2+T0, Fe3+S4+T3 (8 to 16 embedded orbitals)
}


def solver(name, args):
    if name == "fci":
        from dmet_sqd.solvers.fci_fragment import solve_fci

        return lambda E, mu: solve_fci(
            dmet.with_mu(E, mu), (E["eaa"], E["eab"], E["ebb"]), E["n"], (E["ne_a"], E["ne_b"])
        )
    if name == "dmrg":
        from dmet_sqd.solvers.dmrg_fragment import solve_dmrg

        def f(E, mu):
            e, d1, d2, _ = solve_dmrg(
                dmet.with_mu(E, mu),
                (E["eaa"], E["eab"], E["ebb"]),
                E["n"],
                (E["ne_a"], E["ne_b"]),
                bond_dim=args.bond,
                reorder=True,
                n_threads=args.threads,
            )
            return e, d1, d2

        return f
    if name == "sqd":
        from dmet_sqd.solvers.compact_sqd import solve_sqd_compact
        from dmet_sqd.solvers.dmrg_sampler import sample_strings

        def f(E, mu):
            h1 = dmet.with_mu(E, mu)
            s = sample_strings(
                h1,
                (E["eaa"], E["eab"], E["ebb"]),
                E["n"],
                (E["ne_a"], E["ne_b"]),
                bond_dim=args.bond,
                shots=args.shots,
                n_threads=args.threads,
            )
            e, d1, d2, _, _ = solve_sqd_compact(
                E,
                mu,
                np.asarray(s["alpha"], dtype=np.int64),
                np.asarray(s["beta"], dtype=np.int64),
                mode="closure",
                refine_rounds=2,
                log=lambda *a, **k: None,
            )
            return e, d1, d2

        return f
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solver", default="fci", choices=["fci", "dmrg", "sqd"])
    ap.add_argument("--fragments", default="atoms", choices=sorted(PARTITIONS))
    ap.add_argument("--state", default=os.path.join(HERE, "data", "fe4s4_bs1_uhf.npz"))
    ap.add_argument(
        "--mu",
        type=float,
        nargs=2,
        default=[-0.02, 0.02],
        help="two chemical potentials bracketing N=54",
    )
    ap.add_argument("--bond", type=int, default=100)
    ap.add_argument("--shots", type=int, default=20000)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    # 1. Hamiltonian and broken-symmetry UHF determinant
    d = np.load(args.state)
    na, nb = int(d["na"]), int(d["nb"])
    P = dmet.Problem(
        d["h1"],
        d["eri"],
        float(d["ecore"]),
        na + nb,
        na - nb,
        d["mo_a"],
        d["mo_b"],
        float(d["e_uhf"]),
    )
    print(
        f"[1] {P.n} orbitals, {na}+{nb} electrons, E(UHF) = {P.e_uhf:.6f} Ha  ({(P.e_uhf - E_BENCHMARK) * 1e3:+.1f} mHa vs benchmark)"
    )

    # 2. fragments and embeddings
    frags = [sorted(o for g in grp for o in GROUPS[g]) for grp in PARTITIONS[args.fragments]]
    assert sorted(sum(frags, [])) == list(range(P.n))
    t0 = time.time()
    embs = [dmet.embed(P, f) for f in frags]
    print(
        "[2] fragments (orbitals -> embedded orbitals): "
        + ", ".join(f"{len(f)}->{E['n']}" for f, E in zip(frags, embs))
        + f"  ({time.time() - t0:.1f}s)"
    )

    # 3. gates
    gates = dmet.check_gates(P, embs)
    print(
        f"[3] gate G0 (max over fragments) = {max(abs(x) for x in gates['g0']):.1e} Ha, gate G1 = {abs(gates['g1']):.1e} Ha  (both must vanish)"
    )

    # 4. solve every fragment at two mu
    solve = solver(args.solver, args)
    runs = []
    for mu in args.mu:
        t0 = time.time()
        terms = []
        for E in embs:
            e, d1, d2 = solve(E, mu)
            terms.append(dmet.fragment_terms(E, d1, d2))
        n = sum(t["n_frag"] for t in terms)
        runs.append((mu, terms, n))
        print(
            f"[4] mu = {mu:+.3f}: N = {n:.4f}, E_DMET(mu) = {dmet.assemble(P, terms):.6f} Ha  ({time.time() - t0:.0f}s, solver {args.solver})"
        )

    # 5. interpolate linearly in N to the physical electron number
    (m0, t0_, n0), (m1, t1_, n1) = runs
    w = (P.nelec - n0) / (n1 - n0)
    terms = [
        {k: a[k] + w * (b[k] - a[k]) for k in ("e_x", "e_cross", "n_frag")}
        for a, b in zip(t0_, t1_)
    ]
    e = dmet.assemble(P, terms)
    print(
        f"[5] interpolation weight {w:+.3f} (mu = {m0 + w * (m1 - m0):+.4f}; 0 <= w <= 1 means the two mu bracket N = {P.nelec})"
    )
    print(
        f"    E_DMET = {e:.6f} Ha, error against the benchmark = {(e - E_BENCHMARK) * 1e3:+.1f} mHa (UHF: {(P.e_uhf - E_BENCHMARK) * 1e3:+.1f} mHa)"
    )


if __name__ == "__main__":
    main()
