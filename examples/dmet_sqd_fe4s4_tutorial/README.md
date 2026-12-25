# Tutorial: DMET with SQD fragment solvers on [4Fe-4S]

This tutorial runs the complete embedding workflow of the `dmet_sqd` package on the [4Fe-4S] cluster (36 orbitals, 54 electrons, broken-symmetry
state BS1). The Hamiltonian and the spin-resolved UHF determinant are in `data/fe4s4_bs1_uhf.npz` (`h1`, `eri`, `ecore`, `mo_a`, `mo_b`, `e_uhf`, `na`, `nb`).
The reference energy used for the errors is the full-system DMRG energy extrapolated to infinite bond dimension, -327.246726 Ha.

```bash
pip install -e algorithms/dmet_sqd             # from the repository root
pip install -e "algorithms/dmet_sqd[dmrg]"     # for --solver dmrg and --solver sqd
python examples/dmet_sqd_fe4s4_tutorial/run_dmet.py                       # exact fragments, seconds on a laptop
python examples/dmet_sqd_fe4s4_tutorial/run_dmet.py --solver sqd --bond 20 --shots 3000
```

## What happens

1. **Reference.** `dmet.Problem` holds the full Hamiltonian and the occupied alpha and beta orbitals of the broken-symmetry UHF determinant.
   For BS1 the iron d shells have opposite spin on the two sublattices, so the alpha and beta determinants differ and so must the baths.
2. **Fragments and embedding.** The 36 orbitals are grouped into ten atom groups (four Fe d shells of 5 orbitals, four S p triplets, two terminal pairs).
   `dmet.embed(P, fragment)` builds, for each spin, the Schmidt bath of the fragment (the part of the environment that is entangled with it in the
   determinant), freezes the rest of the environment into a core potential, and returns the embedded Hamiltonian `E` (fragment + bath orbitals).
3. **Gates.** `dmet.check_gates` must return values at the 1e-10 Ha level: the embedding reproduces the UHF energy exactly, so any later error comes from the solver
   or from the cut, not from a bug in the embedding.
4. **Fragment solvers.** `--solver fci` diagonalises each embedded problem exactly. `--solver dmrg` uses block2. `--solver sqd` samples bit strings from a DMRG
   wave function (a classical stand-in for the quantum device) and diagonalizes in the subspace they span, with the closure and refinement of
   `dmet_sqd.solvers.compact_sqd`. `solve_sqd_compact` takes any list of alpha and beta bit-string integers, so strings measured on a quantum device can be passed in unchanged
   (`dmet_sqd.solvers.sqd_fragment.PoolSampler` reads stored pools), and for subspaces beyond a few 10^8 determinants, the GPU diagonalizer launched by `dmet_sqd.solvers.sbd_saturation`.
5. **Chemical potential and assembly.** Fragment electron numbers do not add up to 54 at `mu = 0`. Each fragment is solved at two values of `mu`,
   the fragment energies and populations are interpolated linearly to N = 54, and the energy is assembled as
   `E = E_core + sum_x (E_x - 1/2 E_cross,x)`.

## Expected output (`--solver fci`)

```
[1] 36 orbitals, 27+27 electrons, E(UHF) = -327.080917 Ha  (+165.8 mHa vs benchmark)
[2] fragments (orbitals -> embedded orbitals): 5->10, 5->10, 5->10, 5->10, 3->6, 3->6, 3->6, 3->6, 2->4, 2->4
[3] gate G0 (max over fragments) = 2.3e-13 Ha, gate G1 = 1.1e-13 Ha  (both must vanish)
[4] mu = -0.020: N = 53.5452, E_DMET(mu) = -325.183140 Ha
[4] mu = +0.020: N = 54.3665, E_DMET(mu) = -329.315548 Ha
[5] interpolation weight +0.554 ...
    E_DMET = -327.471598 Ha, error against the benchmark = -224.9 mHa (UHF: +165.8 mHa)
```

The error is large on purpose: cutting every iron--sulfur bond into ten small fragments removes the correlation that couples them.
With `--solver sqd` the energy agrees with the exact fragments to a few mHa (here -222.5 mHa), which shows the solver is not the limit.
**The choice of fragments is what decides the accuracy.** Partition `--fragments s1` (Fe2+S1, Fe4+S3, Fe1+S2+T0, Fe3+S4+T3, the partition of the manuscript with an error of
about 1 mHa) has embedded problems of 8 to 16 orbitals; run it with `--solver dmrg` or `--solver sqd` on a workstation or a cluster node, not on a laptop.

## Where to go next

* `algorithms/dmet_sqd/src/dmet_sqd/partition/search.py` searches fragmentations by the mean-field entanglement across the cuts.
* `examples/dmet_sqd_ironsulfur_workflows/` has the scripts of the cluster and hardware runs: fragment libraries and cover search, circuit construction
  and sampling on IBM devices, iterative configuration recovery, and the assembly of the final energies.
