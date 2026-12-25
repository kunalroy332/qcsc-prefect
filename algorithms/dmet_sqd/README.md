# dmet_sqd

Density matrix embedding theory (DMET) with spin-resolved Schmidt baths from a broken-symmetry UHF determinant and with exact (FCI), DMRG or
sample-based quantum diagonalization (SQD) fragment solvers. It was developed for broken-symmetry iron--sulfur clusters
([2Fe-2S], [4Fe-4S] and the nitrogenase iron--molybdenum cofactor, CAS(113e,76o)), but nothing in the library is specific to them: it takes an
orthonormal-orbital Hamiltonian (`h1`, `eri`, `ecore`), a UHF determinant and a list of orbital fragments.

A step-by-step tutorial on [4Fe-4S] is in [`examples/dmet_sqd_fe4s4_tutorial`](../../examples/dmet_sqd_fe4s4_tutorial), the scripts that were
used for the cluster and hardware runs are in [`examples/dmet_sqd_ironsulfur_workflows`](../../examples/dmet_sqd_ironsulfur_workflows).

## Layout

```
src/dmet_sqd/
  embedding/    schmidt.py            spin-resolved Schmidt embedding, frozen-core potential, mu shift, fragment energies, assembly
                                      (democratic and overlapping/cumulant weights), validation gates G0/G1/G2
                linalg_backends.py    SVD backends
                pipeline.py, mean_field_bath.py, embedded_hamiltonian.py, chemical_potential.py, lifting.py
                                      one-shot DMET for the UCCSD/FCI validation runs on small clusters
  solvers/      fci_fragment.py       exact solver (pyscf), spin-dependent integrals, same RDM conventions as the others
                dmrg_fragment.py      DMRG solver (block2) with spin-resolved RDMs
                dmrg_sampler.py       classical bit-string sampler from a DMRG wave function (stand-in for a quantum device)
                sqd_fragment.py       SQD with configuration recovery; LUCJ/ffsim samplers or stored hardware samples
                sqd_recovery.py, sqd_schedule.py, compact_sqd.py
                                      configuration recovery, subspace schedule, memory-compact subspace diagonalization and RDMs
                sbd_saturation.py, job_helpers.py
                                      input writing and launching of the selected-basis diagonalizer (SBD) on GPU nodes
  assembly/     observables.py        spin-resolved assembly and observables from the stored RDMs
                cumulant.py           cumulant-based energy assembly
                linear_functional.py  wave-function-based (N-representable) energy functional and global wave function
                spin_projection.py    Heisenberg/Yamaguchi analysis of broken-symmetry states
  partition/    search.py             search of fragmentations that minimise the mean-field entanglement across the cuts
tests/                                  N2 reference test of the linear functional, regression frame, spin projection
```

## Install and test

```bash
pip install -e "algorithms/dmet_sqd[test]"      # numpy, scipy, pyscf
pip install -e "algorithms/dmet_sqd[dmrg,sqd]"  # optional: block2 (DMRG solver and sampler), ffsim and qiskit-addon-sqd (SQD with circuits)
pytest algorithms/dmet_sqd/tests
```

## Conventions

* Orthonormal real orbitals, chemist integrals `(pq|rs)`; `Problem.eri` is dense or Cholesky.
* Each fragment gets an alpha and a beta bath from the alpha and beta occupied orbitals of the global determinant; embedded dimensions that differ
  are padded with decoupled dummy orbitals.
* Solvers return `(e, (gamma_a, gamma_b), (Gamma_aa, Gamma_ab, Gamma_bb))` with `Gamma[p,q,r,s] = <a+_p a+_r a_s a_q>`.
* The chemical potential `mu` acts as `-mu` on the fragment diagonal; energies at two values of `mu` are interpolated linearly in the electron number.
* `check_gates` verifies that the embedding is exact at mean-field level (G0, G1) before any correlated solver is run; `g2_residual` checks that
  the energy rebuilt from a solver's RDMs equals the solver energy.

The method and its benchmarks are described in the accompanying manuscript (Kumar, Motta, Shirakawa, Yunoki, Kobayashi, Horii, in preparation).
