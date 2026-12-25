# DMET-SQD workflows for iron--sulfur clusters

Scripts of the calculations behind the manuscript on DMET with sample-based quantum diagonalization for broken-symmetry Fe--S clusters. They are
provided as a record of how the runs were set up and are **not** a turn-key pipeline: most of them need a cluster (LSF or Slurm with GPU nodes), a
build of the selected-basis diagonalizer (SBD) and, for `hardware_sampling/`, access to an IBM quantum backend. File locations are read from
environment variables (`DMET_SQD_DATA`, `FE2S2_DATA`, `RDMLIB`, `PROOT`, `SBD_DIAG`, `QISKIT_IBM_INSTANCE`) and no credentials are stored here.
The library they import is `algorithms/dmet_sqd`; the self-contained example to start from is `examples/dmet_sqd_fe4s4_tutorial`.

| directory | content |
|---|---|
| `fe2s2/` | [2Fe-2S] validation: overlap and augmented-bath studies, strategy loop, correlation-potential DMET |
| `fe4s4/` | [4Fe-4S] fragment library (all groupings of the ten atom groups with at most 12 orbitals at five chemical potentials), assembly, cumulant assembly, SBD saturation study |
| `cover_search/` | FeMoCo (CAS(113e,76o)): orbital groups, enumeration and evaluation of covers (overlapping fragmentations), mu interpolation, cumulant assembly |
| `hardware_sampling/` | LUCJ circuit construction and transpilation, job submission and retrieval, bit-string frames, iterative configuration recovery with the SBD solver, observables |

The numerical results of the manuscript can be regenerated from the stored fragment energies; the raw measurement outcomes are not distributed here.
