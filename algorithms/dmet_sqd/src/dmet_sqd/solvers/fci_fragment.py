"""Exact (FCI) solver for an embedded fragment with spin-dependent integrals.

Returns the energy and the spin-resolved reduced density matrices in the convention of ``dmet_sqd.embedding.schmidt``
(``d1 = (gamma_a, gamma_b)``, ``d2 = (Gamma_aa, Gamma_ab, Gamma_bb)``), the same as ``dmet_sqd.solvers.dmrg_fragment.solve_dmrg``.
Practical up to about 16 embedded orbitals.
"""

from __future__ import annotations

from pyscf import fci


def solve_fci(h1, eri, n, nelec, conv_tol=1e-10, max_cycle=300, max_space=16):
    """h1=(ha, hb); eri=(eaa, eab, ebb); nelec=(na, nb). Returns e, (ga, gb), (gaa, gab, gbb)."""
    solver = fci.direct_uhf.FCISolver()
    solver.conv_tol, solver.max_cycle, solver.max_space = conv_tol, max_cycle, max_space
    e, civec = solver.kernel(tuple(h1), tuple(eri), n, tuple(nelec), verbose=0)
    d1, d2 = solver.make_rdm12s(civec, n, tuple(nelec))
    return float(e), tuple(d1), tuple(d2)
