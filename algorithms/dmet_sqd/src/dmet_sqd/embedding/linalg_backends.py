"""Pluggable dense/sparse linear-algebra backends for the DMET-SQD workflow.

Two operations are routed through here so that HPC solvers can replace the NumPy/SciPy defaults without touching the physics code:

* ``svd``               -- thin SVD of the fragment block of the occupied orbitals (the Schmidt decomposition behind the bath).
* ``lowest_eigenpair``  -- lowest eigenpair of a Hermitian operator given as a matvec (the SQD subspace diagonalisation).

Backends
--------
``numpy`` / ``scipy``   always available (LAPACK ``gesdd``; ARPACK ``eigsh``).
``primme``              lazy import of ``primme`` (BSD-3); ``primme.svds`` / ``primme.eigsh``.  Used by Fulqrum-style subspace
                        projections (PRIMME LOBPCG).  Raises ``BackendUnavailable`` if the package is missing.
``sbd`` / ``fulqrum``   registered names only: the SBD MPI/GPU Davidson and Fulqrum CSR/matrix-free operators are job-level
                        solvers (they take the Hamiltonian and subspace, not a matvec), so they are invoked by the workflow layer;
                        asking for them here raises ``NotImplementedError`` with a pointer instead of silently falling back.

Size guidance (why the SVD default is dense LAPACK): the Schmidt SVD acts on an ``n_frag x n_occ`` matrix, i.e. at most a few thousand
rows even for large clusters, which LAPACK does in well under a second.  The expensive HPC steps are the integral transformation to the
embedding basis and the subspace eigenproblem, so the PRIMME hook matters for ``lowest_eigenpair``; ``svd(..., backend="primme")`` is
provided for matrix-free/very large blocks only.
"""

from __future__ import annotations

import numpy as np


class BackendUnavailable(RuntimeError):
    pass


def _primme():
    try:
        import primme  # noqa: WPS433
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise BackendUnavailable(
            "backend 'primme' requested but the 'primme' package is not installed (pip install primme)"
        ) from exc
    return primme


def svd(a, backend: str = "numpy", k: int | None = None):
    """Thin SVD ``a = u @ diag(s) @ vh`` with ``s`` sorted descending.  ``k`` limits the number of triplets for the PRIMME backend."""
    a = np.asarray(a)
    if backend in ("numpy", "scipy", "auto"):
        return np.linalg.svd(a, full_matrices=False)
    if backend == "primme":
        primme = _primme()
        kmax = min(a.shape)
        kk = kmax if k is None else min(k, kmax)
        if (
            kk >= kmax
        ):  # PRIMME needs k < min(shape): a full decomposition is a dense problem anyway
            return np.linalg.svd(a, full_matrices=False)
        u, s, vh = primme.svds(a, k=kk, which="LM", tol=1e-12)
        order = np.argsort(-s)
        return u[:, order], s[order], vh[order, :]
    if backend in ("sbd", "fulqrum"):
        raise NotImplementedError(
            f"backend '{backend}' is a job-level solver; call it from the workflow layer"
        )
    raise ValueError(f"unknown SVD backend '{backend}'")


def lowest_eigenpair(
    matvec, dim: int, v0=None, tol: float = 1e-9, maxiter: int = 800, backend: str = "scipy"
):
    """Lowest eigenvalue/vector of the Hermitian operator ``x -> matvec(x)`` of size ``dim``."""
    from scipy.sparse.linalg import LinearOperator, eigsh

    op = LinearOperator((dim, dim), matvec=matvec, dtype=np.float64)
    if backend in ("scipy", "numpy", "auto"):
        w, v = eigsh(op, k=1, which="SA", v0=v0, tol=tol, maxiter=maxiter)
        return float(w[0]), v[:, 0]
    if backend == "primme":
        primme = _primme()
        w, v = primme.eigsh(
            op,
            k=1,
            which="SA",
            v0=None if v0 is None else np.asarray(v0).reshape(-1, 1),
            tol=tol,
            maxiter=maxiter,
            method="PRIMME_LOBPCG_OrthoBasis",
        )
        return float(w[0]), v[:, 0]
    if backend in ("sbd", "fulqrum"):
        raise NotImplementedError(
            f"backend '{backend}' is a job-level solver; call it from the workflow layer"
        )
    raise ValueError(f"unknown eigensolver backend '{backend}'")
