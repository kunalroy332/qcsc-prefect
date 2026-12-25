"""Orbital-basis lever on Fe2S2 (exact FCI fragments, two fragments of 10 orbitals, mu=-0.007).
The Schmidt bath depends only on the SUBSPACES span(A), span(B) of the fragment orbitals, so only rotations that mix A and B change the physics.
Bases tried (all orthogonal rotations U of the 20 active orbitals, same for both spins; fragment A = the 10 new orbitals with largest weight on the original block 0-9):
  original          the localised FCIDUMP orbitals (baseline)
  rot_<theta>_<s>   random rotation mixing only A with B, angle scale theta, seed s  (sensitivity to the basis)
  uhf_no_split      natural orbitals of the spin-summed UHF density, split into core-like (n>=1.7) and active groups, each rotated back toward the original local orbitals
  ccsd_no_split     the same with the full-system CCSD density ("split-localised UCCSD natural orbitals" of Zhai et al.)
  ccsd_no_split3    CCSD NOs split into occupied-like (n>=1.9) / active / virtual-like (n<=0.1) groups
Localisation criterion inside a group: maximise sum_k sum_p |R_pk|^4 in the original orbital basis (Jacobi sweeps), i.e. closest to the original local orbitals.
usage: basis_lever.py [nproc]"""

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
from dmet_sqd.embedding import pipeline as D
from scipy.linalg import expm

Pool = get_context("fork").Pool
base = os.environ.get("FE2S2_DATA", "data/")
meta = np.load(base + "fe2s2_redo_fragment_metadata.npz")
ERI = np.load(base + "fe2s2_full_eri.npy")
H1 = np.array(meta["full_system_h1e"])
ECORE = float(meta["full_system_ecore"])
MOA, MOB = (
    np.load(base + "fe2s2_bsuhf_CORRECT_mo_a.npy"),
    np.load(base + "fe2s2_bsuhf_CORRECT_mo_b.npy"),
)
_z = np.load(base + "fe2s2_fullsystem_ccsd_density.npz")
CC = {k: np.array(_z[k]) for k in _z.files}
E_DMRG = -116.60541706529946
N = 20
MU = float(os.environ.get("MU", "-0.007"))
DA, DB = MOA[:, :15] @ MOA[:, :15].T, MOB[:, :15] @ MOB[:, :15].T


def localize_group(V, sweeps=60):
    """rotate the orthonormal columns V (N x m) within their span to maximise sum |V_pk|^4 (Jacobi)."""
    V = V.copy()
    m = V.shape[1]
    for _ in range(sweeps):
        changed = 0.0
        for i in range(m):
            for j in range(i + 1, m):
                a, b = V[:, i], V[:, j]
                # f(theta) = sum (c a + s b)^4 + (-s a + c b)^4 ; maximise via closed form
                A = np.sum(a**4) + np.sum(b**4) - 6 * np.sum(a**2 * b**2)
                B = 4 * np.sum(a**3 * b) - 4 * np.sum(a * b**3)
                theta = 0.25 * np.arctan2(B, -A) if abs(A) + abs(B) > 1e-14 else 0.0
                c, s = np.cos(theta), np.sin(theta)
                new_i, new_j = c * a + s * b, -s * a + c * b
                if np.sum(new_i**4) + np.sum(new_j**4) > np.sum(a**4) + np.sum(b**4) + 1e-14:
                    V[:, i], V[:, j] = new_i, new_j
                    changed = max(changed, abs(theta))
        if changed < 1e-9:
            break
    return V


def natural_split(dm, edges):
    """eigenvectors of the spin-summed density, grouped by occupation edges, each group localised toward the original orbitals."""
    n, v = np.linalg.eigh(dm)
    order = np.argsort(-n)
    n, v = n[order], v[:, order]
    groups, lo = [], 0
    bounds = [np.inf] + list(edges) + [-np.inf]
    for hi, low in zip(bounds[:-1], bounds[1:]):
        idx = [k for k in range(N) if low < n[k] <= hi]
        if idx:
            groups.append(localize_group(v[:, idx]))
    return np.hstack(groups)


def make_U(name):
    if name == "original":
        return np.eye(N)
    if name.startswith("rot_"):
        _, theta, seed = name.split("_")
        rng = np.random.default_rng(int(seed))
        K = np.zeros((N, N))
        K[:10, 10:] = rng.standard_normal((10, 10))
        K = K - K.T
        return expm(float(theta) * K / np.linalg.norm(K) * 3.0)
    if name == "uhf_no_split":
        return natural_split(DA + DB, [1.7])
    if name == "ccsd_no_split":
        return natural_split(CC["dm_a_full"] + CC["dm_b_full"], [1.7])
    if name == "ccsd_no_split3":
        return natural_split(CC["dm_a_full"] + CC["dm_b_full"], [1.9, 0.1])
    raise ValueError(name)


def assign(U):
    """order the columns so the first 10 are fragment A (largest weight on the original block 0-9), keeping them as close as possible to the original order."""
    w = (U[:10, :] ** 2).sum(axis=0)
    a = np.argsort(-w)[:10]
    b = np.setdiff1d(np.arange(N), a)
    ia, ib = (
        a[np.argsort(np.argmax(np.abs(U[:, a]), axis=0))],
        b[np.argsort(np.argmax(np.abs(U[:, b]), axis=0))],
    )
    return U[:, np.concatenate([ia, ib])], float(np.sort(w)[::-1][:10].sum() / 10)


def job(args):
    name, k = args
    U, purity = assign(make_U(name))
    h1 = U.T @ H1 @ U
    eri = np.einsum("pqrs,pi,qj,rk,sl->ijkl", ERI, U, U, U, U, optimize=True)
    P = D.Problem(h1, eri, ECORE, 30, 0, U.T @ MOA, U.T @ MOB, -116.5126916985)
    E = D.embed(P, list(range(10)) if k == 0 else list(range(10, 20)), 1e-10)
    if E["n"] > 16:
        return name, k, None
    e, d1, d2, _ = D.solve_fci(E, MU)
    t = D.fragment_terms(E, d1, d2)
    t.update(n_embed=E["n"], purity=purity)
    return name, k, t, P


NAMES = (
    ["original"]
    + [f"rot_{th}_{s}" for th in (0.1, 0.3) for s in (0, 1)]
    + ["uhf_no_split", "ccsd_no_split", "ccsd_no_split3"]
)
TASKS = [(n_, k) for n_ in NAMES for k in (0, 1)]


def report(res, names):
    out = []
    for n_ in names:
        r = [x for x in res if x[0] == n_]
        if len(r) < 2 or any(x[2] is None for x in r):
            print(n_, "skipped/incomplete")
            continue
        ts = [next(x[2] for x in r if x[1] == kk) for kk in (0, 1)]
        e = r[0][3].ecore + sum(t["e_x"] - 0.5 * t["e_cross"] for t in ts)
        out.append(
            dict(
                basis=n_,
                e_dmet=float(e),
                err_vs_dmrg=float(e - E_DMRG),
                n_total=float(sum(t["n_frag"] for t in ts)),
                n_embed=[t["n_embed"] for t in ts],
                purity=[t["purity"] for t in ts],
            )
        )
        print(
            f"{n_:16s} E_DMET(FCI) = {e:.6f}  vs DMRG {1e3 * (e - E_DMRG):+9.2f} mHa  N={out[-1]['n_total']:.3f}  embed {out[-1]['n_embed']}  fragment purity {np.mean(out[-1]['purity']):.3f}",
            flush=True,
        )
    json.dump(out, open("basis_lever_results.json", "w"), indent=1)


if __name__ == "__main__":
    import pickle

    mode = sys.argv[1] if len(sys.argv) > 1 else "local"
    if mode == "task":  # LSF array element: python basis_lever.py task <index 1..16>
        n_, k = TASKS[int(sys.argv[2]) - 1]
        r = job((n_, k))
        os.makedirs("basis_out", exist_ok=True)
        pickle.dump(r, open(f"basis_out/{n_}_{k}.pkl", "wb"))
        print("done", n_, k, flush=True)
    elif mode == "collect":
        res = [
            pickle.load(open(f"basis_out/{n_}_{k}.pkl", "rb"))
            for n_, k in TASKS
            if os.path.exists(f"basis_out/{n_}_{k}.pkl")
        ]
        report(res, NAMES)
    else:
        with Pool(int(mode) if mode.isdigit() else 6) as pool:
            res = pool.map(job, TASKS, chunksize=1)
        report(res, NAMES)
