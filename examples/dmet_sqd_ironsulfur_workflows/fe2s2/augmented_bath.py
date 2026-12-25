"""Mean-field Schmidt bath ENLARGED by k extra environment orbitals chosen from the correlated (CCSD) density.
The embedding space is frag + Schmidt bath + k extra modes, where the extra modes are individual eigenvectors of the environment density block of the
global UHF determinant that are exactly core (n=1) or virtual (n=0) -- so the reference stays an integer-occupation determinant, the core treatment stays
exact, and gates G0/G1 still hold; a core mode moved into the active space adds one electron to that spin.  Modes are ranked by the norm of their coupling to
the embedding space in the CCSD 1-RDM:  s_j = || W^T gamma_cc v_j ||.
usage: augmented_bath.py [nproc]   (env KEXTRA=1, MU=-0.007)"""

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
from dmet_sqd.embedding import pipeline as D
from dmet_sqd.embedding.embedded_hamiltonian import core_potential_from_density

Pool = get_context("fork").Pool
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
E_DMRG = -116.60541706529946
_z = np.load(base + "fe2s2_fullsystem_ccsd_density.npz")
CC = {k: np.array(_z[k]) for k in _z.files}
N = P.n


def embed_aug(frag, k, pick="best", seed=0, tol=1e-10, ctype="any"):
    frag = sorted(frag)
    env = [i for i in range(N) if i not in set(frag)]
    ws, cores, info = [], [], []
    for occ, g in ((P.occ_a, CC["dm_a_full"]), (P.occ_b, CC["dm_b_full"])):
        c_env = occ[env, :]
        nv, u = np.linalg.eigh(c_env @ c_env.T)
        is_core, is_virt = nv > 1 - tol, nv < tol
        bath = ~is_core & ~is_virt
        w0 = np.zeros((N, len(frag) + bath.sum()))
        for c, i in enumerate(frag):
            w0[i, c] = 1.0
        w0[np.ix_(env, np.arange(len(frag), w0.shape[1]))] = u[:, bath]
        cand = np.nonzero({"any": is_core | is_virt, "virt": is_virt, "core": is_core}[ctype])[0]
        vfull = np.zeros((N, len(cand)))
        vfull[env, :] = u[:, cand]
        s = np.linalg.norm(w0.T @ g @ vfull, axis=0)
        order = (
            np.argsort(-s)
            if pick == "best"
            else (
                np.argsort(s)
                if pick == "worst"
                else np.random.default_rng(seed).permutation(len(cand))
            )
        )
        chosen = cand[order[:k]]
        extra = np.zeros((N, k))
        extra[env, :] = u[:, chosen]
        w = np.hstack([w0, extra])
        core_idx = np.setdiff1d(np.nonzero(is_core)[0], chosen)
        core_full = np.zeros((N, len(core_idx)))
        core_full[env, :] = u[:, core_idx]
        ws.append(w)
        cores.append(core_full)
        info.append(
            dict(s_chosen=[float(x) for x in s[order[:k]]], chosen_core=int(is_core[chosen].sum()))
        )
    wa, wb = ws
    va, vb = core_potential_from_density(ERI, cores[0], cores[1], N)
    da_c, db_c = cores[0] @ cores[0].T, cores[1] @ cores[1].T
    e_core = float(
        np.sum(P.h1 * da_c) + np.sum(P.h1 * db_c) + 0.5 * (np.sum(va * da_c) + np.sum(vb * db_c))
    )
    ka, kb = wa.shape[1], wb.shape[1]
    n = max(ka, kb)

    def pad1(h, kk):
        o = np.zeros((n, n))
        o[:kk, :kk] = h
        for i in range(kk, n):
            o[i, i] = 1e3
        return o

    def pad2(g, a, b):
        o = np.zeros((n,) * 4)
        o[:a, :a, :b, :b] = g
        return o

    t = lambda A, B: np.einsum("pqrs,pi,qj,rk,sl->ijkl", ERI, A, A, B, B, optimize=True)
    E = dict(
        frag=frag,
        n_frag=len(frag),
        n_embed_alpha=ka,
        n_embed_beta=kb,
        n=n,
        ne_a=P.na - cores[0].shape[1],
        ne_b=P.nb - cores[1].shape[1],
        e_core=e_core,
        info=info,
    )
    E["h1_a"], E["h1_b"] = pad1(wa.T @ (P.h1 + va) @ wa, ka), pad1(wb.T @ (P.h1 + vb) @ wb, kb)
    E["h1bare_a"], E["h1bare_b"] = pad1(wa.T @ P.h1 @ wa, ka), pad1(wb.T @ P.h1 @ wb, kb)
    E["eaa"], E["ebb"], E["eab"] = (
        pad2(t(wa, wa), ka, ka),
        pad2(t(wb, wb), kb, kb),
        pad2(t(wa, wb), ka, kb),
    )
    Ca, Cb = np.zeros((N, n)), np.zeros((N, n))
    Ca[:, :ka], Cb[:, :kb] = wa, wb
    E["Da0"], E["Db0"] = Ca.T @ (P.occ_a @ P.occ_a.T) @ Ca, Cb.T @ (P.occ_b @ P.occ_b.T) @ Cb
    return E


def job(args):
    name, kk, frag, k, pick, mu, ctype = args
    E = embed_aug(frag, k, pick, ctype=ctype) if k > 0 else embed_aug(frag, 0, "best", ctype=ctype)
    h1a, h1b = D.solve_hf(E, 0.0)[1:]
    g0 = D.hf_energy(E, h1a, h1b, E["Da0"], E["Db0"]) + E["e_core"] + P.ecore - P.e_uhf
    t0 = time.time()
    e, d1, d2, _ = D.solve_fci(E, mu)
    t = D.fragment_terms(E, d1, d2)
    t["hf"] = D.fragment_terms(E, *D.rdms_hf(E["Da0"], E["Db0"]))
    nf = E["n_frag"]
    t.update(
        e_fci=e,
        n_embed=E["n"],
        ne=(E["ne_a"], E["ne_b"]),
        g0=float(g0),
        info=E["info"],
        seconds=time.time() - t0,
        spin_fci=[float(d1[0][p, p] - d1[1][p, p]) for p in range(nf)],
        spin_hf=[float(E["Da0"][p, p] - E["Db0"][p, p]) for p in range(nf)],
        frag=sorted(frag),
    )
    return name, kk, mu, t


# tasks: (variant, fragment index, mu).  variants: none (k=0 baseline), core_best, core_worst  -- mu in {0 (EWF-like, no chemical potential), -0.007}
VARS = [("none", 0, "best"), ("core_best", 1, "best"), ("core_worst", 1, "worst")]
MUS = (0.0, -0.007)
FR = [list(range(10)), list(range(10, 20))]
TASKS = [
    (nm, kk, FR[kk], k, pick, mu, "core") for mu in MUS for nm, k, pick in VARS for kk in (0, 1)
]


def collect(res):
    import json

    for mu in MUS:
        print(f"--- mu = {mu} ---")
        for nm, k, pick in VARS:
            ts = [
                next((x[3] for x in res if x[0] == nm and x[1] == kk and x[2] == mu), None)
                for kk in (0, 1)
            ]
            if any(t is None for t in ts):
                print(nm, "incomplete")
                continue
            e = D.assemble(P, ts)
            sp_f = [np.round(t["spin_fci"], 2).tolist() for t in ts]
            sp_h = [np.round(t["spin_hf"], 2).tolist() for t in ts]
            print(
                f"{nm:11s} E_DMET(FCI) = {e:.6f}  vs DMRG {1e3 * (e - E_DMRG):+8.2f} mHa  N={sum(t['n_frag'] for t in ts):.3f}  embed {[t['n_embed'] for t in ts]}  G1={D.assemble(P, [t['hf'] for t in ts]) - P.e_uhf:.1e}"
            )
            print(
                f"            local spin (a-b) on fragment-A orbitals: HF {sp_h[0]}  FCI {sp_f[0]}"
            )


if __name__ == "__main__":
    import pickle

    mode = sys.argv[1] if len(sys.argv) > 1 else "6"
    if mode == "task":
        r = job(TASKS[int(sys.argv[2]) - 1])
        os.makedirs("aug_out", exist_ok=True)
        pickle.dump(r, open(f"aug_out/task{sys.argv[2]}.pkl", "wb"))
        print("done", r[0], r[1], r[2], flush=True)
    elif mode == "collect":
        collect(
            [
                pickle.load(open(f"aug_out/task{i + 1}.pkl", "rb"))
                for i in range(len(TASKS))
                if os.path.exists(f"aug_out/task{i + 1}.pkl")
            ]
        )
    else:
        with Pool(int(mode)) as pool:
            collect(pool.map(job, TASKS, chunksize=1))
