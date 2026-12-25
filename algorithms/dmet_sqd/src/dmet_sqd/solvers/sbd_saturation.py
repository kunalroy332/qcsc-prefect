"""SQD subspace-size saturation with the SBD diagonaliser (CPU or GPU build) on an embedded fragment, for the E(D) -> D_full extrapolation.
Pipeline per fragment: embed -> embedded-UHF MO frame (SBD's Fermi-sea start is then the mean-field determinant) -> DMRG-marginal strings
(stand-in for the quantum sampler; optional readout noise) -> for each D: top sqrt(D) alpha and beta strings by shot count (filled by single
excitations if fewer unique strings were sampled) -> SBD on the product space -> E(D).
usage: sbd_saturation.py --system fe2s2 --frag 0 --mu -0.007 --dims 1e4,1e5,1e6 --out sat_f0.json [--bond 100 --shots 1000000 --pflip 0 --threads 32]"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from dmet_sqd.embedding import pipeline as D

SBD = os.environ.get("SBD_DIAG", "diag")
MPI = os.environ.get("MPI_HOME", "/usr/mpi/gcc/openmpi-5.0.10rc2.2605121430")
FRAGS = {"fe2s2": [list(range(10)), list(range(10, 20))]}


def mo_frame(E, mu, mo):
    Ma, Mb = (np.asarray(m) for m in mo)
    nf = E["n_frag"]
    ha, hb = E["h1_a"].copy(), E["h1_b"].copy()
    ha[:nf, :nf] -= mu * np.eye(nf)
    hb[:nf, :nf] -= mu * np.eye(nf)
    t = lambda g, A, B: np.einsum("pqrs,pi,qj,rk,sl->ijkl", g, A, A, B, B, optimize=True)
    return (
        ha.T
        if False
        else (
            Ma.T @ ha @ Ma,
            Mb.T @ hb @ Mb,
            t(E["eaa"], Ma, Ma),
            t(E["eab"], Ma, Mb),
            t(E["ebb"], Mb, Mb),
        )
    )


def write_inputs(path, h1a, h1b, eaa, eab, ebb, n, nelec, src):
    ns = {}
    for name in ("_write_dets_bin", "_write_uhf_fcidump"):
        m = re.search(r"^def %s\(.*?(?=^def |\Z)" % name, src, re.S | re.M)
        exec("import numpy as np\nfrom pathlib import Path\n" + m.group(0), ns)
    ns["_write_uhf_fcidump"](
        Path(path) / "fcidump.txt",
        h1_a=h1a,
        h1_b=h1b,
        h2_aa=eaa,
        h2_ab=eab,
        h2_bb=ebb,
        norb=n,
        nelec=nelec,
        ecore=0.0,
    )
    return ns["_write_dets_bin"]


def single_excitations(strs, n):
    out = []
    for p in range(n):
        occ = (strs >> p) & 1 == 1
        for q in range(n):
            if p == q:
                continue
            ok = occ & (((strs >> q) & 1) == 0)
            out.append((strs[ok] ^ (1 << p) ^ (1 << q)))
    return np.concatenate(out) if out else strs[:0]


def fill_strings(ranked, k, n):
    """first k strings: sampled strings by rank, then (breadth-first) single excitations of the current set until k are reached."""
    cur = list(dict.fromkeys(int(x) for x in ranked))
    frontier = np.array(cur, dtype=np.int64)
    seen = set(cur)
    while len(cur) < k and len(frontier):
        new = [
            int(x)
            for x in dict.fromkeys(single_excitations(frontier, n).tolist())
            if int(x) not in seen
        ]
        if not new:
            break
        take = new[: k - len(cur)]
        cur += take
        seen.update(take)
        frontier = np.array(take, dtype=np.int64)
    return np.array(cur[:k], dtype=np.int64)


def run_sbd(workdir, threads, iters, tol, block, rdm=False, dump_wf=True):
    """One SBD run. Multi-GPU: set SBD_NP (ranks) and SBD_ADET/SBD_BDET (communicator grid, product = ranks), MPI_HOME to the HPC-X ompi dir and SBD_DIAG to the GPU binary;
    the UCX settings of SBD_BUILD_CCC.md 6.4 are forwarded."""
    env = dict(
        os.environ,
        OMP_NUM_THREADS=str(threads),
        PATH=MPI + "/bin:" + os.environ.get("PATH", ""),
        LD_LIBRARY_PATH=MPI + "/lib64:" + MPI + "/lib:" + os.environ.get("LD_LIBRARY_PATH", ""),
    )
    np_ = os.environ.get("SBD_NP")
    pre = ["mpirun", "-np", np_ or "1"]
    if np_:
        for v in (
            "UCX_IB_GPU_DIRECT_RDMA",
            "UCX_RNDV_FRAG_MEM_TYPE",
            "UCX_IB_REG_METHODS",
            "LD_LIBRARY_PATH",
            "OMP_NUM_THREADS",
        ):
            pre += ["-x", v]
    cmd = pre + [
        SBD,
        "--fcidump",
        "fcidump.txt",
        "--adetfile",
        "adet.bin",
        "--bdetfile",
        "bdet.bin",
        "--iteration",
        str(iters),
        "--block",
        str(block),
        "--tolerance",
        str(tol),
    ]
    if np_:
        cmd += [
            "--adet_comm_size",
            os.environ.get("SBD_ADET", "1"),
            "--bdet_comm_size",
            os.environ.get("SBD_BDET", "1"),
        ]
    if os.environ.get(
        "SBD_EXTRA"
    ):  # e.g. "--use_precalculated_dets 0" (saves the large precomputed excitation tables on the GPU)
        cmd += os.environ["SBD_EXTRA"].split()
    if rdm:
        cmd += ["--rdm", "1"] + (
            ["--dump_matrix_form_wf", os.environ.get("WF_NAME", "wf.bin")] if dump_wf else []
        )
    t0 = time.time()
    if os.environ.get("SBD_DEBUG"):
        print("SBD CMD:", " ".join(cmd), flush=True)
        print(
            "SBD ENV: PATH=%s\n  LD_LIBRARY_PATH=%s\n  CUDA_VISIBLE_DEVICES=%s OMP=%s"
            % (
                env["PATH"][:300],
                env["LD_LIBRARY_PATH"][:400],
                env.get("CUDA_VISIBLE_DEVICES"),
                env.get("OMP_NUM_THREADS"),
            ),
            flush=True,
        )
    p = subprocess.run(
        cmd, cwd=workdir, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL
    )
    out = p.stdout
    open(os.path.join(workdir, "last_sbd.log"), "w").write(
        ("EXIT %d\n" % p.returncode) + out[-20000:] + "\n--- stderr ---\n" + p.stderr[-5000:]
    )
    m = re.findall(r"^ *Energy = (-?\d+\.\d+)", out, re.M)
    return (float(m[-1]) if m else None), time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="fe2s2")
    ap.add_argument("--frag", type=int, default=0)
    ap.add_argument("--mu", type=float, default=-0.007)
    ap.add_argument("--dims", default="1e4,1e5,1e6")
    ap.add_argument("--bond", type=int, default=100)
    ap.add_argument("--shots", type=int, default=1_000_000)
    ap.add_argument("--pflip", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("LSB_DJOB_NUMPROC", 8)))
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--tol", type=float, default=1e-7)
    ap.add_argument("--block", type=int, default=10)
    ap.add_argument("--out", default="sat.json")
    ap.add_argument(
        "--rdm",
        action="store_true",
        help="also write wavefunction (wf.bin) and spin-resolved RDMs per D into <out>_D<d>/",
    )
    ap.add_argument("--mo-frame-file", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    base = os.environ.get("DATA", os.path.dirname(os.path.abspath(__file__)))
    meta = np.load(os.path.join(base, "fe2s2_redo_fragment_metadata.npz"))
    ERI = np.load(os.path.join(base, "fe2s2_full_eri.npy"))
    P = D.Problem(
        meta["full_system_h1e"],
        ERI,
        float(meta["full_system_ecore"]),
        30,
        0,
        np.load(os.path.join(base, "fe2s2_bsuhf_CORRECT_mo_a.npy")),
        np.load(os.path.join(base, "fe2s2_bsuhf_CORRECT_mo_b.npy")),
        -116.5126916985,
    )
    E = D.embed(P, FRAGS[a.system][a.frag], 1e-10)
    n, na, nb = E["n"], E["ne_a"], E["ne_b"]
    res = dict(
        args=vars(a),
        n=n,
        nelec=[na, nb],
        n_alpha_full=int(
            np.round(
                np.exp(
                    np.sum(np.log(np.arange(1, n + 1)))
                    - np.sum(np.log(np.arange(1, na + 1)))
                    - np.sum(np.log(np.arange(1, n - na + 1)))
                )
            )
        ),
    )
    res["d_full"] = res["n_alpha_full"] ** 2 if na == nb else None
    if n <= 16:
        res["e_fci"] = D.solve_fci(E, a.mu)[0]
    mf, _, _ = D.solve_hf(E, a.mu)
    h1a, h1b, eaa, eab, ebb = mo_frame(E, a.mu, mf.mo_coeff)
    from dmrg_sampler import sample_strings

    t0 = time.time()
    smp = sample_strings(
        (h1a, h1b),
        (eaa, eab, ebb),
        n,
        (na, nb),
        bond_dim=a.bond,
        shots=a.shots,
        p_flip=a.pflip,
        seed=a.seed,
        n_threads=a.threads,
    )
    res.update(
        e_dmrg_sampler=smp["e_dmrg"],
        unique_alpha=int(len(smp["ranked_alpha"])),
        unique_beta=int(len(smp["ranked_beta"])),
        sample_seconds=round(time.time() - t0, 1),
        report=str(smp["report"]),
    )
    print(
        "sampler done", res["e_dmrg_sampler"], res["unique_alpha"], res["unique_beta"], flush=True
    )
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "job_helpers.py")).read()
    work = tempfile.mkdtemp(prefix="sat_", dir=os.environ.get("TMPDIR", "."))
    wdb = write_inputs(work, h1a, h1b, eaa, eab, ebb, n, (na, nb), src)
    out = []
    kmax = int(
        np.round(
            np.exp(
                np.sum(np.log(np.arange(1, n + 1)))
                - np.sum(np.log(np.arange(1, na + 1)))
                - np.sum(np.log(np.arange(1, n - na + 1)))
            )
        )
    )
    for d in sorted(float(x) for x in a.dims.split(",")):
        k = min(int(np.floor(np.sqrt(d))), kmax)
        sa, sb = fill_strings(smp["ranked_alpha"], k, n), fill_strings(smp["ranked_beta"], k, n)
        wdb(Path(work) / "adet.bin", np.sort(sa), n, spin="a")
        wdb(Path(work) / "bdet.bin", np.sort(sb), n, spin="b")
        e, sec = run_sbd(work, a.threads, a.iters, a.tol, a.block, a.rdm)
        if a.rdm:
            import shutil

            keep = os.path.splitext(a.out)[0] + "_D%d" % (len(sa) * len(sb))
            os.makedirs(keep, exist_ok=True)
            for f in (
                os.environ.get("WF_NAME", "wf.bin"),
                "adet.bin",
                "bdet.bin",
                "1pRDM_a.bin",
                "1pRDM_b.bin",
                "2pRDM_block0.bin",
                "2pRDM_block1.bin",
                "2pRDM_block2.bin",
                "2pRDM_block3.bin",
            ):
                if os.path.exists(os.path.join(work, f)):
                    shutil.move(os.path.join(work, f), os.path.join(keep, f))
            np.savez(
                os.path.join(keep, "frame.npz"),
                h1a=h1a,
                h1b=h1b,
                eaa=eaa,
                eab=eab,
                ebb=ebb,
                mo_a=mf.mo_coeff[0],
                mo_b=mf.mo_coeff[1],
                n_frag=E["n_frag"],
                ne_a=na,
                ne_b=nb,
                mu=a.mu,
                frag=np.array(E["frag"]),
                emb_h1a=E["h1_a"],
                emb_h1b=E["h1_b"],
                emb_h1bare_a=E["h1bare_a"],
                emb_h1bare_b=E["h1bare_b"],
                emb_eaa=E["eaa"],
                emb_eab=E["eab"],
                emb_ebb=E["ebb"],
                ecore=float(P.ecore),
            )
            try:
                from sqd_observables import analyse_sbd_dir

                ob = analyse_sbd_dir(keep, energy=e)
                obs_summary = {
                    k: ob[k]
                    for k in (
                        "sz",
                        "s2",
                        "s_eff",
                        "fragment_sz",
                        "fragment_n",
                        "g2_residual",
                        "local_s2_fragment",
                        "excitation_rank_weights",
                    )
                    if k in ob
                }
            except Exception as ex:
                obs_summary = {"error": str(ex)}
        out.append(
            dict(
                d_requested=d,
                k_alpha=len(sa),
                k_beta=len(sb),
                d_actual=len(sa) * len(sb),
                energy=e,
                seconds=round(sec, 1),
            )
        )
        if a.rdm:
            out[-1]["observables"] = obs_summary
        print(out[-1], "ref", res.get("e_fci"), flush=True)
        res["points"] = out
        json.dump(res, open(a.out, "w"), indent=1)
