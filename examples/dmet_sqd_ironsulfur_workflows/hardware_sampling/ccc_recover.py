"""Iterative SQD recovery of one hardware pool on CCC, built from the qcsc-prefect functions (sbd.sqd.postselect_bitstrings, subsample_open_shell with the recombination booster, qiskit-addon-sqd recover_configurations)
through block_recovery.IterativeRecovery, with the patched SBD GPU binary as the diagonaliser and a per-step checkpoint (resume after a time-out or a diag abort).
usage: ccc_recover.py --counts <kept_counts.npz> --fcidump <uhf fcidump in the frame of the strings> --k <strings per spin> --steps 50 --out <dir> [--boost] [--rdm-final]
Per step: occupations (orbital order) from the previous 1-RDM diagonals (step 0: mean occupation of in-sector shots) -> recover out-of-sector shots -> subsample k strings per spin (carry-over of high-weight strings, recombination booster)
-> SBD on the product space -> energy + occupations.  Output <dir>/history.json (energy, dim, S/D/T/Q per step) and <dir>/ckpt.npz."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import block_recovery as BR
import uhf_fcidump_io as IO

ap = argparse.ArgumentParser()
ap.add_argument("--counts", required=True)
ap.add_argument("--fcidump", required=True)
ap.add_argument("--k", type=int, required=True)
ap.add_argument("--steps", type=int, default=50)
ap.add_argument("--out", required=True)
ap.add_argument("--boost", action="store_true")
ap.add_argument("--rdm-final", action="store_true")
ap.add_argument("--block", type=int, default=5)
ap.add_argument("--iters", type=int, default=25)
ap.add_argument("--tol", type=float, default=1e-5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument(
    "--seed-cisd",
    type=int,
    default=0,
    help="force all strings up to this excitation level into every step (repo option seed_cisd; 1 = singles, 2 = SD)",
)
ap.add_argument("--seed-frac", type=float, default=1.0)
ap.add_argument(
    "--selection",
    choices=["draw", "topk"],
    default="draw",
    help="qcsc-prefect subsample rule (sbd.sqd selection=): weighted draw or top-k by frequency of the RECOVERED pool",
)
ap.add_argument(
    "--stop-mha",
    type=float,
    default=0.01,
    help="stop when the last two energy changes are both below this many mHa (0 disables)",
)
ap.add_argument(
    "--carry-ratio",
    type=float,
    default=0.5,
    help="fraction of each spin's strings kept as carryover (by marginal weight of the solved wavefunction); 0 disables",
)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
SBD = os.environ["SBD_DIAG"]
MPI = os.environ["MPI_HOME"]
H = IO.read_uhf_fcidump(a.fcidump)
norb = H["norb"]
nelec = H["nelec"]
z = np.load(a.counts)
assert int(z["norb"]) == norb, (int(z["norb"]), norb)
bm, probs = BR.counts_to_bitmatrix(z["alpha"], z["beta"], z["counts"], norb)
work = tempfile.mkdtemp(prefix="rec_", dir=os.environ.get("TMPDIR", "."))
shutil.copy(a.fcidump, os.path.join(work, "fcidump.txt"))
env = dict(
    os.environ,
    OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "2"),
    PATH=MPI + "/bin:" + os.environ["PATH"],
    LD_LIBRARY_PATH=MPI + "/lib64:" + MPI + "/lib:" + os.environ.get("LD_LIBRARY_PATH", ""),
)
state = {"step": 0, "last_dir": None}


def write_dets(path, strings):
    nb = (norb + 7) // 8
    with open(path, "wb") as f:
        for v in np.sort(np.asarray(strings, dtype=np.int64)):
            f.write(int(v).to_bytes(nb, "big"))


def ci_a_sorted(x):
    return np.sort(np.asarray(x, dtype=np.int64))


def diag(ci_a, ci_b):
    """SBD on the product of the selected alpha and beta strings; returns energy and the diagonals of the spin-resolved 1-RDMs (orbital order)"""
    write_dets(os.path.join(work, "adet.bin"), ci_a)
    write_dets(os.path.join(work, "bdet.bin"), ci_b)
    np_ = os.environ.get(
        "SBD_NP"
    )  # multi-rank (Roquo, 4 GPUs per node): same launch as sbd_saturation.run_sbd
    pre = ["mpirun", "-np", np_ or "1"]
    if np_:
        for v in (
            "UCX_IB_GPU_DIRECT_RDMA",
            "UCX_RNDV_FRAG_MEM_TYPE",
            "UCX_IB_REG_METHODS",
            "UCX_TLS",
            "UCX_PROTO_ENABLE",
            "UCX_RNDV_SCHEME",
            "UCX_RNDV_THRESH",
            "UCX_MEMTYPE_CACHE",
            "UCX_LOG_LEVEL",
            "LD_LIBRARY_PATH",
            "OMP_NUM_THREADS",
            "OMPI_MCA_coll",
            "OMPI_MCA_coll_ucc_enable",
            "PMIX_MCA_gds",
            "PMIX_GDS_MODULE",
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
        str(a.iters),
        "--block",
        str(a.block),
        "--tolerance",
        str(a.tol),
        "--rdm",
        "1",
    ]
    if np_:
        cmd += [
            "--adet_comm_size",
            os.environ.get("SBD_ADET", "1"),
            "--bdet_comm_size",
            os.environ.get("SBD_BDET", "1"),
        ]
    if a.carry_ratio > 0:
        cmd += ["--dump_matrix_form_wf", "wf.bin"]
    for attempt in range(
        6
    ):  # diag aborts sporadically on this cluster (SIGABRT): retry the same step
        p = subprocess.run(
            cmd, cwd=work, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL
        )
        import re

        m = re.findall(r"^ *Energy = (-?\d+\.\d+)", p.stdout, re.M)
        if m and os.path.exists(os.path.join(work, "1pRDM_a.bin")):
            break
        open(os.path.join(a.out, "diag_fail_%d_%d.log" % (state["step"], attempt)), "w").write(
            p.stdout[-4000:] + "\n--- stderr ---\n" + p.stderr[-3000:]
        )
        time.sleep(10)
    else:
        raise RuntimeError("SBD failed 6 times at step %d" % state["step"])
    ga = np.fromfile(os.path.join(work, "1pRDM_a.bin")).reshape(norb, norb)
    gb = np.fromfile(os.path.join(work, "1pRDM_b.bin")).reshape(norb, norb)
    state["last_dir"] = dict(zip(("e",), (float(m[-1]),)))
    if a.carry_ratio <= 0:
        return float(m[-1]), np.diag(ga).copy(), np.diag(gb).copy()
    # carryover: the strings that carry the most weight in the solved wavefunction (marginal probability of each alpha / beta string), as in the repo's --carryover_type 1
    C = np.fromfile(os.path.join(work, "wf.bin"), dtype=np.float64).reshape(
        len(ci_a_sorted(ci_a)), len(ci_a_sorted(ci_b))
    )
    pa, pb = (C**2).sum(1), (C**2).sum(0)
    na_keep, nb_keep = int(a.carry_ratio * len(pa)), int(a.carry_ratio * len(pb))
    ca_ = ci_a_sorted(ci_a)[np.argsort(-pa)[:na_keep]]
    cb_ = ci_a_sorted(ci_b)[np.argsort(-pb)[:nb_keep]]
    return float(m[-1]), np.diag(ga).copy(), np.diag(gb).copy(), ca_, cb_


rec = BR.IterativeRecovery(
    bm,
    probs,
    norb,
    nelec,
    diag,
    a.k,
    ckpt_path=os.path.join(a.out, "ckpt.npz"),
    recomb_boost=a.boost,
    seed=a.seed,
    seed_cisd=a.seed_cisd,
    seed_budget_frac=a.seed_frac,
    selection=a.selection,
)
t0 = time.time()
orig = rec.run
hist_file = os.path.join(a.out, "history.json")
# run step by step so that the history is written after every step (the wrapper's own history is kept in memory only)
done = 0
if os.path.exists(os.path.join(a.out, "ckpt.npz")):
    done = int(np.load(os.path.join(a.out, "ckpt.npz"))["next_step"])
old = json.load(open(hist_file)) if os.path.exists(hist_file) else []
hist = old[:done]
best = None
for target in range(done + 1, a.steps + 1):
    state["step"] = target - 1
    b, h = rec.run(target)  # the checkpoint makes this execute exactly one new step
    hist.extend(h)
    rec.history = []
    best = b
    json.dump(hist, open(hist_file, "w"), indent=1)
    e = hist[-1]["energy"]
    print(
        "step %d  E = %.8f  dim = %d  exc_a %s  (%.0f s)"
        % (target - 1, e, hist[-1]["dim"], hist[-1]["exc_a"], time.time() - t0),
        flush=True,
    )
    if a.stop_mha > 0 and BR.converged([h["energy"] for h in hist], a.stop_mha):
        print("converged: last two energy changes below %.4f mHa" % a.stop_mha)
        break
if a.rdm_final:
    for f in (
        "1pRDM_a.bin",
        "1pRDM_b.bin",
        "2pRDM_block0.bin",
        "2pRDM_block1.bin",
        "2pRDM_block2.bin",
        "2pRDM_block3.bin",
        "adet.bin",
        "bdet.bin",
    ):
        if os.path.exists(os.path.join(work, f)):
            shutil.copy(os.path.join(work, f), os.path.join(a.out, f))
json.dump(
    dict(
        best=min(h["energy"] for h in hist), steps=len(hist), k=a.k, boost=a.boost, counts=a.counts
    ),
    open(os.path.join(a.out, "summary.json"), "w"),
    indent=1,
)
print("BEST %.8f after %d steps" % (min(h["energy"] for h in hist), len(hist)))
