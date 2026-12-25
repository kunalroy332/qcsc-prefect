"""Re-solve one stored SBD problem (same FCIDUMP, same alpha/beta strings as the finished recovery run or exact block) with the wavefunction dump on, and summarise the wavefunction:
largest amplitudes, weight of the mean-field determinant, number of determinants carrying 99 % / 99.9 % of the weight, participation ratio, weight by excitation rank (number of electrons in the
virtual orbitals of the embedded-UHF frame, alpha + beta), and the 20 largest determinants.  Writes <out>/wf_summary.json; keeps <out>/wf.bin.
Only |c|^2 is used, so the SBD phase convention does not matter.
usage: wf_dump.py <fcidump> <strings dir with adet.bin bdet.bin> <out dir> <np> <adet_comm> <bdet_comm> <iters> <block> <tol> [<reference energy Ha>]
env: SBD_DIAG, MPI_HOME, PYTHONPATH containing rdmlib (sqd_observables.py)"""

import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

fcidump, sdir, out, npr, ad, bd, iters, block, tol = sys.argv[1:10]
eref = float(sys.argv[10]) if len(sys.argv) > 10 else None
os.makedirs(out, exist_ok=True)
head = open(fcidump).read(600)
n = int(re.search(r"NORB\s*=\s*(\d+)", head).group(1))
nel = int(re.search(r"NELEC\s*=\s*(\d+)", head).group(1))
ms2 = int(re.search(r"MS2\s*=\s*(-?\d+)", head).group(1))
na, nb = (nel + ms2) // 2, (nel - ms2) // 2
for f, dst in (
    (fcidump, "fcidump.txt"),
    (sdir + "/adet.bin", "adet.bin"),
    (sdir + "/bdet.bin", "bdet.bin"),
):
    shutil.copy(f, os.path.join(out, dst))
for f in ("wf.bin", "1pRDM_a.bin", "1pRDM_b.bin", "2pRDM_block0.bin"):
    if os.path.exists(os.path.join(out, f)):
        os.remove(os.path.join(out, f))
env = dict(os.environ)
MPI = os.environ["MPI_HOME"]
SBD = os.environ["SBD_DIAG"]
cmd = [
    SBD,
    "--fcidump",
    "fcidump.txt",
    "--adetfile",
    "adet.bin",
    "--bdetfile",
    "bdet.bin",
    "--iteration",
    iters,
    "--block",
    block,
    "--tolerance",
    tol,
    "--dump_matrix_form_wf",
    "wf.bin",
]
if os.environ.get("WF_RDM"):
    cmd += [
        "--rdm",
        "1",
    ]  # also write the spin-resolved 1- and 2-RDMs (needed to re-assemble an energy from these strings)
if int(npr) > 1:
    cmd += ["--adet_comm_size", ad, "--bdet_comm_size", bd]
    pre = ["mpirun", "-np", npr]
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
else:
    pre = ["mpirun", "-np", "1"]
t0 = time.time()
p = subprocess.run(
    pre + cmd, cwd=out, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL
)
m = re.findall(r"^ *Energy = (-?\d+\.\d+)", p.stdout, re.M)
if not m or not os.path.exists(os.path.join(out, "wf.bin")):
    open(os.path.join(out, "sbd_fail.log"), "w").write(
        p.stdout[-4000:] + "\n--- stderr ---\n" + p.stderr[-3000:]
    )
    print("SBD FAILED", out)
    sys.exit(2)
e = float(m[-1])
sys.path.insert(0, os.environ.get("RDMLIB", ""))
import sqd_observables as Q

sa, sb = (
    Q.read_strings(os.path.join(out, "adet.bin"), n),
    Q.read_strings(os.path.join(out, "bdet.bin"), n),
)
C = np.fromfile(os.path.join(out, "wf.bin"), dtype=np.float64).reshape(len(sa), len(sb))
C /= np.linalg.norm(C)
summ = Q.wavefunction_summary(C)
w, cnt = Q.excitation_rank_weights(sa, sb, C, na, nb)
P = C**2
flat = P.ravel()
k = min(20, flat.size)
idx = np.argpartition(-flat, k - 1)[:k]
idx = idx[np.argsort(-flat[idx])]
top = []
for i in idx:
    ia, ib = divmod(int(i), len(sb))
    top.append(
        dict(
            weight=float(flat[i]),
            alpha=format(int(sa[ia]), "0%db" % n),
            beta=format(int(sb[ib]), "0%db" % n),
            rank=int(bin(int(sa[ia]) >> na).count("1") + bin(int(sb[ib]) >> nb).count("1")),
        )
    )
res = dict(
    norb=n,
    na=na,
    nb=nb,
    n_alpha_strings=len(sa),
    n_beta_strings=len(sb),
    energy=e,
    reference_energy=eref,
    diff_to_reference=(e - eref) if eref is not None else None,
    seconds=time.time() - t0,
    summary=summ,
    excitation_rank_weights=w.tolist(),
    excitation_rank_counts=cnt.tolist(),
    weight_mean_field_determinant=float(w[0]),
    top_determinants=top,
    note="rank = electrons (alpha+beta) in orbitals above the lowest na/nb of the embedded-UHF frame; frame occupied orbitals first; |c|^2 only",
)
json.dump(res, open(os.path.join(out, "wf_summary.json"), "w"), indent=1)
print(
    "OK %s E=%.8f diff=%s w0=%.4f n99=%d"
    % (out, e, "%+.2e" % (e - eref) if eref is not None else "-", w[0], summ["n99"])
)
