"""Iterative configuration recovery of a hardware sample + SBD diagonalisation at fixed subspace size (the SQD self-consistency loop).
iteration 0 : occupations = mean occupation of the in-sector shots (what the one-pass pipeline does)
iteration t : occupations = diagonal of the 1-RDMs of the previous diagonalisation -> recover the out-of-sector shots with them -> rank strings by frequency -> take the top k per spin
              (+ breadth-first single-excitation closure when fewer than k strings exist) -> diagonalise -> new RDMs
oracle      : occupations from a given converged wavefunction (upper bound on what better occupations can do)
usage: iter_recovery.py <kept_counts.npz> <mask> <mu> <tag> <k> <niter> [oracle_rdm_dir]
Runs on a roquo compute node from run_iter_roquo.sh (needs the same environment as run_ladder_roquo.sh)."""

import json
import os
import subprocess
import sys

import numpy as np

counts_f, mask, mu, tag, K, NIT = (
    sys.argv[1],
    sys.argv[2],
    sys.argv[3],
    sys.argv[4],
    int(sys.argv[5]),
    int(sys.argv[6]),
)
oracle = sys.argv[7] if len(sys.argv) > 7 else None
P = os.environ.get("PROOT", ".")
from dmet_sqd.solvers.sqd_recovery import recover_configurations

z = np.load(counts_f)
norb = int(z["norb"])
na, nb = [int(x) for x in z["nelec"]]
a_n = np.repeat(z["alpha"], z["counts"])
b_n = np.repeat(z["beta"], z["counts"])


def popcnt(x):
    x = np.asarray(x, dtype=np.int64)
    c = np.zeros(x.shape, dtype=np.int64)
    for i in range(norb):
        c += (x >> i) & 1
    return c


ok = (popcnt(a_n) == na) & (popcnt(b_n) == nb)


def recover(occ_a, occ_b, seed=0):
    pairs, cnt = np.unique(np.stack([a_n[~ok], b_n[~ok]], axis=1), axis=0, return_counts=True)
    keep_a, keep_b = [a_n[ok]], [b_n[ok]]
    shifts = np.arange(norb - 1, -1, -1)
    abits = ((pairs[:, 0][:, None] >> shifts) & 1).astype(bool)
    bbits = ((pairs[:, 1][:, None] >> shifts) & 1).astype(bool)
    rec, _ = recover_configurations(
        np.concatenate([bbits, abits], axis=1),
        cnt / cnt.sum(),
        (occ_a, occ_b),
        na,
        nb,
        rand_seed=seed,
    )
    pw = (1 << np.arange(norb - 1, -1, -1)).astype(np.int64)
    keep_b.append((rec[:, :norb].astype(np.int64) * pw).sum(axis=1))
    keep_a.append((rec[:, norb:].astype(np.int64) * pw).sum(axis=1))
    return np.concatenate(keep_a), np.concatenate(keep_b)


def rank(a, b):
    ua, ca = np.unique(a, return_counts=True)
    ub, cb = np.unique(b, return_counts=True)
    return ua[np.argsort(-ca)], ub[np.argsort(-cb)]


def occ_from_rdm(d):
    ga = np.fromfile(os.path.join(d, "1pRDM_a.bin")).reshape(norb, norb)
    gb = np.fromfile(os.path.join(d, "1pRDM_b.bin")).reshape(norb, norb)
    return np.diag(ga).copy(), np.diag(gb).copy()


occ0 = (
    ((a_n[ok][:, None] >> np.arange(norb)) & 1).mean(axis=0),
    ((b_n[ok][:, None] >> np.arange(norb)) & 1).mean(axis=0),
)
steps = [("oracle", occ_from_rdm(oracle))] if oracle else []
log = []
prev_dir = None
occ = occ0
for t in range(NIT + 1):
    name, oc = ("it%d" % t, occ) if t == 0 else ("it%d" % t, occ_from_rdm(prev_dir))
    runs = [(name, oc)] if not (t == 0 and steps) else steps + [(name, oc)]
    for nm, (oa, ob) in runs:
        ar, br = recover(oa, ob)
        ra, rb = rank(ar, br)
        T = "%s_%s" % (tag, nm)
        np.savez("%s/sat5/%s_strings.npz" % (P, T), e_dmrg=0.0, ranked_alpha=ra, ranked_beta=rb)
        cmd = [
            sys.executable,
            P + "/femoco/fe4s4/fe4s4_sbd_saturation.py",
            "--resume",
            "--mask",
            mask,
            "--mu",
            mu,
            "--pflip",
            "0.0",
            "--shots",
            "2000000",
            "--bond",
            "100",
            "--threads",
            "8",
            "--ks",
            str(K),
            "--stop-mha",
            "0.015",
            "--block-big",
            "3",
            "--wf-max",
            "0",
            "--rdm",
            "--iters",
            "60",
            "--tol",
            "1e-7",
            "--no-full",
            "--out",
            "%s/sat5/%s.json" % (P, T),
        ]
        subprocess.run(
            cmd, cwd=P + "/femoco/fe4s4", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        r = json.load(open("%s/sat5/%s.json" % (P, T)))["points"][-1]
        d = "%s/sat5/%s_D%d" % (P, T, r["d_actual"])
        obs = json.load(open(d + "/observables.json"))
        xt = obs["energy_terms"]["e_x"] - 0.5 * obs["energy_terms"]["e_cross"]
        rec = dict(
            name=nm,
            k=K,
            D=r["d_actual"],
            energy=r["energy"],
            x_term=xt,
            n_unique_alpha=int(len(ra)),
            n_unique_beta=int(len(rb)),
            occ_a_rms_vs_prev=float(np.sqrt(np.mean((oa - occ[0]) ** 2))),
        )
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if nm != "oracle":
            prev_dir = d
            occ = (oa, ob)
json.dump(log, open("%s/sat5/%s_iterlog.json" % (P, tag), "w"), indent=1)
