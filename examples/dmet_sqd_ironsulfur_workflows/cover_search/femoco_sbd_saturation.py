"""FeMoCo block version of fe2s2/fe2s2_sbd_saturation.py (text-substituted): --mask is the bitmask over the 20 atom groups; STATE selects the BS state."""

"""SQD subspace-size saturation (SBD) for one embedded [4Fe-4S] block, same pipeline as ../sbd_saturation.py (embedded-UHF MO frame, DMRG-marginal strings,
top sqrt(D) strings per spin, SBD, observables). Block = bitmask over the 10 atom groups (Fe1=1, Fe2=2, Fe3=4, Fe4=8, S1=16, S2=32, S3=64, S4=128, T0=256, T3=512).
usage (Fe2S2, fragment index --mask 0|1): fe2s2_sbd_saturation.py --mask 0 --mu -0.0087 --dims 1e5,1e6,1e7 [--ref-bond 1000] --out sat4_m3.json"""
import argparse
import importlib.util
import json
import os
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
fe4 = os.environ.get("FE4_PKG", os.path.join(here, "..", "fe4s4"))
pk = types.ModuleType("pkg")
pk.__path__ = [os.path.join(fe4, "pkg")]
sys.modules["pkg"] = pk
for m in ("linalg_backends", "dmet"):
    sp = importlib.util.spec_from_file_location(f"pkg.{m}", os.path.join(fe4, "pkg", f"{m}.py"))
    mod = importlib.util.module_from_spec(sp)
    sys.modules[sp.name] = mod
    sp.loader.exec_module(mod)
dmet = sys.modules["pkg.dmet"]
sys.path.insert(0, os.path.join(fe4, "pkg"))
import dmrg_fragment as DF

sys.path.insert(0, os.environ.get("SAT_DIR", os.path.join(here, "..", "fe2s2")))
from dmet_sqd.assembly.observables import analyse_sbd_dir
from dmet_sqd.solvers import sbd_saturation as S  # fill_strings, run_sbd, write_inputs
from dmet_sqd.solvers.dmrg_sampler import sample_strings

J20 = json.load(open(os.environ.get("FEMOCO_GROUPS", "femoco_groups20.json")))
GROUPS, NAMES = J20["groups"], J20["names"]

ap = argparse.ArgumentParser()
ap.add_argument("--mask", type=int, required=True)
ap.add_argument("--mu", type=float, required=True)
ap.add_argument("--dims", default="1e5,1e6")
ap.add_argument(
    "--ks",
    default=None,
    help="strings per spin for each rung (overrides --dims), e.g. 100,200,400,...; the full space is appended automatically",
)
ap.add_argument(
    "--stop-mha",
    type=float,
    default=0.0,
    help="stop the ladder once the change of the assembled fragment term between successive rungs is below this many mHa",
)
ap.add_argument("--bond", type=int, default=100)
ap.add_argument("--shots", type=int, default=2_000_000)
ap.add_argument("--pflip", type=float, default=0.0)
ap.add_argument("--threads", type=int, default=int(os.environ.get("LSB_DJOB_NUMPROC", 8)))
ap.add_argument("--iters", type=int, default=30)
ap.add_argument("--tol", type=float, default=1e-6)
ap.add_argument("--block", type=int, default=10)
ap.add_argument("--block-big", type=int, default=4, help="Davidson block for D >= 3e9 (memory)")
ap.add_argument(
    "--wf-max", type=float, default=1.5e9, help="dump the full wavefunction only up to this D"
)
ap.add_argument("--ref-bond", type=int, default=0)
ap.add_argument("--rdm", action="store_true")
ap.add_argument(
    "--fill",
    default="bfs",
    choices=["bfs", "rank"],
    help="how to extend the sampled strings to k per spin: breadth-first single excitations, or by excitation rank from the Hartree-Fock string",
)
ap.add_argument(
    "--strings-only", action="store_true", help="write the sampled strings file and exit"
)
ap.add_argument(
    "--no-full", action="store_true", help="do not append the full-space rung to a --ks ladder"
)
ap.add_argument("--out", default="sat4.json")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument(
    "--resume", action="store_true", help="reuse saved strings and skip D points already in --out"
)
a = ap.parse_args()
frag = sorted(o for i in range(len(GROUPS)) if a.mask >> i & 1 for o in GROUPS[i])
from pyscf import ao2mo

d = np.load(os.environ.get("STATE", "state_bs7_235.npz"))
P = dmet.Problem(
    d["h1"],
    ao2mo.restore(1, d["eri8"], 76),
    float(d["ecore"]),
    113,
    3,
    d["mo_a"],
    d["mo_b"],
    float(d["e_uhf"]),
)
E = dmet.embed(P, frag)
n, na, nb = E["n"], E["ne_a"], E["ne_b"]
res = dict(
    args=vars(a),
    block=[NAMES[i] for i in range(len(GROUPS)) if a.mask >> i & 1],
    n=n,
    nelec=[na, nb],
)
from math import comb

res["d_full"] = comb(n, na) * comb(n, nb)
print(
    "block",
    res["block"],
    "embedding",
    n,
    (na, nb),
    "full dimension %.3g" % res["d_full"],
    flush=True,
)
if a.ref_bond and not (
    a.resume and os.path.exists(a.out) and "e_ref_dmrg" in json.load(open(a.out))
):
    h1a, h1b = dmet.with_mu(E, a.mu)
    t0 = time.time()
    e_ref = DF.solve_dmrg(
        (h1a, h1b), (E["eaa"], E["eab"], E["ebb"]), n, (na, nb), bond_dim=a.ref_bond, reorder=True
    )[0]
    res.update(e_ref_dmrg=e_ref, ref_bond=a.ref_bond, ref_seconds=round(time.time() - t0))
    print("DMRG reference", e_ref, flush=True)
ref = dmet.projected_reference(E, a.mu)
E2 = dmet.to_mo_frame(E, a.mu, ref["mo"])
h1a, h1b, eaa, eab, ebb = E2["h1_a"], E2["h1_b"], E2["eaa"], E2["eab"], E2["ebb"]
t0 = time.time()
sfile = os.path.splitext(a.out)[0] + "_strings.npz"
done = {}
if a.resume and os.path.exists(a.out):
    prev = json.load(open(a.out))
    done = {p["d_requested"]: p for p in prev.get("points", []) if p.get("energy") is not None}
    for k in ("e_ref_dmrg", "ref_bond", "ref_seconds"):
        if k in prev and k not in res:
            res[k] = prev[k]
    print("resume: finished D points", sorted(done), flush=True)
if a.resume and os.path.exists(sfile):
    z = np.load(sfile)
    smp = dict(
        e_dmrg=float(z["e_dmrg"]),
        ranked_alpha=z["ranked_alpha"],
        ranked_beta=z["ranked_beta"],
        report="resumed",
    )
    print("resume: strings reloaded", len(smp["ranked_alpha"]), len(smp["ranked_beta"]), flush=True)
else:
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
    np.savez(
        sfile,
        e_dmrg=smp["e_dmrg"],
        ranked_alpha=smp["ranked_alpha"],
        ranked_beta=smp["ranked_beta"],
    )
if a.strings_only:
    print("strings written:", sfile, len(smp["ranked_alpha"]), len(smp["ranked_beta"]), flush=True)
    sys.exit(0)
res.update(
    e_dmrg_sampler=smp["e_dmrg"],
    unique_alpha=int(len(smp["ranked_alpha"])),
    unique_beta=int(len(smp["ranked_beta"])),
    sample_seconds=round(time.time() - t0, 1),
)
print("sampler done", res["e_dmrg_sampler"], res["unique_alpha"], res["unique_beta"], flush=True)
src = open(
    os.path.join(
        os.environ.get("SAT_DIR", os.path.join(here, "..", "fe2s2")), "solver_job_helpers.py"
    )
).read()
work = tempfile.mkdtemp(prefix="sat4_", dir=os.environ.get("TMPDIR", "."))
wdb = S.write_inputs(work, h1a, h1b, eaa, eab, ebb, n, (na, nb), src)
kmax_a, kmax_b = comb(n, na), comb(n, nb)
out = [done[k] for k in sorted(done)]
rungs = (
    [float(int(x) ** 2) for x in a.ks.split(",")]
    if a.ks
    else sorted(float(x) for x in a.dims.split(","))
) + ([float(kmax_a * kmax_b)] if (a.ks and not a.no_full) else [])
prev_x = None
full_done = False
for dd in rungs:
    if full_done:
        break
    if dd in done:
        continue
    k = int(np.floor(np.sqrt(dd)))
    ka, kb = min(k, kmax_a), min(k, kmax_b)
    full_done = ka == kmax_a and kb == kmax_b
    if ka * kb in {p["d_actual"] for p in done.values()}:
        continue  # this actual subspace size is already in the resumed results
    if a.fill == "rank":
        import itertools

        def rank_fill(ranked, k, nn, ne):
            allv = np.array(
                [sum(1 << i for i in c) for c in itertools.combinations(range(nn), ne)],
                dtype=np.int64,
            )
            exc = np.array([bin(int(v) >> ne).count("1") for v in allv])
            pos = {int(x): i for i, x in enumerate(ranked)}
            samp = np.array([pos.get(int(v), 10**9) for v in allv])
            order = np.lexsort((allv, samp, exc))
            return allv[order][:k]

        sa, sb = rank_fill(smp["ranked_alpha"], ka, n, na), rank_fill(smp["ranked_beta"], kb, n, nb)
    else:
        sa, sb = (
            S.fill_strings(smp["ranked_alpha"], ka, n),
            S.fill_strings(smp["ranked_beta"], kb, n),
        )
    wdb(Path(work) / "adet.bin", np.sort(sa), n, spin="a")
    wdb(Path(work) / "bdet.bin", np.sort(sb), n, spin="b")
    dact = len(sa) * len(sb)
    os.environ["SBD_EXTRA"] = (
        "--use_precalculated_dets 0"
        if (dact >= 2e9 and os.environ.get("SBD_ALLOW_NO_TABLE"))
        else os.environ.get("SBD_EXTRA_BASE", "")
    )  # table OFF is opt-in only: on Roquo it crashed (illegal GPU address, 2.36e9) or gave a wrong energy (4.9e9) while table ON gave the exact result at 2.36e9   # the precomputed excitation tables do not fit on the GPUs at these sizes
    e, sec = S.run_sbd(
        work,
        a.threads,
        a.iters,
        a.tol,
        a.block if dact < 3e9 else a.block_big,
        a.rdm,
        dump_wf=dact <= a.wf_max,
    )
    if e is None:
        import shutil as _sh

        _sh.copy(
            os.path.join(work, "last_sbd.log"),
            os.path.splitext(a.out)[0] + "_D%d_FAILED.log" % dact,
        )
    pt = dict(
        d_requested=dd,
        k_alpha=len(sa),
        k_beta=len(sb),
        d_actual=len(sa) * len(sb),
        energy=e,
        seconds=round(sec, 1),
    )
    if a.rdm:
        import shutil

        keep = os.path.splitext(a.out)[0] + "_D%d" % pt["d_actual"]
        os.makedirs(keep, exist_ok=True)
        for f in (
            "wf.bin",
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
            mo_a=ref["mo"][0],
            mo_b=ref["mo"][1],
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
            coeffs_a=E["coeffs_a"],
            coeffs_b=E["coeffs_b"],
        )
        try:
            ob = analyse_sbd_dir(
                keep, energy=e, groups={NAMES[i]: GROUPS[i] for i in range(len(GROUPS))}
            )
            pt["energy_terms"] = ob.get("energy_terms")
            pt["x_term"] = (
                (ob["energy_terms"]["e_x"] - 0.5 * ob["energy_terms"]["e_cross"])
                if ob.get("energy_terms")
                else None
            )
            pt["exact_full_space"] = bool(full_done)
            pt["observables"] = {
                k: ob[k]
                for k in (
                    "sz",
                    "s2",
                    "s_eff",
                    "fragment_sz",
                    "fragment_n",
                    "g2_residual",
                    "local_s2_fragment",
                    "local_s2_groups",
                    "group_sz",
                    "excitation_rank_weights",
                )
                if k in ob
            }
        except Exception as ex:
            pt["observables"] = {"error": str(ex)}
    out.append(pt)
    print(
        {k: v for k, v in pt.items() if k not in ("observables", "energy_terms")},
        "ref",
        res.get("e_ref_dmrg"),
        flush=True,
    )
    if a.stop_mha > 0 and pt.get("x_term") is not None:
        if prev_x is not None and abs(pt["x_term"] - prev_x) * 1e3 < a.stop_mha:
            print(
                "converged: change of the assembled fragment term %.4f mHa < %.4f"
                % (abs(pt["x_term"] - prev_x) * 1e3, a.stop_mha),
                flush=True,
            )
            res["converged_at"] = pt["d_actual"]
            res["points"] = out
            json.dump(res, open(a.out, "w"), indent=1)
            break
        prev_x = pt["x_term"]
    res["points"] = out
    json.dump(res, open(a.out, "w"), indent=1)
