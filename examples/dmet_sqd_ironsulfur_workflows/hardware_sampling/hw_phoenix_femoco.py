"""Hardware sampling of the five large FeMoCo blocks of the best cover (c3524) on ibm_phoenix, built from UCCSD amplitudes computed on Roquo (femoco_amps.py).
For every (block, mu): amplitudes -> ffsim 0.0.85 UCJOpSpinUnbalanced (n_reps=1, square-lattice interaction pairs) -> circuit WITH reset mitigation (a 'test' register measured right after initialisation;
shots with any non-zero test bit are discarded at fetch time by hw_phoenix_fetch2.py) -> ffsim generate_lucj_pass_manager (optimization_level 3, seed 6538) -> SamplerV2 with dynamical decoupling (XpXm),
gate twirling and measurement twirling (gate twirling dropped for that circuit if the service rejects it).  1,000,000 shots per circuit.
usage: hw_phoenix_femoco.py <outdir> [--dry] [--reps 1] [--shots N] [--only mask:mu,...]      (amplitudes are read from <outdir>/amps)"""

import glob
import json
import os
import pickle
import sys
import time
from importlib.metadata import version

import ffsim
import numpy as np

assert version("ffsim") >= "0.0.85", (
    "ffsim >= 0.0.85 is required (fix of the factor-of-2 in UCJOpSpinUnbalanced.from_t_amplitudes)"
)
from ffsim.qiskit import generate_lucj_pass_manager
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

outdir = sys.argv[1]
DRY = "--dry" in sys.argv
REPS = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 1
SHOTS = int(sys.argv[sys.argv.index("--shots") + 1]) if "--shots" in sys.argv else 1_000_000
ONLY = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None


def lucj_circuit(norb, nelec, t1, t2, reps):
    """HF -> LUCJ circuit with the reset-mitigation 'test' register, plus the interaction pairs actually requested."""
    pairs_aa = [(p, p + 1) for p in range(norb - 1)]
    pairs_ab = [(p, p) for p in range(0, norb, 4)]
    pairs_bb = list(pairs_aa)
    ucj = ffsim.UCJOpSpinUnbalanced.from_t_amplitudes(
        t2, t1=t1, n_reps=reps, interaction_pairs=(pairs_aa, pairs_ab, pairs_bb)
    )
    q = QuantumRegister(2 * norb, "q")
    test = ClassicalRegister(2 * norb, "test")
    meas = ClassicalRegister(2 * norb, "meas")
    qc = QuantumCircuit(q, meas, test)
    qc.measure(q, test)
    qc.barrier()
    qc.append(ffsim.qiskit.PrepareHartreeFockJW(norb, nelec), q)
    qc.append(ffsim.qiskit.UCJOpSpinUnbalancedJW(ucj), q)
    qc.measure(q, meas)
    return qc, (pairs_aa, pairs_ab, pairs_bb)


if __name__ == "__main__":
    os.makedirs(outdir, exist_ok=True)
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    svc = QiskitRuntimeService(name="open")
    backend = svc.backend("ibm_phoenix")
    print(
        "usage remaining (s):",
        svc.usage().get("usage_remaining_seconds"),
        "| phoenix pending jobs:",
        backend.status().pending_jobs,
        flush=True,
    )
    files = sorted(
        glob.glob(os.path.join(outdir, "amps", "amps_m*_mu*.pkl")),
        key=lambda f: (-int(os.path.basename(f).split("_")[1][1:]), os.path.basename(f)),
    )
    for f in files:
        Z = pickle.load(open(f, "rb"))
        mask, mu, E = Z["mask"], Z["mu"], Z["E"]
        norb, nelec = E["n"], (E["ne_a"], E["ne_b"])
        tag = "fm_m%d_mu%s_r%d" % (mask, mu, REPS)
        if ONLY and ("%d:%s" % (mask, mu)) not in ONLY:
            continue
        if os.path.exists(os.path.join(outdir, tag + "_job.json")):
            print("skip (already submitted)", tag)
            continue
        if not Z["checks"]["cc_converged"]:
            print("skip (CCSD not converged)", tag)
            continue
        qc, pairs = lucj_circuit(norb, nelec, Z["t1"], Z["t2"], REPS)
        pm, realized_ab = generate_lucj_pass_manager(
            backend,
            norb,
            "square",
            pairs,
            two_qubit_error_threshold=1.0,
            readout_error_threshold=0.1,
            optimization_level=3,
            seed_transpiler=6538,
        )
        t0 = time.time()
        isa = pm.run(qc)
        ops = isa.count_ops()
        info = dict(
            tag=tag,
            mask=mask,
            mu=mu,
            norb=norb,
            nelec=nelec,
            n_reps=REPS,
            shots=SHOTS,
            qubits=2 * norb,
            realized_ab=len(realized_ab),
            requested_ab=len(pairs[1]),
            cz=int(ops.get("cz", 0)),
            depth=int(isa.depth()),
            transpile_seconds=round(time.time() - t0, 1),
            ffsim=version("ffsim"),
        )
        pickle.dump(
            dict(E=E, mu=mu, t1=Z["t1"], t2=Z["t2"], mo=Z["mo"], info=info),
            open(os.path.join(outdir, tag + "_frag.pkl"), "wb"),
        )
        pickle.dump(isa, open(os.path.join(outdir, tag + "_isa.pkl"), "wb"))
        print(json.dumps(info), flush=True)
        if DRY:
            continue

        def run(gate_twirl):
            sampler = SamplerV2(mode=backend)
            sampler.options.default_shots = SHOTS
            sampler.options.dynamical_decoupling.enable = True
            sampler.options.dynamical_decoupling.sequence_type = "XpXm"
            sampler.options.twirling.enable_gates = gate_twirl
            sampler.options.twirling.enable_measure = True
            return sampler.run([isa])

        gate_twirl = True
        try:
            job = run(True)
        except Exception as ex:
            print(
                "gate twirling rejected (%s); resubmitting with measurement twirling only"
                % str(ex)[:160],
                flush=True,
            )
            gate_twirl = False
            job = run(False)
        info.update(
            job_id=job.job_id(),
            gate_twirling=gate_twirl,
            measure_twirling=True,
            dd="XpXm",
            reset_mitigation=True,
            submitted=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        json.dump(info, open(os.path.join(outdir, tag + "_job.json"), "w"), indent=1)
        print("SUBMITTED", tag, job.job_id(), flush=True)
