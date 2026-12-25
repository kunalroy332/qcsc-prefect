"""Sampling of the new 48-qubit FeMoCo block 524297 (best cover t1384) on ibm_chicago, a Nighthawk r2 device of the same type as ibm_phoenix (same coupling map), because ibm_phoenix had 1,041 jobs queued.
Same circuit construction, transpiler settings and sampler options as hw_phoenix_femoco.py (imported), amplitudes from prod_t1384/amps.  usage: hw_chicago_t1384.py <outdir> [--shots N]"""

import glob
import json
import os
import pickle
import sys
import time

outdir = sys.argv[1]
SHOTS = int(sys.argv[sys.argv.index("--shots") + 1]) if "--shots" in sys.argv else 1_000_000
sys.argv = [
    sys.argv[0],
    outdir,
]  # hw_phoenix_femoco reads sys.argv[1] at import; its main block is guarded
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib.metadata import version

import hw_phoenix_femoco as H
from ffsim.qiskit import generate_lucj_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

INSTANCE = os.environ["QISKIT_IBM_INSTANCE"]
svc = QiskitRuntimeService(name="open", instance=INSTANCE)
backend = svc.backend("ibm_chicago")
print(
    "backend",
    backend.name,
    backend.num_qubits,
    "pending",
    backend.status().pending_jobs,
    "| ffsim",
    version("ffsim"),
    flush=True,
)
os.makedirs(outdir, exist_ok=True)
for f in sorted(glob.glob("prod_t1384/amps/amps_m524297_mu*.pkl")):
    Z = pickle.load(open(f, "rb"))
    mask, mu, E = Z["mask"], Z["mu"], Z["E"]
    norb, nelec = E["n"], (E["ne_a"], E["ne_b"])
    tag = "fm_m%d_mu%s_r1" % (mask, mu)
    if os.path.exists(os.path.join(outdir, tag + "_job.json")):
        print("skip", tag)
        continue
    qc, pairs = H.lucj_circuit(norb, nelec, Z["t1"], Z["t2"], 1)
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
        n_reps=1,
        shots=SHOTS,
        qubits=2 * norb,
        realized_ab=len(realized_ab),
        requested_ab=len(pairs[1]),
        cz=int(ops.get("cz", 0)),
        depth=int(isa.depth()),
        transpile_seconds=round(time.time() - t0, 1),
        ffsim=version("ffsim"),
        backend=backend.name,
    )
    pickle.dump(
        dict(E=E, mu=mu, t1=Z["t1"], t2=Z["t2"], mo=Z["mo"], info=info),
        open(os.path.join(outdir, tag + "_frag.pkl"), "wb"),
    )
    pickle.dump(isa, open(os.path.join(outdir, tag + "_isa.pkl"), "wb"))
    print(json.dumps(info), flush=True)
    sm = SamplerV2(mode=backend)
    sm.options.default_shots = SHOTS
    sm.options.dynamical_decoupling.enable = True
    sm.options.dynamical_decoupling.sequence_type = "XpXm"
    sm.options.twirling.enable_gates = True
    sm.options.twirling.enable_measure = True
    job = sm.run([isa])
    info.update(
        job_id=job.job_id(),
        instance=INSTANCE,
        gate_twirling=True,
        measure_twirling=True,
        dd="XpXm",
        reset_mitigation=True,
        submitted=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    json.dump(info, open(os.path.join(outdir, tag + "_job.json"), "w"), indent=1)
    print("SUBMITTED", tag, job.job_id(), flush=True)
