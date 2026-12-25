"""Hardware sampling of the four blocks of the structurally selected [4Fe-4S] partition s1 (masks 18, 72, 289, 644; chosen without the reference) at mu = -0.0087 and 0 on ibm_phoenix (derived from hw_phoenix_production.py by text substitution).
For every (fragment, mu): embedded Hamiltonian -> UCCSD in the embedded semicanonical MO frame -> ffsim LUCJ (n_reps layers, square-lattice interaction pairs) -> circuit WITH reset mitigation
(a 'test' register measured right after initialisation; shots with any non-zero test bit are discarded at fetch time) -> ffsim generate_lucj_pass_manager (qcsc-prefect settings: optimization_level 3,
seed 6538) -> SamplerV2 with dynamical decoupling (XpXm), gate twirling and measurement twirling (gate twirling is dropped for that circuit if the service rejects it, e.g. error 1519).
Shots: 500k for the 19-orbital (38-qubit) fragments, 100k for the 10-orbital ones, 50k for the 6-orbital ones.  Raw counts are saved by hw_phoenix_fetch2.py.
usage: hw_phoenix_production.py <outdir> [--dry] [--reps 2] [--only mask:mu,...] [--shots N]"""

import importlib.util
import json
import os
import pickle
import sys
import time
import types

import numpy as np

here = os.environ.get("DMET_SQD_DATA", ".")
pk = types.ModuleType("pkg")
pk.__path__ = [os.path.join(here, "pkg")]
sys.modules["pkg"] = pk
for m in ("linalg_backends", "dmet"):
    sp = importlib.util.spec_from_file_location(f"pkg.{m}", os.path.join(here, "pkg", f"{m}.py"))
    mod = importlib.util.module_from_spec(sp)
    sys.modules[sp.name] = mod
    sp.loader.exec_module(mod)
dmet = sys.modules["pkg.dmet"]
import ffsim
from dmet_sqd.solvers import sqd_fragment as S
from ffsim.qiskit import generate_lucj_pass_manager
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

outdir = sys.argv[1]
DRY = "--dry" in sys.argv
REPS = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 2
ONLY = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None
SHOTS = (
    int(sys.argv[sys.argv.index("--shots") + 1]) if "--shots" in sys.argv else None
)  # override the shot count of every selected fragment
os.makedirs(outdir, exist_ok=True)
GROUPS = [
    [2, 3, 4, 5, 6],
    [7, 8, 9, 10, 11],
    [24, 25, 26, 27, 28],
    [29, 30, 31, 32, 33],
    [12, 13, 16],
    [14, 15, 17],
    [18, 20, 21],
    [19, 22, 23],
    [0, 1],
    [34, 35],
]
FRAGS = [(18, 500_000), (72, 500_000), (289, 500_000), (644, 500_000)]
MUS = (-0.0087, 0.0)
d = np.load(os.path.join(here, "fe4s4_bsuhf.npz"))
P = dmet.Problem(
    d["h1"], d["eri"], float(d["ecore"]), 54, 0, d["mo_a"], d["mo_b"], float(d["e_uhf"])
)
svc = QiskitRuntimeService(name="open")
backend = svc.backend("ibm_phoenix")
print("usage remaining (s):", svc.usage().get("usage_remaining_seconds"), flush=True)
for mask, shots in FRAGS:
    for mu in MUS:
        tag = "s1_m%d_mu%s_r%d" % (mask, mu, REPS)
        if ONLY and ("%d:%s" % (mask, mu)) not in ONLY:
            continue
        if SHOTS:
            shots = SHOTS
        if os.path.exists(os.path.join(outdir, tag + "_job.json")):
            print("skip (already submitted)", tag)
            continue
        frag = sorted(o for i in range(10) if mask >> i & 1 for o in GROUPS[i])
        E = dmet.embed(P, frag)
        norb, nelec = E["n"], (E["ne_a"], E["ne_b"])
        mf, mycc, _ = S.uccsd_amplitudes(E, mu)
        pairs_aa = [(p, p + 1) for p in range(norb - 1)]
        pairs_ab = [(p, p) for p in range(0, norb, 4)]
        pairs_bb = list(pairs_aa)
        ucj = ffsim.UCJOpSpinUnbalanced.from_t_amplitudes(
            mycc.t2, t1=mycc.t1, n_reps=REPS, interaction_pairs=(pairs_aa, pairs_ab, pairs_bb)
        )
        q = QuantumRegister(2 * norb, "q")
        test = ClassicalRegister(2 * norb, "test")
        meas = ClassicalRegister(2 * norb, "meas")
        qc = QuantumCircuit(q, meas, test)
        qc.measure(q, test)
        qc.barrier()  # reset-mitigation test register (measured right after initialisation)
        qc.append(ffsim.qiskit.PrepareHartreeFockJW(norb, nelec), q)
        qc.append(ffsim.qiskit.UCJOpSpinUnbalancedJW(ucj), q)
        qc.measure(q, meas)
        pm, realized_ab = generate_lucj_pass_manager(
            backend,
            norb,
            "square",
            (pairs_aa, pairs_ab, pairs_bb),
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
            shots=shots,
            qubits=2 * norb,
            realized_ab=len(realized_ab),
            requested_ab=len(pairs_ab),
            cz=int(ops.get("cz", 0)),
            depth=int(isa.depth()),
            transpile_seconds=round(time.time() - t0, 1),
        )
        pickle.dump(
            dict(E=E, mu=mu, t1=mycc.t1, t2=mycc.t2, mo=tuple(mf.mo_coeff), info=info),
            open(os.path.join(outdir, tag + "_frag.pkl"), "wb"),
        )
        pickle.dump(isa, open(os.path.join(outdir, tag + "_isa.pkl"), "wb"))
        print(json.dumps(info), flush=True)
        if DRY:
            continue

        def run(gate_twirl):
            sampler = SamplerV2(mode=backend)
            sampler.options.default_shots = shots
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
