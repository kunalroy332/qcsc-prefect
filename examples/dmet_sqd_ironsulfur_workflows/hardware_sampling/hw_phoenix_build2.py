"""Same as hw_phoenix_build.py but with qcsc-prefect's transpile_lucj_error_aware settings (seed 6538, optimization_level 3) and tunable error thresholds; prints requested vs realised alpha-beta pairs and the calibrated error of the couplers used.
usage: hw_phoenix_build2.py <frag_pickle> <out_prefix> <two_qubit_error_threshold> [readout_threshold=0.1] [n_reps=2] [backend=ibm_phoenix]"""

import collections
import json
import pickle
import sys
import time

import ffsim
import numpy as np
from ffsim.qiskit import generate_lucj_pass_manager
from qiskit import QuantumCircuit, QuantumRegister
from qiskit_ibm_runtime import QiskitRuntimeService

pkl, prefix, th2 = sys.argv[1], sys.argv[2], float(sys.argv[3])
thr = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1
n_reps = int(sys.argv[5]) if len(sys.argv) > 5 else 2
bname = sys.argv[6] if len(sys.argv) > 6 else "ibm_phoenix"
z = pickle.load(open(pkl, "rb"))
E = z["E"]
norb, nelec = E["n"], (E["ne_a"], E["ne_b"])
pairs_aa = [(p, p + 1) for p in range(norb - 1)]
pairs_ab = [(p, p) for p in range(0, norb, 4)]
pairs_bb = list(pairs_aa)
ucj = ffsim.UCJOpSpinUnbalanced.from_t_amplitudes(
    z["t2"], t1=z["t1"], n_reps=n_reps, interaction_pairs=(pairs_aa, pairs_ab, pairs_bb)
)
qubits = QuantumRegister(2 * norb, "q")
qc = QuantumCircuit(qubits)
qc.append(ffsim.qiskit.PrepareHartreeFockJW(norb, nelec), qubits)
qc.append(ffsim.qiskit.UCJOpSpinUnbalancedJW(ucj), qubits)
qc.measure_all()
svc = QiskitRuntimeService(name="open")
backend = svc.backend(bname)
pm, realized_ab = generate_lucj_pass_manager(
    backend,
    norb,
    "square",
    (pairs_aa, pairs_ab, pairs_bb),
    two_qubit_error_threshold=th2,
    readout_error_threshold=thr,
    optimization_level=3,
    seed_transpiler=6538,
)
isa = pm.run(qc)
edges = collections.Counter()
for inst in isa.data:
    if len(inst.qubits) == 2:
        edges[tuple(sorted(isa.find_bit(b).index for b in inst.qubits))] += 1
tgt = backend.target
err = {}
for e in edges:
    try:
        err[e] = tgt["cz"][e].error
    except Exception:
        try:
            err[e] = tgt["cz"][e[::-1]].error
        except Exception:
            err[e] = None
good = [v for v in err.values() if v is not None]
wavg = sum(edges[e] * err[e] for e in edges if err[e] is not None) / sum(
    edges[e] for e in edges if err[e] is not None
)
meas = [isa.find_bit(i.qubits[0]).index for i in isa.data if i.operation.name == "measure"]
ro = [tgt["measure"][(q,)].error for q in meas if tgt["measure"][(q,)].error is not None]
info = dict(
    two_qubit_error_threshold=th2,
    readout_error_threshold=thr,
    requested_ab=len(pairs_ab),
    realized_ab=len(realized_ab),
    cz=int(sum(edges.values())),
    couplers_used=len(edges),
    cz_depth=isa.depth(lambda i: len(i.qubits) == 2),
    depth=isa.depth(),
    cz_error_mean_over_couplers=float(np.mean(good)),
    cz_error_max=float(np.max(good)),
    cz_error_weighted_by_count=float(wavg),
    readout_error_mean=float(np.mean(ro)),
    readout_error_max=float(np.max(ro)),
    expected_fidelity_estimate=float(
        np.exp(-sum(edges[e] * err[e] for e in edges if err[e] is not None))
    ),
    measured_qubits=sorted(meas),
)
print(json.dumps({k: v for k, v in info.items() if k != "measured_qubits"}, indent=1))
print("realized ab pairs:", realized_ab)
pickle.dump(
    dict(isa=isa, info=info, norb=norb, nelec=nelec, realized_ab=realized_ab),
    open(prefix + "_isa.pkl", "wb"),
)
json.dump(info, open(prefix + "_build.json", "w"), indent=1)
