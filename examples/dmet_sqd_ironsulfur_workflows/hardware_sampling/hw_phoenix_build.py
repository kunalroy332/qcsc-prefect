"""Stage A (no QPU use): LUCJ circuit for one embedded Fe4S4 fragment, transpiled for ibm_phoenix (Nighthawk, square lattice) with ffsim's LUCJ pass manager.
usage: hw_phoenix_build.py <frag_pickle> <out_prefix> [backend=ibm_phoenix] [n_reps=2]
The pickle (E, mu, t1, t2, mo) comes from hw_build.py (UCCSD in the embedded semicanonical MO frame = the frame of fe4s4_sbd_saturation)."""

import json
import pickle
import sys
import time

import ffsim
import numpy as np
from ffsim.qiskit import PRE_INIT, generate_lucj_pass_manager
from qiskit import QuantumCircuit, QuantumRegister
from qiskit_ibm_runtime import QiskitRuntimeService

pkl, prefix = sys.argv[1], sys.argv[2]
bname = sys.argv[3] if len(sys.argv) > 3 else "ibm_phoenix"
n_reps = int(sys.argv[4]) if len(sys.argv) > 4 else 2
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
pm, layout = generate_lucj_pass_manager(
    backend, norb, "square", (pairs_aa, pairs_ab, pairs_bb), optimization_level=3
)
t0 = time.time()
isa = pm.run(qc)
ops = isa.count_ops()
info = dict(
    backend=bname,
    norb=norb,
    nelec=nelec,
    n_reps=n_reps,
    qubits_used=int(isa.num_qubits),
    depth=int(isa.depth()),
    two_qubit=int(sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx", "rzz"))),
    ops={k: int(v) for k, v in ops.items()},
    transpile_seconds=round(time.time() - t0, 1),
    physical_qubits_measured=sorted(
        int(isa.layout.final_index_layout()[i]) for i in range(2 * norb)
    )
    if isa.layout is not None
    else None,
)
print(json.dumps({k: v for k, v in info.items() if k != "physical_qubits_measured"}, indent=1))
pickle.dump(dict(isa=isa, info=info, norb=norb, nelec=nelec), open(prefix + "_isa.pkl", "wb"))
json.dump(info, open(prefix + "_build.json", "w"), indent=1)
