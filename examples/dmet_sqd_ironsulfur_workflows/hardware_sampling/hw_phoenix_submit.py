"""Stage B: submit the transpiled LUCJ circuit to IBM hardware (SamplerV2, job mode). Uses the saved account 'open' in ~/.qiskit/qiskit-ibm.json (token never printed).
usage: hw_phoenix_submit.py <prefix> <shots> [backend=ibm_phoenix]"""

import json
import pickle
import sys
import time

from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

prefix, shots = sys.argv[1], int(sys.argv[2])
bname = sys.argv[3] if len(sys.argv) > 3 else "ibm_phoenix"
z = pickle.load(open(prefix + "_isa.pkl", "rb"))
svc = QiskitRuntimeService(name="open")
backend = svc.backend(bname)
sampler = SamplerV2(mode=backend)
sampler.options.default_shots = shots
sampler.options.dynamical_decoupling.enable = True
sampler.options.dynamical_decoupling.sequence_type = "XpXm"
sampler.options.twirling.enable_gates = False
sampler.options.twirling.enable_measure = True
job = sampler.run([z["isa"]])
rec = dict(
    job_id=job.job_id(),
    backend=bname,
    shots=shots,
    submitted=time.strftime("%Y-%m-%d %H:%M:%S"),
    norb=z["norb"],
    nelec=z["nelec"],
    info=z["info"],
)
json.dump(rec, open(prefix + "_job.json", "w"), indent=1)
print("submitted", rec["job_id"], bname, shots, "shots")
