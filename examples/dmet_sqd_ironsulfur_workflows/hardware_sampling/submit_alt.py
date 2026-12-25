"""Submit already-transpiled FeMoCo block circuits (<dir>/*_isa.pkl) to ibm_phoenix on a chosen Runtime instance, with the same sampler options as hw_phoenix_femoco.py.
usage: submit_alt.py <dir> <instance CRN> [--shots N]   writes <dir>/<tag>_job.json (job id, instance, options)"""

import glob
import json
import os
import pickle
import sys
import time

from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

d, crn = sys.argv[1], sys.argv[2]
shots = int(sys.argv[sys.argv.index("--shots") + 1]) if "--shots" in sys.argv else 1_000_000
svc = QiskitRuntimeService(name="open", instance=crn)
backend = svc.backend("ibm_phoenix")
print(
    "instance",
    svc.usage()["instance_id"][-40:],
    "| phoenix pending",
    backend.status().pending_jobs,
    flush=True,
)
for f in sorted(glob.glob(os.path.join(d, "*_isa.pkl"))):
    tag = os.path.basename(f)[:-8]
    jf = os.path.join(d, tag + "_job.json")
    if os.path.exists(jf):
        print("skip", tag)
        continue
    isa = pickle.load(open(f, "rb"))
    info = (
        json.load(open(os.path.join(d, tag + "_info.json")))
        if os.path.exists(os.path.join(d, tag + "_info.json"))
        else {}
    )
    sm = SamplerV2(mode=backend)
    sm.options.default_shots = shots
    sm.options.dynamical_decoupling.enable = True
    sm.options.dynamical_decoupling.sequence_type = "XpXm"
    sm.options.twirling.enable_gates = True
    sm.options.twirling.enable_measure = True
    job = sm.run([isa])
    mask = int(tag.split("_")[1][1:])
    mu = tag.split("_")[2][2:]
    rec = dict(
        tag=tag,
        mask=mask,
        mu=mu,
        shots=shots,
        job_id=job.job_id(),
        instance=crn,
        gate_twirling=True,
        measure_twirling=True,
        dd="XpXm",
        reset_mitigation=True,
        submitted=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    json.dump(rec, open(jf, "w"), indent=1)
    print("SUBMITTED", tag, job.job_id(), flush=True)
