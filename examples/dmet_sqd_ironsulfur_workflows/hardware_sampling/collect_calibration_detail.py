"""Calibration of ibm_phoenix at the time of every stored hardware job: job timestamps, Qiskit version used for the submission, the calibration snapshot valid at the job's creation time
(backend.properties(datetime=...)), device-wide medians of T1, T2, readout error and CZ error, and the same quantities over the physical qubits and CZ pairs actually used by the transpiled circuit
(from the saved ISA circuit).  usage: collect_calibration.py <out json>"""

import datetime
import glob
import json
import os
import pickle
import statistics as st
import sys

from qiskit_ibm_runtime import QiskitRuntimeService

INST = {
    "NB": os.environ["QISKIT_IBM_INSTANCE"],
    "EDU": os.environ["QISKIT_IBM_INSTANCE"],
    "DEMO": os.environ["QISKIT_IBM_INSTANCE"],
}
svcs = {k: QiskitRuntimeService(name="open", instance=v) for k, v in INST.items()}
dirs_all = [
    ("prod_femoco", "FeMoco c3524 blocks"),
    ("prod", "[4Fe-4S] P1"),
    ("prod_r1", "[4Fe-4S] P1 (r1)"),
    ("prod_r1_1M", "[4Fe-4S] P1 (1M)"),
    ("prod_fe4s4_s1", "[4Fe-4S] s1"),
    ("prod_fe2s2", "[2Fe-2S] atom-intact"),
    ("../../halves_run", "[2Fe-2S] halves"),
    ("prod_t1384_phx2", "FeMoco block 524297"),
]
props_cache = {}


def props(svc, backend, t):
    key = (id(svc), t.replace(minute=0, second=0, microsecond=0))
    if key not in props_cache:
        props_cache[key] = backend.properties(datetime=t)
    return props_cache[key]


def stats(p, qubits, edges):
    def get(f, q):
        try:
            return f(q)
        except Exception:
            return None

    t1 = [x * 1e6 for x in (get(p.t1, q) for q in qubits) if x is not None]
    t2 = [x * 1e6 for x in (get(p.t2, q) for q in qubits) if x is not None]
    ro = [x for x in (get(p.readout_error, q) for q in qubits) if x is not None]
    cz = []
    for a, b in edges:
        try:
            cz.append(p.gate_error("cz", [a, b]))
        except Exception:
            pass
    med = lambda v: st.median(v) if v else None
    mean = lambda v: st.mean(v) if v else None
    return dict(
        n_qubits=len(qubits),
        n_with_T1=len(t1),
        n_with_readout=len(ro),
        n_cz_pairs=len(edges),
        n_cz_with_error=len(cz),
        T1_us_median=med(t1),
        T2_us_median=med(t2),
        readout_error_median=med(ro),
        readout_error_mean=mean(ro),
        cz_error_median=med(cz),
        cz_error_mean=mean(cz),
        cz_error_max=max(cz) if cz else None,
    )


dirs = [("prod_t1384_phx2", "FeMoco block 524297"), ("prod_femoco", "FeMoco c3524 blocks")]
import numpy as np

out = []
seen = set()
for d, lab in dirs:
    for f in sorted(glob.glob(d + "/*_job.json")):
        r = json.load(open(f))
        jid = r["job_id"]
        job = None
        for k, s_ in svcs.items():
            try:
                job = s_.job(jid)
                svc = s_
                break
            except Exception:
                pass
        if job is None:
            continue
        b = job.backend()
        m = job.metrics()
        ts = m["timestamps"]
        created = datetime.datetime.fromisoformat(ts["created"].replace("Z", "+00:00"))
        p = b.properties(datetime=created)
        ct = p.last_update_date.isoformat()
        isa = pickle.load(open(f.replace("_job.json", "_isa.pkl"), "rb"))
        used = set()
        ed = set()
        for ins in isa.data:
            qs = [isa.find_bit(q).index for q in ins.qubits]
            if ins.operation.name in ("barrier", "delay"):
                continue
            used.update(qs)
            if ins.operation.name == "cz":
                ed.add(tuple(sorted(qs)))

        def g(fn, q):
            try:
                return fn(q)
            except Exception:
                return None

        qd = {}
        for q in range(len(p.qubits)):
            qd[q] = dict(
                T1_us=(g(p.t1, q) or 0) * 1e6 or None,
                T2_us=(g(p.t2, q) or 0) * 1e6 or None,
                readout_error=g(p.readout_error, q),
                prob_meas0_prep1=g(lambda x: p.qubit_property(x, "prob_meas0_prep1")[0], q),
                prob_meas1_prep0=g(lambda x: p.qubit_property(x, "prob_meas1_prep0")[0], q),
                sx_error=g(lambda x: p.gate_error("sx", [x]), q),
                frequency_GHz=g(lambda x: p.qubit_property(x, "frequency")[0] / 1e9, q),
                used=q in used,
            )
        cz = {}
        for a_, b_ in [tuple(c) for c in b.coupling_map.get_edges() if c[0] < c[1]]:
            e = None
            try:
                e = p.gate_error("cz", [a_, b_])
            except Exception:
                pass
            cz["%d-%d" % (a_, b_)] = dict(
                error=e,
                length_ns=g(lambda x: p.gate_length("cz", [a_, b_]) * 1e9, 0),
                used=(a_, b_) in ed,
            )
        key = (lab, ct)
        rec = dict(
            group=lab,
            tag=r.get("tag"),
            job_id=jid,
            backend=b.name,
            created=ts["created"],
            calibration_time=ct,
            qubits=qd,
            cz=cz,
        )
        if key in seen:
            rec.pop("qubits")
            rec.pop("cz")
            rec["same_snapshot_as_previous"] = True
        seen.add(key)
        out.append(rec)
        print(lab, r.get("tag"), ct, len(used), len(ed), flush=True)
json.dump(out, open(sys.argv[1], "w"))
