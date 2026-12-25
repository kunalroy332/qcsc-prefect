"""Fetch a finished production job (Runtime instance read from the job record when present): save RAW bitstring counts (all shots) and the reset-mitigated counts (shots whose 'test' register is all zeros), print sector statistics.
usage: hw_phoenix_fetch2.py <prod_dir>"""

import glob
import json
import os
import sys

import numpy as np
from qiskit_ibm_runtime import QiskitRuntimeService

d = sys.argv[1]
allst = []
_svc = {}


def service(rec):
    inst = rec.get(
        "instance"
    )  # jobs of block 524297 on ibm_chicago live on a named Runtime instance
    if inst not in _svc:
        _svc[inst] = (
            QiskitRuntimeService(name="open", instance=inst)
            if inst
            else QiskitRuntimeService(name="open")
        )
    return _svc[inst]


pc = np.vectorize(lambda x: bin(int(x)).count("1"))


def pack(bits, norb):
    s = bits[::-1]
    a = sum(1 << i for i in range(norb) if s[i] == "1")
    b = sum(1 << i for i in range(norb) if s[norb + i] == "1")
    return a, b


for jf in sorted(glob.glob(os.path.join(d, "*_job.json"))):
    rec = json.load(open(jf))
    tag = rec["tag"]
    out = os.path.join(d, tag)
    if os.path.exists(out + "_stats.json"):
        allst.append(json.load(open(out + "_stats.json")))
        continue
    job = service(rec).job(rec["job_id"])
    st = job.status()
    st = st if isinstance(st, str) else st.name
    if st != "DONE":
        print(tag, st)
        continue
    pub = job.result()[0]
    norb = rec["norb"]
    na, nb = rec["nelec"]
    meas, test = pub.data.meas, pub.data.test
    mask = (
        test.bitcount() == 0
    )  # reset-mitigation: keep shots whose initial (test) measurement is all zeros
    sets = {"all": meas.get_counts(), "kept": meas.get_bitstrings(mask)}
    from collections import Counter

    kept = Counter(sets["kept"])
    res = {
        "tag": tag,
        "job_id": rec["job_id"],
        "norb": norb,
        "nelec": [na, nb],
        "shots_requested": rec["shots"],
        "shots_raw": int(meas.num_shots),
        "shots_kept_reset": int(mask.sum()),
        "gate_twirling": rec.get("gate_twirling"),
        "cz": rec["cz"],
        "depth": rec["depth"],
    }
    for name, counts in (("all", sets["all"]), ("kept", kept)):
        A, B, C = [], [], []
        for s, c in counts.items():
            a, b = pack(s, norb)
            A.append(a)
            B.append(b)
            C.append(c)
        A, B, C = (
            np.array(A, dtype=np.int64),
            np.array(B, dtype=np.int64),
            np.array(C, dtype=np.int64),
        )
        tot = C.sum()
        both = (pc(A) == na) & (pc(B) == nb)
        hf = (A == (1 << na) - 1) & (B == (1 << nb) - 1)
        res[name] = dict(
            shots=int(tot),
            unique=int(len(C)),
            frac_both_in_sector=float(C[both].sum() / tot) if tot else 0.0,
            hf_counts=int(C[hf].sum()),
            top=[
                [format(int(A[i]), "0%db" % norb), format(int(B[i]), "0%db" % norb), int(C[i])]
                for i in np.argsort(-C)[:5]
            ],
        )
        np.savez(
            out + "_%s_counts.npz" % name,
            alpha=A,
            beta=B,
            counts=C,
            norb=norb,
            nelec=np.array([na, nb]),
            job_id=rec["job_id"],
        )
    m = job.metrics()
    res["quantum_seconds"] = (
        (m.get("usage", {}) or {}).get("quantum_seconds") if isinstance(m, dict) else None
    )
    json.dump(res, open(out + "_stats.json", "w"), indent=1)
    allst.append(res)
    print(
        "%-18s norb=%2d raw=%7d kept(reset)=%7d (%.1f%%) in-sector raw %.3f kept %.3f | unique raw %d kept %d | HF raw %d kept %d | QPU %ss"
        % (
            tag.replace("_r2", ""),
            norb,
            res["shots_raw"],
            res["shots_kept_reset"],
            100 * res["shots_kept_reset"] / max(res["shots_raw"], 1),
            res["all"]["frac_both_in_sector"],
            res["kept"]["frac_both_in_sector"],
            res["all"]["unique"],
            res["kept"]["unique"],
            res["all"]["hf_counts"],
            res["kept"]["hf_counts"],
            res["quantum_seconds"],
        )
    )
json.dump(allst, open(os.path.join(d, "ALL_stats.json"), "w"), indent=1)
