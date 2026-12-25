"""Fetch a finished SamplerV2 job, save the RAW bitstring counts (npz: packed alpha/beta integers + counts) and print sector statistics.
usage: hw_phoenix_fetch.py <prefix>   (needs <prefix>_job.json from hw_phoenix_submit.py)"""

import json
import sys
from collections import Counter

import numpy as np
from qiskit_ibm_runtime import QiskitRuntimeService

prefix = sys.argv[1]
rec = json.load(open(prefix + "_job.json"))
norb = rec["norb"]
na, nb = rec["nelec"]
svc = QiskitRuntimeService(name="open")
job = svc.job(rec["job_id"])
res = job.result()
pub = res[0]
meas = pub.data.meas if hasattr(pub.data, "meas") else list(pub.data.values())[0]
counts = meas.get_counts()
total = sum(counts.values())
A, B, C = [], [], []
for s, c in counts.items():
    bits = s[::-1]  # qubit i = character i of the reversed string (qiskit little-endian)
    a = sum(1 << i for i in range(norb) if bits[i] == "1")
    b = sum(1 << i for i in range(norb) if bits[norb + i] == "1")
    A.append(a)
    B.append(b)
    C.append(c)
A, B, C = np.array(A, dtype=np.int64), np.array(B, dtype=np.int64), np.array(C, dtype=np.int64)
pc = np.vectorize(lambda x: bin(int(x)).count("1"))
ina = pc(A) == na
inb = pc(B) == nb
both = ina & inb
np.savez(
    prefix + "_rawcounts.npz",
    alpha=A,
    beta=B,
    counts=C,
    norb=norb,
    nelec=np.array([na, nb]),
    job_id=rec["job_id"],
)
meta = job.metrics() if hasattr(job, "metrics") else {}
st = dict(
    job_id=rec["job_id"],
    shots=int(total),
    unique_bitstrings=int(len(counts)),
    frac_alpha_in_sector=float(C[ina].sum() / total),
    frac_beta_in_sector=float(C[inb].sum() / total),
    frac_both_in_sector=float(C[both].sum() / total),
    unique_in_sector=int(both.sum()),
    usage_seconds=(meta.get("usage", {}) or {}).get("quantum_seconds")
    if isinstance(meta, dict)
    else None,
)
json.dump(st, open(prefix + "_stats.json", "w"), indent=1)
print(json.dumps(st, indent=1))
o = np.argsort(-C)[:10]
print("top bitstrings (alpha|beta as occupations, count, in-sector):")
for i in o:
    print(
        "  a=%s b=%s  n=%d  (alpha e=%d beta e=%d)"
        % (
            format(int(A[i]), "0%db" % norb),
            format(int(B[i]), "0%db" % norb),
            C[i],
            bin(int(A[i])).count("1"),
            bin(int(B[i])).count("1"),
        )
    )
hf_a, hf_b = (1 << na) - 1, (1 << nb) - 1
m = (A == hf_a) & (B == hf_b)
print("Hartree-Fock determinant counted %d times (%.3f%%)" % (C[m].sum(), 100 * C[m].sum() / total))
