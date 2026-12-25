"""Inputs for the qcsc-prefect SBD recovery workflow (algorithms/sbd, quantum_source="saved"):
  frag_<mask>_mu<mu>.npz : spin-resolved fragment Hamiltonian in the embedded-UHF MO frame (the frame of the circuit and of fe4s4_sbd_saturation), keys
                           h1a h1b eaa eab ebb (chemist notation) t2aa t2ab t2bb na nb norb
  pool_<mask>_mu<mu>_r<reps>.npz : packed_bits / num_bits of the reset-mitigated Phoenix shots (bit i of the 2*norb-bit integer = qubit i; alpha = low norb bits, beta = high norb bits)
usage: make_wf_inputs.py <out_dir>   (run with ~/venvs/hw/bin/python from femoco/hardware)"""

import glob
import importlib.util
import json
import os
import pickle
import sys
import types

import numpy as np
from qiskit.primitives import BitArray

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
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
for mask in (3, 12):
    for mu in ("-0.0087", "0.0"):
        z = pickle.load(open("prod/m%d_mu%s_r2_frag.pkl" % (mask, mu), "rb"))
        E = z["E"]
        muf = float(mu)
        ref = dmet.projected_reference(E, muf)
        E2 = dmet.to_mo_frame(E, muf, ref["mo"])
        t2 = z["t2"]
        norb, na, nb = E["n"], E["ne_a"], E["ne_b"]
        np.savez(
            "%s/frag_%d_mu%s.npz" % (out, mask, mu),
            h1a=E2["h1_a"],
            h1b=E2["h1_b"],
            eaa=E2["eaa"],
            eab=E2["eab"],
            ebb=E2["ebb"],
            t2aa=t2[0],
            t2ab=t2[1],
            t2bb=t2[2],
            na=na,
            nb=nb,
            norb=norb,
        )
        for reps, d in ((2, "prod"), (1, "prod_r1")):
            c = np.load("%s/m%d_mu%s_r%d_kept_counts.npz" % (d, mask, mu, reps))
            A, B, C = c["alpha"], c["beta"], c["counts"]
            counts = {
                format(int(a) | (int(b) << norb), "0%db" % (2 * norb)): int(n)
                for a, b, n in zip(A, B, C)
            }
            ba = BitArray.from_counts(counts, num_bits=2 * norb)
            np.savez(
                "%s/pool_%d_mu%s_r%d.npz" % (out, mask, mu, reps),
                packed_bits=ba.array,
                num_bits=np.array([2 * norb]),
            )
            print(
                "mask %d mu %s reps %d: %d shots, %d bits"
                % (mask, mu, reps, ba.num_shots, 2 * norb),
                flush=True,
            )
