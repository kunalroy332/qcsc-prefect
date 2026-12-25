"""Frame files for the RDM step: for every (fragment, mu) store the embedded-UHF MO-frame Hamiltonian (identical to wf_inputs/frag_*.npz) together with the MO matrices and the
embedding-basis quantities needed to evaluate N_x, e_x, e_cross.  Built once, here, so the cluster never recomputes an orbital basis (SVD/eigenvector signs are platform dependent).
usage: make_frames.py <out_dir>   (run with ~/venvs/hw/bin/python from femoco/hardware)"""

import importlib.util
import os
import pickle
import sys
import types

import numpy as np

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
ecore = float(np.load(os.path.join(here, "fe4s4_bsuhf.npz"))["ecore"])
for mask in (3, 12):
    for mu in ("-0.0087", "0.0"):
        E = pickle.load(open("prod/m%d_mu%s_r2_frag.pkl" % (mask, mu), "rb"))["E"]
        muf = float(mu)
        ref = dmet.projected_reference(E, muf)
        E2 = dmet.to_mo_frame(E, muf, ref["mo"])
        w = np.load("wf_inputs/frag_%d_mu%s.npz" % (mask, mu))
        assert np.array_equal(w["h1a"], E2["h1_a"]) and np.array_equal(w["eab"], E2["eab"]), (
            "frame differs from the workflow input"
        )
        np.savez(
            "%s/frame_%d_mu%s.npz" % (out, mask, mu),
            h1a=E2["h1_a"],
            h1b=E2["h1_b"],
            eaa=E2["eaa"],
            eab=E2["eab"],
            ebb=E2["ebb"],
            mo_a=ref["mo"][0],
            mo_b=ref["mo"][1],
            n_frag=E["n_frag"],
            ne_a=E["ne_a"],
            ne_b=E["ne_b"],
            mu=muf,
            frag=np.array(E["frag"]),
            emb_h1a=E["h1_a"],
            emb_h1b=E["h1_b"],
            emb_h1bare_a=E["h1bare_a"],
            emb_h1bare_b=E["h1bare_b"],
            emb_eaa=E["eaa"],
            emb_eab=E["eab"],
            emb_ebb=E["ebb"],
            ecore=ecore,
        )
        print("mask %d mu %s: frame written (n=%d, n_frag=%d)" % (mask, mu, E["n"], E["n_frag"]))
