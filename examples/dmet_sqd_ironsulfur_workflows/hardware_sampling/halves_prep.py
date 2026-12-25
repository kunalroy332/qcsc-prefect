"""[2Fe-2S] contiguous-halves hardware fragments: for every saved circuit (frag.pkl: embedding E, chemical potential, UCCSD amplitudes, the semicanonical MOs the circuit was built in) write
  fcidump (UHF, interleaved, ecore = 0) in the MO frame the shots were measured in, and frame.npz in the layout the assembly reads, plus the exact FCI energy of the embedded problem as a check.
usage: halves_prep.py <dir with *_frag.pkl and *_kept_counts.npz> <f2cum dir> <out dir>"""

import glob
import os
import pickle
import sys
import time

import numpy as np
from pyscf.fci import direct_uhf

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import block_recovery as BR

src, f2dir, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
meta = np.load(os.path.join(f2dir, "fe2s2_redo_fragment_metadata.npz"))
ecore_full = float(meta["full_system_ecore"])
t4 = lambda g, A, B: np.einsum("pqrs,pi,qj,rk,sl->ijkl", g, A, A, B, B, optimize=True)
for pk in sorted(glob.glob(os.path.join(src, "*_frag.pkl"))):
    Z = pickle.load(open(pk, "rb"))
    E, mu, (Ma, Mb) = Z["E"], Z["mu"], [np.asarray(m) for m in Z["mo"]]
    tag = os.path.basename(pk)[:-9]
    nf, n = E["n_frag"], E["n"]
    ha, hb = E["h1_a"].copy(), E["h1_b"].copy()
    ha[:nf, :nf] -= mu * np.eye(nf)
    hb[:nf, :nf] -= mu * np.eye(nf)
    h1a, h1b, eaa, eab, ebb = (
        Ma.T @ ha @ Ma,
        Mb.T @ hb @ Mb,
        t4(E["eaa"], Ma, Ma),
        t4(E["eab"], Ma, Mb),
        t4(E["ebb"], Mb, Mb),
    )
    na, nb = E["ne_a"], E["ne_b"]
    open(os.path.join(out, tag + ".fcidump"), "w").write(
        "\n".join(BR.uhf_fcidump_lines(h1a, h1b, eaa, eab, ebb, n, (na, nb), ecore=0.0)) + "\n"
    )
    np.savez(
        os.path.join(out, tag + "_frame.npz"),
        h1a=h1a,
        h1b=h1b,
        eaa=eaa,
        eab=eab,
        ebb=ebb,
        mo_a=Ma,
        mo_b=Mb,
        n_frag=nf,
        ne_a=na,
        ne_b=nb,
        mu=mu,
        frag=np.array(E["frag"]),
        emb_h1a=E["h1_a"],
        emb_h1b=E["h1_b"],
        emb_h1bare_a=E["h1bare_a"],
        emb_h1bare_b=E["h1bare_b"],
        emb_eaa=E["eaa"],
        emb_eab=E["eab"],
        emb_ebb=E["ebb"],
        ecore=ecore_full,
        coeffs_a=E["coeffs_a"],
        coeffs_b=E["coeffs_b"],
    )
    t0 = time.time()
    e, _ = direct_uhf.kernel(
        (h1a, h1b), (eaa, eab, ebb), n, (na, nb), nroots=1, max_cycle=300, conv_tol=1e-9
    )
    np.save(os.path.join(out, tag + "_fci.npy"), np.array([e]))
    print(
        "%-22s n=%d (%d,%d) frag %s | FCI of the embedded problem (no ecore) %.8f  [%.0f s]"
        % (tag, n, na, nb, sorted(int(i) for i in E["frag"])[:3] + ["..."], e, time.time() - t0),
        flush=True,
    )
