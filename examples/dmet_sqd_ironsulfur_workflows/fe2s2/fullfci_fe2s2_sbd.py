"""FULL-FCI of the whole Fe2S2 model (20 orbitals, 15 alpha + 15 beta): every alpha string x every beta string = C(20,15)^2 = 15504^2 = 2.4e8 determinants, diagonalised by SBD (no embedding, no sampling,
no approximation) in the BS-UHF orbital frame. Gives the exact energy, RDMs, <S^2>, local moments for comparison with everything else. usage: fullfci_fe2s2_sbd.py <workdir>"""

import itertools
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

base = os.environ.get("FE2S2_DATA", os.path.dirname(os.path.abspath(__file__)) + "/")
meta = np.load(base + "fe2s2_redo_fragment_metadata.npz")
ERI = np.load(base + "fe2s2_full_eri.npy")
H1 = np.array(meta["full_system_h1e"])
ecore = float(meta["full_system_ecore"])
Ma, Mb = (
    np.load(base + "fe2s2_bsuhf_CORRECT_mo_a.npy"),
    np.load(base + "fe2s2_bsuhf_CORRECT_mo_b.npy"),
)  # 20x20: occupied first
n, na, nb = 20, 15, 15
t = lambda g, A, B: np.einsum("pqrs,pi,qj,rk,sl->ijkl", g, A, A, B, B, optimize=True)
h1a, h1b = Ma.T @ H1 @ Ma, Mb.T @ H1 @ Mb
eaa, eab, ebb = t(ERI, Ma, Ma), t(ERI, Ma, Mb), t(ERI, Mb, Mb)
work = Path(sys.argv[1])
work.mkdir(parents=True, exist_ok=True)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solver_job_helpers.py")).read()
ns = {}
for name in ("_write_dets_bin", "_write_uhf_fcidump"):
    ns2 = {}
    exec(
        "import numpy as np\nfrom pathlib import Path\n"
        + re.search(r"^def %s\(.*?(?=^def |\Z)" % name, src, re.S | re.M).group(0),
        ns2,
    )
    ns[name] = ns2[name]
ns["_write_uhf_fcidump"](
    work / "fcidump.txt",
    h1_a=h1a,
    h1_b=h1b,
    h2_aa=eaa,
    h2_ab=eab,
    h2_bb=ebb,
    norb=n,
    nelec=(na, nb),
    ecore=0.0,
)
strs = np.array(
    sorted(sum(1 << p for p in c) for c in itertools.combinations(range(n), na)), dtype=np.int64
)
ns["_write_dets_bin"](work / "adet.bin", strs, n, spin="a")
ns["_write_dets_bin"](work / "bdet.bin", strs, n, spin="b")
print("strings per spin", len(strs), " determinants %.3e" % (len(strs) ** 2), flush=True)
np.savez(
    work / "frame.npz",
    h1a=h1a,
    h1b=h1b,
    eaa=eaa,
    eab=eab,
    ebb=ebb,
    mo_a=Ma,
    mo_b=Mb,
    n_frag=20,
    ne_a=na,
    ne_b=nb,
    mu=0.0,
    frag=np.arange(20),
    emb_h1a=H1,
    emb_h1b=H1,
    emb_h1bare_a=H1,
    emb_h1bare_b=H1,
    emb_eaa=ERI,
    emb_eab=ERI,
    emb_ebb=ERI,
    ecore=ecore,
)
