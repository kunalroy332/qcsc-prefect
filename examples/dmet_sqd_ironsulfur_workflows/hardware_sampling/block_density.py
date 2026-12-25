"""Per-block electron and spin density from stored RDMs, back-rotated to the embedding basis.
For every block: orbital-resolved charge (alpha+beta) and spin density (alpha-beta) of the FRAGMENT orbitals, N, Sz, <S^2> of the block, plus the same for the mean-field (UHF) determinant of the embedding.
usage: block_density.py <out.json> <label=dir> [<label=dir> ...]   (dir holds frame.npz and the SBD RDM bins)   env PYTHONPATH must contain rdmlib (sqd_observables.py)"""

import json
import os
import sys

import numpy as np
from dmet_sqd.assembly import observables as Q

out = sys.argv[1]
res = {}
for arg in sys.argv[2:]:
    lab, d = arg.split("=", 1)
    if not (os.path.exists(d + "/frame.npz") and os.path.exists(d + "/2pRDM_block3.bin")):
        res[lab] = dict(error="missing")
        continue
    f = np.load(d + "/frame.npz")
    n = f["h1a"].shape[0]
    nf = int(f["n_frag"])
    d1, d2 = Q.read_sbd_rdms(d, n)
    d1e, d2e = Q.back_rotate(d1, d2, (f["mo_a"], f["mo_b"]))
    ga, gb = np.diag(d1e[0]), np.diag(d1e[1])
    o = Q.observables(d1e, d2e)
    Ca, Cb = f["mo_a"][:, : int(f["ne_a"])], f["mo_b"][:, : int(f["ne_b"])]
    ua, ub = (
        np.diag(Ca @ Ca.T),
        np.diag(Cb @ Cb.T),
    )  # the UHF determinant of the same embedding (starting point)
    res[lab] = dict(
        n=n,
        nfrag=nf,
        frag=[int(i) for i in f["frag"]],
        charge=(ga + gb)[:nf].tolist(),
        spin=(ga - gb)[:nf].tolist(),
        charge_uhf=(ua + ub)[:nf].tolist(),
        spin_uhf=(ua - ub)[:nf].tolist(),
        bath_charge=float((ga + gb)[nf:].sum()),
        N_frag=float((ga + gb)[:nf].sum()),
        Sz_frag=float(0.5 * (ga - gb)[:nf].sum()),
        s2=o["s2"],
        sz=o["sz"],
        energy_from_rdm=o.get("energy_from_rdm"),
    )
    print(
        lab,
        "n=%d nf=%d N_frag=%.3f Sz_frag=%+.3f <S2>=%.3f"
        % (n, nf, res[lab]["N_frag"], res[lab]["Sz_frag"], o["s2"]),
    )
json.dump(res, open(out, "w"), indent=1)
