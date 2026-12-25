"""Bath-size convergence with a DMRG fragment solver (spin-dependent embedding), Fe2S2 halves: add k = 0..5 environment core orbitals (ranked by CCSD-density coupling) to the
mean-field Schmidt bath; k=5 is the full 20-orbital system. Each (k, fragment) at two chemical potentials so the DMET energy can be interpolated to N = 30 exactly.
usage: bathsize_job.py <task 1..24>"""

import os
import pickle
import sys
import time

import numpy as np

sys.argv_task = int(sys.argv[1])
import augmented_bath as A
from dmet_sqd.embedding import pipeline as D
from dmet_sqd.solvers import dmrg_fragment as DF

KS, MUS, FR = (0, 1, 2, 3, 4, 5), (-0.007, 0.0), (list(range(10)), list(range(10, 20)))
TASKS = [(k, kk, mu) for k in KS for kk in (0, 1) for mu in MUS]
k, kk, mu = TASKS[sys.argv_task - 1]
E = (
    A.embed_aug(FR[kk], k, "best", ctype="core")
    if k > 0
    else A.embed_aug(FR[kk], 0, "best", ctype="core")
)
n, nel = E["n"], (E["ne_a"], E["ne_b"])
ha, hb = D.solve_hf(E, 0.0)[1:] if False else (None, None)
nf = E["n_frag"]
h1a, h1b = E["h1_a"].copy(), E["h1_b"].copy()
h1a[:nf, :nf] -= mu * np.eye(nf)
h1b[:nf, :nf] -= mu * np.eye(nf)
t0 = time.time()
e, d1, d2, _ = DF.solve_dmrg(
    (h1a, h1b), (E["eaa"], E["eab"], E["ebb"]), n, nel, bond_dim=int(os.environ.get("BOND", "800"))
)
t = D.fragment_terms(E, d1, d2)
t.update(k=k, frag=kk, mu=mu, n=n, nel=nel, e_frag=e, seconds=time.time() - t0)
os.makedirs("bs_out", exist_ok=True)
pickle.dump(t, open(f"bs_out/k{k}_f{kk}_mu{mu}.pkl", "wb"))
print(
    f"k={k} frag{kk} mu={mu}: n={n} nel={nel} E={e:.8f} n_frag={t['n_frag']:.4f} ({t['seconds']:.0f}s)",
    flush=True,
)
