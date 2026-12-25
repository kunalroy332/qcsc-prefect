"""Exact analysis of the FeMoCo partition space from the fragment library (no sampling, no annealing).
A partition is an exact cover of the 20 atom groups by library blocks.  For every chemical potential mu the assembled quantities are additive over blocks:
    E(mu) = ecore + sum_blocks e_b(mu),      N(mu) = sum_blocks n_b(mu)
and the DMET energy at N = 113 is the linear interpolation between the two bracketing potentials.  We therefore
  (1) draw an UNBIASED random sample of partitions (uniform over exact covers, by dynamic-programming counting) and report the error distribution against the reference,
      by number of blocks and by the largest embedded problem (this is the honest baseline: it does not use the reference to choose partitions);
  (2) find, by exact dynamic programming over (covered set, block-size cap), the partitions with the smallest number of electrons deviating from 113 at a given mu (no reference used) -- optional.
usage: femoco_partition_stats.py <lib_dir> <max_block_orbitals> <max_embed_orbitals> <n_samples> <out.json> [seed]"""

import glob
import json
import os
import pickle
import random
import sys
import time
from functools import lru_cache

import numpy as np

libdir, MAXB, MAXE, NS, OUT = (
    sys.argv[1],
    int(sys.argv[2]),
    int(sys.argv[3]),
    int(sys.argv[4]),
    sys.argv[5],
)
SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 0
here = os.path.dirname(os.path.abspath(__file__))
E_REF = float(os.environ.get("E_REF", "-22140.409107"))
NEL = 113.0
J = json.load(open(os.path.join(here, "femoco_groups20.json")))
NAMES = J["names"]
SIZES = [len(g) for g in J["groups"]]
NG = len(NAMES)
ECORE = float(
    np.load(os.path.join(here, os.environ.get("STATE_FILE", "femoco_state_bs7_235.npz")))["ecore"]
)
lib = {}
for f in glob.glob(libdir + "/*.pkl"):
    t = pickle.load(open(f, "rb"))
    lib.setdefault(t["mask"], {})[t["mu"]] = (
        float(np.sum(t["ep"] - 0.5 * t["ec"])),
        float(np.sum(t["npop"])),
        t["n"],
    )
MUS = sorted({mu for v in lib.values() for mu in v})
blocks = {
    m: v
    for m, v in lib.items()
    if len(v) == len(MUS)
    and sum(SIZES[i] for i in range(NG) if m >> i & 1) <= MAXB
    and max(x[2] for x in v.values()) <= MAXE
}
print("usable blocks %d of %d; mu grid %s" % (len(blocks), len(lib), MUS), flush=True)
EV = {m: np.array([v[mu][0] for mu in MUS]) for m, v in blocks.items()}
NV = {m: np.array([v[mu][1] for mu in MUS]) for m, v in blocks.items()}
EMB = {m: max(x[2] for x in v.values()) for m, v in blocks.items()}
by_low = collections_ = {}
for m in blocks:
    by_low.setdefault((m & -m).bit_length() - 1, []).append(m)
FULL = (1 << NG) - 1


@lru_cache(None)
def count(rem):
    if rem == 0:
        return 1
    low = (rem & -rem).bit_length() - 1
    return sum(count(rem ^ m) for m in by_low.get(low, []) if m & rem == m)


def sample(rng):
    rem = FULL
    part = []
    while rem:
        low = (rem & -rem).bit_length() - 1
        opts = [m for m in by_low.get(low, []) if m & rem == m]
        w = [count(rem ^ m) for m in opts]
        m = rng.choices(opts, w)[0]
        part.append(m)
        rem ^= m
    return part


def evaluate(part):
    e = ECORE + sum(EV[m] for m in part)
    n = sum(NV[m] for m in part)
    for k in range(len(MUS) - 1):
        if (n[k] - NEL) * (n[k + 1] - NEL) <= 0 and n[k] != n[k + 1]:
            w = (NEL - n[k]) / (n[k + 1] - n[k])
            return float(e[k] + w * (e[k + 1] - e[k])), float(MUS[k] + w * (MUS[k + 1] - MUS[k]))
    return None, None


total = count(FULL)
print("exact covers of the 20 groups with these blocks: %.4e" % total, flush=True)
rng = random.Random(SEED)
t0 = time.time()
rows = []
seen = set()
nb = 0
while nb < NS and time.time() - t0 < 3000:
    p = sample(rng)
    key = tuple(sorted(p))
    nb += 1
    if key in seen:
        continue
    seen.add(key)
    e, mu = evaluate(p)
    rows.append(
        dict(
            blocks=list(key),
            k=len(key),
            bracketed=e is not None,
            err_mha=(e - E_REF) * 1e3 if e is not None else None,
            mu=mu,
            max_embed=max(EMB[m] for m in key),
            max_frag=max(sum(SIZES[i] for i in range(NG) if m >> i & 1) for m in key),
        )
    )
print(
    "drawn %d, distinct %d, bracketed %d (%.0fs)"
    % (nb, len(rows), sum(r["bracketed"] for r in rows), time.time() - t0),
    flush=True,
)
json.dump(
    dict(n_exact_covers=total, mus=MUS, n_usable_blocks=len(blocks), rows=rows), open(OUT, "w")
)
ok = [r for r in rows if r["bracketed"]]
err = np.array([r["err_mha"] for r in ok])
print(
    "unbiased sample: median error %+.1f mHa, 10-90%% [%+.1f, %+.1f], |err|<1.6 mHa: %d (%.2f%%)"
    % (
        np.median(err),
        *np.percentile(err, [10, 90]),
        (abs(err) < 1.6).sum(),
        100 * (abs(err) < 1.6).mean(),
    )
)
byk = {}
for r in ok:
    byk.setdefault(r["k"], []).append(r["err_mha"])
for k in sorted(byk):
    v = np.array(byk[k])
    print(
        "  %2d blocks: n=%6d median %+8.1f  spread(10-90) %6.1f  within1.6=%d"
        % (k, len(v), np.median(v), np.subtract(*np.percentile(v, [90, 10])), (abs(v) < 1.6).sum())
    )
