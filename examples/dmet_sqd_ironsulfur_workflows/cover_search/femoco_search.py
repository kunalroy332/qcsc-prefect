"""Partition search over the FeMoco fragment library (20 atom groups, blocks = connected group subsets solved with DMRG at several chemical potentials).
E(partition, mu) = ecore + sum_blocks (sum_p ep - 1/2 ec), N(partition, mu) = sum_blocks N_b(mu); the DMET energy at N = 113 is the linear interpolation between the two chemical
potentials that bracket 113 (partitions that do not bracket N=113 are reported as such, never extrapolated).
Because 20 groups have far too many partitions to enumerate, the search is stochastic: random exact covers by library blocks followed by simulated-annealing moves that merge two blocks, split a block,
or move one group between blocks; every visited bracketed partition is kept.  Cost = |E(113) - E_REF|.  NOTE: E_REF is the literature DMRG estimate (-22140.409107 Ha, arXiv:2601.04621), whose own error is not
known to the mHa level; a minimum over many partitions is selection-biased, so finalists must be re-evaluated at larger bond dimension before any claim.
usage: femoco_search.py <libdir> <max_block_orbitals> <max_embed_orbitals> <out.json> [n_steps] [seed] [min_blocks]"""

import glob
import json
import os
import pickle
import random
import sys
import time

import numpy as np

libdir, MAXB, MAXE, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
NSTEP = int(sys.argv[5]) if len(sys.argv) > 5 else 200000
SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 0
MINB = int(sys.argv[7]) if len(sys.argv) > 7 else 1
E_REF = float(os.environ.get("E_REF", "-22140.409107"))
NEL = 113.0
J = json.load(
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "femoco_groups20.json"))
)
NAMES = J["names"]
SIZES = [len(g) for g in J["groups"]]
NG = len(NAMES)
ECORE = (
    float(os.environ["ECORE"])
    if "ECORE" in os.environ
    else float(
        np.load(
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                os.environ.get("STATE_FILE", "femoco_state_bs7_235.npz"),
            )
        )["ecore"]
    )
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
print(
    f"library: {len(lib)} blocks started, {len(blocks)} usable (<= {MAXB} frag orbitals, embed <= {MAXE}), mu grid {MUS}",
    flush=True,
)
EV = {m: np.array([v[mu][0] for mu in MUS]) for m, v in blocks.items()}
NV = {m: np.array([v[mu][1] for mu in MUS]) for m, v in blocks.items()}
by_group = [[m for m in blocks if m >> i & 1] for i in range(NG)]
for i in range(NG):
    if not by_group[i]:
        sys.exit(f"no usable block contains group {NAMES[i]}")


def evaluate(part):
    e = ECORE + sum(EV[m] for m in part)
    n = sum(NV[m] for m in part)
    for k in range(len(MUS) - 1):
        if (n[k] - NEL) * (n[k + 1] - NEL) <= 0 and n[k] != n[k + 1]:
            w = (NEL - n[k]) / (n[k + 1] - n[k])
            return float(e[k] + w * (e[k + 1] - e[k])), float(MUS[k] + w * (MUS[k + 1] - MUS[k]))
    return None, None


def random_cover(rng, forbid=0):
    free = (1 << NG) - 1 & ~forbid
    part = []
    while free:
        g = rng.choice([i for i in range(NG) if free >> i & 1])
        cand = [m for m in by_group[g] if m & ~free == 0]
        w = [1.0 / (1 + bin(m).count("1")) for m in cand]
        m = rng.choices(cand, w)[0]
        part.append(m)
        free &= ~m
    return part


def neighbour(part, rng):
    p = list(part)
    r = rng.random()
    if r < 0.4 and len(p) > 1:  # merge two blocks
        a, b = rng.sample(range(len(p)), 2)
        m = p[a] | p[b]
        if m in blocks:
            p = [x for i, x in enumerate(p) if i not in (a, b)] + [m]
            return p
    if r < 0.7:  # re-cover the union of 2-3 random blocks
        k = min(len(p), rng.choice([2, 3]))
        idx = rng.sample(range(len(p)), k)
        u = 0
        for i in idx:
            u |= p[i]
        rest = [x for i, x in enumerate(p) if i not in idx]
        free = u
        new = []
        while free:
            g = rng.choice([i for i in range(NG) if free >> i & 1])
            cand = [m for m in by_group[g] if m & ~free == 0]
            m = rng.choice(cand)
            new.append(m)
            free &= ~m
        return rest + new
    a = rng.randrange(len(p))  # split a block into singles/smaller blocks
    if bin(p[a]).count("1") > 1:
        rest = [x for i, x in enumerate(p) if i != a]
        free = p[a]
        new = []
        while free:
            g = rng.choice([i for i in range(NG) if free >> i & 1])
            cand = [m for m in by_group[g] if m & ~free == 0 and m != p[a]] or [1 << g]
            m = rng.choice(cand)
            new.append(m)
            free &= ~m
        return rest + new
    return p


rng = random.Random(SEED)
seen = {}
t0 = time.time()
cur = random_cover(rng)
ce, cmu = evaluate(cur)
cost = lambda e: abs(e - E_REF) * 1e3 if e is not None else 1e6
cc = cost(ce)
T = 40.0
for step in range(NSTEP):
    T = 40.0 * (1 - step / NSTEP) + 0.5
    if os.environ.get("UNBIASED"):
        T = 1e12
    nb = neighbour(cur, rng)
    if len(nb) < MINB:
        continue
    key = tuple(sorted(nb))
    e, mu = evaluate(nb)
    if e is not None and key not in seen:
        seen[key] = (e, mu)
    c = cost(e)
    if c < cc or rng.random() < np.exp(-(c - cc) / T):
        cur, cc = nb, c
    if step % 50000 == 0:
        print(
            f"step {step} T={T:.1f} cost={cc:.2f} mHa, distinct bracketed partitions {len(seen)} ({time.time() - t0:.0f}s)",
            flush=True,
        )
res = sorted(
    (
        {
            "err_mha": (e - E_REF) * 1e3,
            "mu": mu,
            "n_blocks": len(k),
            "max_frag": max(
                bin(m).count("1") and sum(SIZES[i] for i in range(NG) if m >> i & 1) for m in k
            ),
            "max_embed": max(max(x[2] for x in blocks[m].values()) for m in k),
            "blocks": [[NAMES[i] for i in range(NG) if m >> i & 1] for m in k],
        }
        for k, (e, mu) in seen.items()
    ),
    key=lambda r: abs(r["err_mha"]),
)
np.savez(
    OUT.replace(".json", "_all.npz"),
    k=np.array([r["n_blocks"] for r in res]),
    err=np.array([r["err_mha"] for r in res]),
    maxfrag=np.array([r["max_frag"] for r in res]),
    maxembed=np.array([r["max_embed"] for r in res]),
)
json.dump(res[:2000], open(OUT, "w"), indent=0)
import collections

st = collections.defaultdict(list)
for r in res:
    st[r["n_blocks"]].append(r["err_mha"])
summ = {
    str(k): dict(
        n=len(v),
        median=float(np.median(v)),
        p10=float(np.percentile(v, 10)),
        p90=float(np.percentile(v, 90)),
        within1=int(sum(abs(x) < 1 for x in v)),
    )
    for k, v in sorted(st.items())
}
json.dump(summ, open(OUT.replace(".json", "_summary.json"), "w"), indent=1)
allerr = np.array([r["err_mha"] for r in res])
print(
    "ALL visited bracketed partitions: n=%d median %+.1f mHa, 10-90%% [%+.1f, %+.1f], |err|<1 mHa: %d (%.1f%%)"
    % (
        len(allerr),
        np.median(allerr),
        np.percentile(allerr, 10),
        np.percentile(allerr, 90),
        (abs(allerr) < 1).sum(),
        100 * (abs(allerr) < 1).mean(),
    )
)
for k, v in summ.items():
    print(
        "  %2s blocks: n=%5d median %+8.1f  [%+8.1f, %+8.1f]  within1=%d"
        % (k, v["n"], v["median"], v["p10"], v["p90"], v["within1"])
    )
print("distinct bracketed partitions:", len(res))
[
    print(
        "%+8.2f mHa  mu=%+.3f  blocks=%d  max_embed=%d  %s"
        % (
            r["err_mha"],
            r["mu"],
            r["n_blocks"],
            r["max_embed"],
            "|".join("".join(b) for b in r["blocks"]),
        )
    )
    for r in res[:10]
]
