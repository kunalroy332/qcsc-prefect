"""Spin-aligned candidate partitions for a FeMoco broken-symmetry state: groups whose local spin has the same sign are merged first (same-spin dimers, trimers, tetramers of Fe plus
same-sign ligand groups); groups with |Sz| below a threshold are 'neutral' and may join either side; opposite-sign groups are never put in one block.  Fixed number of blocks k.
usage: femoco_spin_candidates.py <state.npz> <out.json> <ks comma> <n_per_k> <max_embed> [sz_threshold]"""

import json
import random
import sys

import numpy as np

state, out, KS, NPK, MAXE = (
    sys.argv[1],
    sys.argv[2],
    [int(x) for x in sys.argv[3].split(",")],
    int(sys.argv[4]),
    int(sys.argv[5]),
)
THR = float(sys.argv[6]) if len(sys.argv) > 6 else 0.25
J = json.load(open("femoco_groups20.json"))
groups, names, W = J["groups"], J["names"], np.array(J["W"])
n = len(groups)
sizes = [len(g) for g in groups]
s = np.load(state)
na, nb = int(s["na"]), int(s["nb"])
oa, ob = s["mo_a"][:, :na], s["mo_b"][:, :nb]
Da, Db = oa @ oa.T, ob @ ob.T
sz = np.array([0.5 * sum(Da[o, o] - Db[o, o] for o in g) for g in groups])
sign = np.where(sz > THR, 1, np.where(sz < -THR, -1, 0))
print("local Sz:", " ".join(f"{names[i]}{sz[i]:+.2f}" for i in range(n)))
print(
    "classes: +",
    [names[i] for i in range(n) if sign[i] > 0],
    " -",
    [names[i] for i in range(n) if sign[i] < 0],
    " 0",
    [names[i] for i in range(n) if sign[i] == 0],
)


def embdim(mask):
    f = sorted(o for i in range(n) if mask >> i & 1 for o in groups[i])
    res = []
    for occ in (oa, ob):
        lam = np.linalg.svd(occ[f, :], compute_uv=False)
        x = lam**2
        res.append(int(((x > 1e-10) & (x < 1 - 1e-10)).sum()))
    return len(f) + max(res)


cache = {}


def ed(m):
    if m not in cache:
        cache[m] = embdim(m)
    return cache[m]


def bsign(m):
    ss = {sign[i] for i in range(n) if m >> i & 1 and sign[i] != 0}
    return None if len(ss) > 1 else (ss.pop() if ss else 0)


rng = random.Random(1)
out_c = {}
for k in KS:
    found = {}
    tries = 0
    while len(found) < NPK and tries < 3000:
        tries += 1
        blocks = [1 << i for i in range(n)]
        while len(blocks) > k:
            pairs = []
            for a in range(len(blocks)):
                for b in range(a + 1, len(blocks)):
                    m = blocks[a] | blocks[b]
                    if bsign(m) is None or ed(m) > MAXE:
                        continue
                    w = sum(
                        W[i, j]
                        for i in range(n)
                        if blocks[a] >> i & 1
                        for j in range(n)
                        if blocks[b] >> j & 1
                    ) / (bin(blocks[a]).count("1") * bin(blocks[b]).count("1"))
                    pairs.append((a, b, w + 1e-6))
            if not pairs:
                break
            a, b, _ = rng.choices(pairs, [p[2] ** 2 for p in pairs])[0]
            m = blocks[a] | blocks[b]
            blocks = [x for i, x in enumerate(blocks) if i not in (a, b)] + [m]
        if len(blocks) == k:
            found[tuple(sorted(blocks))] = 1
    out_c[k] = [
        dict(
            masks=list(key),
            blocks=[[names[i] for i in range(n) if m >> i & 1] for m in key],
            sizes=[sum(sizes[i] for i in range(n) if m >> i & 1) for m in key],
        )
        for key in found
    ]
    print(
        k,
        len(found),
        "candidates; max fragment orbitals",
        sorted({max(c["sizes"]) for c in out_c[k]}),
    )
json.dump(out_c, open(out, "w"), indent=0)
fr = sorted({m for k in out_c for c in out_c[k] for m in c["masks"]})
print("distinct fragments:", len(fr), " multi-group:", sum(1 for m in fr if bin(m).count("1") > 1))
