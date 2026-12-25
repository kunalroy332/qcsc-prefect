"""Grouping study for FeMoCo (corrected library): which way of putting the 20 atom groups into 4 blocks of <= 20 orbitals (embedding <= 40) converges best with the DMRG bond dimension?
Families (all blocks <= 20 orbitals; the sulfur/carbide/end groups are always split between two blocks by the exhaustive minimum of the exchange coupling that is cut):
  SA  spin-aligned irons:   {Fe up-spin x4} | {Fe down-spin x3 + Mo} | S-block A | S-block B      (up/down from the converged BS7-235 iron moments)
  EP  element-pure:         {Fe1-4} | {Fe5-7 + Mo} | S-block A | S-block B                        (the two cubanes, irons kept apart from sulfurs)
  CW  cubane-wise:          every S/C/E goes to the cubane (Fe1-4 side or Fe5-7+Mo side) it couples to most, each side then split in two blocks of <= 20 by minimum cut
  FS  iron + nearest S:     every S/C/E attached to the iron (or Mo) it couples to most, the 8 clusters merged into 4 blocks of <= 20 by exhaustive search for the minimum cut
  MS  molybdenum with sulfurs: Mo and the sulfurs/carbide/ends in two S-rich blocks, the 7 irons in two blocks of 20 and 15 (spin-mixed, by minimum cut)
  RND six random balanced 4-block partitions (baseline: is any chemical grouping better than chance?)
  G4  the generator's 4-block finalist (already computed)
usage: grouping_study.py <out.json>"""

import itertools
import json
import random
import sys

import numpy as np

here = "."
J = json.load(open("femoco_groups20.json"))
names = J["names"]
sizes = [len(g) for g in J["groups"]]
W = np.array(J["W"])
n = 20
ix = {nm: i for i, nm in enumerate(names)}
mask = lambda L: sum(1 << ix[x] if isinstance(x, str) else 1 << x for x in L)
S = lambda L: sum(sizes[ix[x] if isinstance(x, str) else x] for x in L)
cut = lambda blocks: sum(
    W[ix[a], ix[b]] for B1, B2 in itertools.combinations(blocks, 2) for a in B1 for b in B2
)
FE = ["Fe%d" % i for i in range(1, 8)]
REST = [nm for nm in names if nm not in FE and nm != "Mo"]  # S1-S9, C, E3, E2 (36 orbitals)
UP = ["Fe1", "Fe2", "Fe6", "Fe7"]
DOWN = ["Fe3", "Fe4", "Fe5"]  # BS7-235 moments: +3.9 +3.8 -3.7 -4.0 -3.7 +3.7 +3.7 for Fe1..Fe7


def best_split(items, fixed_blocks, cap, nblk):
    """split `items` (groups) among nblk new blocks of <= cap orbitals, minimising the cut of the full partition; exhaustive for nblk = 2"""
    best = None
    for r in range(1, len(items)):
        for A in itertools.combinations(items, r):
            B = [x for x in items if x not in A]
            if S(A) > cap or S(B) > cap:
                continue
            c = cut(fixed_blocks + [list(A), B])
            if best is None or c < best[0]:
                best = (c, [list(A), B])
    return best


P = {}
c, (A, B) = best_split(REST, [UP, DOWN + ["Mo"]], 20, 2)
P["SA"] = [UP, DOWN + ["Mo"], A, B]
c, (A, B) = best_split(REST, [FE[:4], FE[4:] + ["Mo"]], 20, 2)
P["EP"] = [FE[:4], FE[4:] + ["Mo"], A, B]
# CW: assign by coupling to the two sides
L, R = FE[:4], FE[4:] + ["Mo"]
sideL = [
    x for x in REST if W[ix[x], [ix[f] for f in L]].sum() >= W[ix[x], [ix[f] for f in R]].sum()
]
sideR = [x for x in REST if x not in sideL]
bL = best_split(L + sideL, [], 20, 2)
bR = best_split(R + sideR, [], 20, 2)
if bL and bR:
    P["CW"] = bL[1] + bR[1]
# FS: attach to the strongest iron/Mo then merge the 8 clusters by exhaustive search over 4-block groupings
centers = FE + ["Mo"]
clus = {c0: [c0] for c0 in centers}
for x in REST:
    clus[max(centers, key=lambda c0: W[ix[x], ix[c0]])].append(x)
cl = list(clus.values())
best = None
for assign in itertools.product(range(4), repeat=len(cl)):
    blocks = [[] for _ in range(4)]
    for k, a in enumerate(assign):
        blocks[a] += cl[k]
    if any(len(b) == 0 or S(b) > 20 for b in blocks):
        continue
    c = cut(blocks)
    if best is None or c < best[0]:
        best = (c, blocks)
if best:
    P["FS"] = best[1]
else:
    print(
        "FS: no assignment of the 8 iron/Mo clusters into 4 blocks of <= 20 orbitals exists; cluster sizes",
        {k: S(v) for k, v in clus.items()},
    )
# MS: Mo + sulfurs separated from irons: irons in two blocks (20 + 15) by min cut, Mo goes with a sulfur-rich block
bestms = None
for r in range(3, 5):
    for A in itertools.combinations(FE, r):
        Bf = [f for f in FE if f not in A]
        if S(A) > 20 or S(Bf) > 20:
            continue
        for C0, D0 in [(REST[:0], REST)]:
            sp = best_split(REST + ["Mo"], [list(A), Bf], 20, 2)
            if sp and (bestms is None or sp[0] < bestms[0]):
                bestms = (sp[0], [list(A), Bf] + sp[1])
if bestms:
    P["MS"] = bestms[1]
else:
    print("MS: no valid arrangement found")
# random balanced 4-block partitions with every block <= 20 orbitals
rng = random.Random(1)
r = 0
tries = 0
while r < 6 and tries < 200000:
    tries += 1
    order = names[:]
    rng.shuffle(order)
    blocks = [[] for _ in range(4)]
    ok = True
    for nm in order:
        opts = [b for b in blocks if S(b) + sizes[ix[nm]] <= 20]
        if not opts:
            ok = False
            break
        rng.choice(opts).append(nm)
    if ok and all(S(b) >= 14 for b in blocks):
        P["RND%d" % (r + 1)] = blocks
        r += 1
g4 = [c for c in json.load(open("part/finalists3.json"))["candidates"] if c["k"] == 4]
if g4:
    P["G4"] = g4[0]["blocks"]
out = {}
for k, blocks in P.items():
    assert sorted(sum(blocks, [])) == sorted(names), k
    out[k] = dict(
        blocks=[sorted(b, key=lambda x: ix[x]) for b in blocks],
        masks=[mask(b) for b in blocks],
        sizes=[S(b) for b in blocks],
        cut=float(cut(blocks)),
    )
    print(
        "%-5s sizes %-16s cut(exchange) %.4f   %s"
        % (k, out[k]["sizes"], out[k]["cut"], " | ".join("+".join(b) for b in out[k]["blocks"]))
    )
json.dump(out, open(sys.argv[1], "w"), indent=0)
