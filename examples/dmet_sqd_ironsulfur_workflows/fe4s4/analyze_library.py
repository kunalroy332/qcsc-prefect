"""Assemble every partition of the 10 Fe4S4 atom groups into library blocks, interpolate each to N=54, and summarise trends."""

import collections
import glob
import json
import os
import pickle

import numpy as np

d = np.load("fe4s4_bsuhf.npz")
ecore = float(d["ecore"])
E_REF = float(os.environ.get("E_REF", "-327.246726"))
NEL = 54.0
GROUPS = [
    [2, 3, 4, 5, 6],
    [7, 8, 9, 10, 11],
    [24, 25, 26, 27, 28],
    [29, 30, 31, 32, 33],
    [12, 13, 16],
    [14, 15, 17],
    [18, 20, 21],
    [19, 22, 23],
    [0, 1],
    [34, 35],
]
NAMES = ["Fe1", "Fe2", "Fe3", "Fe4", "S1", "S2", "S3", "S4", "T0", "T3"]
SIZES = [len(g) for g in GROUPS]
lib = collections.defaultdict(dict)
for f in glob.glob(os.environ.get("LIBDIR", "lib_out") + "/*.pkl"):
    t = pickle.load(open(f, "rb"))
    lib[t["mask"]][t["mu"]] = (
        float(np.sum(t["ep"] - 0.5 * t["ec"])),
        float(np.sum(t["npop"])),
        t["n"],
    )
MUS = sorted({mu for v in lib.values() for mu in v})
full = {m for m, v in lib.items() if len(v) == len(MUS)}
print(f"library blocks complete: {len(full)} of {len(lib)} started; chemical potentials {MUS}")
parts = []


def rec(mask, blocks):
    if mask == 0:
        parts.append(tuple(blocks))
        return
    low = mask & -mask
    rest = mask ^ low
    sub = rest
    while True:
        blk = low | sub
        if blk in full:
            rec(mask ^ blk, blocks + [blk])
        if sub == 0:
            break
        sub = (sub - 1) & rest


rec((1 << 10) - 1, [])
print(len(parts), "partitions assemble from complete blocks")
rows = []
for p in parts:
    pts = sorted(
        (sum(lib[b][mu][1] for b in p), (ecore + sum(lib[b][mu][0] for b in p) - E_REF) * 1e3)
        for mu in MUS
    )
    ns = [x[0] for x in pts]
    es = [x[1] for x in pts]
    if ns[0] <= NEL <= ns[-1]:
        rows.append((float(np.interp(NEL, ns, es)), p, max(lib[b][MUS[0]][2] for b in p)))
print(f"{len(rows)} partitions bracket N=54")


def label(p):
    return " | ".join("+".join(NAMES[i] for i in range(10) if b >> i & 1) for b in p)


rows.sort(key=lambda r: abs(r[0]))
e = np.array([r[0] for r in rows])
print(
    f"overall: median error {np.median(e):+.1f}, median |err| {np.median(abs(e)):.1f}; within 10 mHa: {int((abs(e) < 10).sum())}, within 25: {int((abs(e) < 25).sum())}"
)
byk = collections.defaultdict(list)
for v, p, emb in rows:
    byk[len(p)].append(v)
print("by number of fragments (median signed error, median |err|, n):")
for k in sorted(byk):
    print(
        f"  {k:2d} fragments: {np.median(byk[k]):+8.1f}  {np.median(np.abs(byk[k])):7.1f}  n={len(byk[k])}"
    )
print("\n20 partitions closest to the reference (beware selection bias):")
for v, p, emb in rows[:20]:
    print(f"  {v:+7.1f}  max embedding {emb:2d}   {label(p)}")
json.dump(
    [
        dict(
            err=r[0],
            blocks=[[NAMES[i] for i in range(10) if b >> i & 1] for b in r[1]],
            max_embed=r[2],
        )
        for r in rows
    ],
    open(os.environ.get("LIBDIR", "lib_out") + "_results.json", "w"),
)
