"""Enumerate every exact cover of the 20 FeMoCo orbital groups by library blocks that already have RDMs at all five mu points.
Prints and saves covers_all.json for cumulant_assemble.py.  usage: enum_covers.py <index json> <out json> [max_block_orbitals]"""

import json
import sys

idx = json.load(open(sys.argv[1]))
out = sys.argv[2]
allm = sorted(int(m) for m, v in idx.items() if len(v) >= 5)
FULL = (1 << 20) - 1
covers = []


def rec(rem, cur):
    if rem == 0:
        covers.append(sorted(cur))
        return
    low = rem & -rem
    for m in allm:
        if m & low and m & rem == m:
            rec(rem ^ m, cur + [m])


rec(FULL, [])
print(len(allm), "blocks with 5 mu;", len(covers), "exact covers")
json.dump([dict(name="c%d" % i, masks=c) for i, c in enumerate(covers)], open(out, "w"))
