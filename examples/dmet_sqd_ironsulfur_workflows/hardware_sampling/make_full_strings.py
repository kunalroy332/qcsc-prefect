"""Write adet.bin / bdet.bin with ALL strings of n orbitals holding ne electrons (full space) in the SBD layout: (n+7)//8 big-endian bytes per string, bit p = orbital p, ascending.
usage: make_full_strings.py <n> <ne_alpha> <ne_beta> <outdir>"""

import itertools
import os
import sys


def write_strings(path, n, ne):
    nb = (n + 7) // 8
    vals = sorted(sum(1 << p for p in c) for c in itertools.combinations(range(n), ne))
    with open(path, "wb") as f:
        for v in vals:
            f.write(v.to_bytes(nb, "big"))
    return len(vals)


if __name__ == "__main__":
    n, na, nb, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    os.makedirs(out, exist_ok=True)
    print(write_strings(out + "/adet.bin", n, na), write_strings(out + "/bdet.bin", n, nb))
