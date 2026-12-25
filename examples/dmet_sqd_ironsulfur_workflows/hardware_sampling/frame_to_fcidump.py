"""Write the UHF FCIDUMP (interleaved layout, ecore = 0 as in the ladders) of a saved SBD frame (frame.npz: h1a, h1b, eaa, eab, ebb already in the MO frame with mu applied).  usage: frame_to_fcidump.py <frame.npz> <out>"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_recovery as BR

f = np.load(sys.argv[1])
n = f["h1a"].shape[0]
lines = BR.uhf_fcidump_lines(
    f["h1a"], f["h1b"], f["eaa"], f["eab"], f["ebb"], n, (int(f["ne_a"]), int(f["ne_b"])), ecore=0.0
)
open(sys.argv[2], "w").write("\n".join(lines) + "\n")
print(sys.argv[2], n, len(lines))
