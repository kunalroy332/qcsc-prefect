"""Extra chemical-potential points for the Fe2S2 scans, so each configuration's DMET energy can be interpolated to N = 30 exactly. usage: mu0_tasks.py <1..56>
families: part (9 partitions x 2 fragments), pair (22 fragment solves of the shared-orbital scan), basis (8 bases x 2 fragments), all at MU (default 0.0)."""

import os
import pickle
import sys

mu = float(os.environ.get("MU", "0.0"))
os.environ["MU"] = str(mu)
import basis_lever as B
import overlap_fragments as O
import strategy_loop as S

A0, B0 = list(range(10)), list(range(10, 20))
cands = S.candidates()
TASKS = [("part", n, k) for n in cands for k in (0, 1)]
TASKS += (
    [("pair", f"A+{j}", 0) for j in B0]
    + [("pair", f"B+{i}", 1) for i in A0]
    + [("pair", "A", 0), ("pair", "B", 1)]
)
TASKS += [("basis", n, k) for n in B.NAMES for k in (0, 1)]
fam, name, k = TASKS[int(sys.argv[1]) - 1]
if fam == "part":
    r = S.job((name, k, cands[name][k], mu))
elif fam == "pair":
    frag = {
        **{f"A+{j}": sorted(A0 + [j]) for j in B0},
        **{f"B+{i}": sorted(B0 + [i]) for i in A0},
        "A": A0,
        "B": B0,
    }[name]
    r = O.job((name, k, frag, mu))
else:
    r = B.job((name, k))
os.makedirs("mu0_out", exist_ok=True)
pickle.dump((fam, name, k, mu, r), open(f"mu0_out/{fam}_{name}_{k}_mu{mu}.pkl", "wb"))
print("done", fam, name, k, mu, flush=True)
