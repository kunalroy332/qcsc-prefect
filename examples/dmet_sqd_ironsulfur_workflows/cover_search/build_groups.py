import csv
import itertools
import json
from collections import OrderedDict

import numpy as np
from pyscf import ao2mo

rows = list(csv.DictReader(open("../data/mo_groups.csv")))
G = OrderedDict()
for r in rows:
    G.setdefault(r["group"], []).append(int(r["display_index"]))
d = np.load("femoco_ham.npz")
eri = ao2mo.restore(1, d["eri8"], 76)
K = np.abs(np.einsum("pqqp->pq", eri))
np.fill_diagonal(K, 0)
fe = [G[k] for k in ("1. fe_5", "3. fe_5", "8. fe_5", "4. fe_5", "9. fe_5", "5. fe_5", "7. fe_5")]
groups = []
names = []
for i, g in enumerate(fe):
    groups.append(g)
    names.append("Fe%d" % (i + 1))
groups.append(G["11. mo"])
names.append("Mo")
S = [
    [8, 13, 15],
    [11, 16, 21],
    [17, 18, 20],
    [23, 24, 25],
    [26, 28, 30],
    [27, 31, 32],
    [7, 12, 14],
    [19, 22, 35],
    [29, 33, 34],
]
for i, s in enumerate(S):
    groups.append(s)
    names.append("S%d" % (i + 1))
groups.append([5, 6, 9, 10])
names.append("C")
groups.append(G["12. end_3"])
names.append("E3")
groups.append(G["0. end_2"])
names.append("E2")
assert sorted(sum(groups, [])) == list(range(76)), sorted(sum(groups, []))
n = len(groups)
W = np.zeros((n, n))
for a in range(n):
    for b in range(n):
        if a != b:
            W[a, b] = K[np.ix_(groups[a], groups[b])].sum() / (len(groups[a]) * len(groups[b]))
json.dump(dict(names=names, groups=groups, W=W.tolist()), open("femoco_groups20.json", "w"))
adj = [set(np.argsort(-W[a])[:5]) for a in range(n)]
adj = [{b for b in range(n) if b in adj[a] or a in adj[b]} for a in range(n)]
sizes = [len(g) for g in groups]


def conn(mask):
    nodes = [i for i in range(n) if mask >> i & 1]
    seen = {nodes[0]}
    st = [nodes[0]]
    while st:
        x = st.pop()
        for y in adj[x]:
            if mask >> y & 1 and y not in seen:
                seen.add(y)
                st.append(y)
    return len(seen) == len(nodes)


for cap in (9, 10, 12, 15):
    cnt = 0
    for mask in range(1, 1 << n):
        if sum(sizes[i] for i in range(n) if mask >> i & 1) <= cap and conn(mask):
            cnt += 1
    print("cap", cap, "connected fragments", cnt)
for a in range(n):
    print(names[a], sizes[a], [names[b] for b in sorted(adj[a])])
