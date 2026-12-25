import glob
import json
import os
import random
import sys
import time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import cover_eval as C


def pearsonr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def spearmanr(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


R = os.environ.get("RDMLIB", "rdmlib") + "/"
lib = json.load(open(R + "index_1000.json"))
bank = {}
for f in glob.glob(R + "rdm_bank250/m*_mu*.npz"):
    b = os.path.basename(f)[1:-4]
    m, mu = b.split("_mu")
    bank.setdefault(m, {})[str(float(mu))] = dict(kind="npz", path=f)
mus = [str(x) for x in C.MUS]
bankfull = {m: v for m, v in bank.items() if all(u in v for u in mus)}
libfull = {m: v for m, v in lib.items() if all(u in v for u in mus)}
print(
    "bank blocks",
    len(bank),
    "full5",
    len(bankfull),
    "lib",
    len(lib),
    "libfull",
    len(libfull),
    "overlap",
    len(set(bankfull) & set(libfull)),
    flush=True,
)
json.dump(dict(bank=bankfull, lib=libfull), open(os.path.join(here, "cover_index_union.json"), "w"))
T = json.load(open(R + "tune_ranked.json"))
print("covers", len(T))
ok = [t for t in T if all(str(m) in bankfull for m in t["masks"])]
print("covers fully in bank:", len(ok), flush=True)
random.seed(1)
samp = ok if len(ok) <= 300 else random.sample(ok, 300)
# make sure top-ranked included
top = sorted(ok, key=lambda t: t["err_cum18"])[:30]
names = {t["name"] for t in samp}
samp += [t for t in top if t["name"] not in names]
t0 = time.time()
rows = []
for i, t in enumerate(samp):
    s = C.score(t["masks"], bankfull)
    rows.append(
        dict(
            name=t["name"],
            masks=t["masks"],
            d1000=t["err_cum18"],
            sp1000=t["spread_cum18"],
            d250=s["err18"],
            sp250=s["spread18"],
            N250=s["N"],
        )
    )
    if i == 0:
        print("first cover s", time.time() - t0, flush=True)
print("time", time.time() - t0)
json.dump(rows, open(os.path.join(here, "cover_gate1_results.json"), "w"))
v = [r for r in rows if r["d250"] is not None]
a = np.array([r["d1000"] for r in v])
b = np.array([r["d250"] for r in v])
print("n valid", len(v), "of", len(rows))
print("spearman", spearmanr(a, b), "pearson", pearsonr(a, b))
print(
    "mean|shift|",
    np.mean(np.abs(a - b)),
    "median",
    np.median(np.abs(a - b)),
    "mean signed (250-1000)",
    np.mean(b - a),
)
r1 = np.argsort(np.argsort(a))
r2 = np.argsort(np.argsort(b))
o = np.argsort(a)[:10]
print("best10 by D1000: D1000 vs D250 vs rank250:")
for j in o:
    print(v[j]["name"], "%.1f %.1f rank250 %d" % (a[j], b[j], r2[j]))
print(
    "overlap top10 / top10:",
    len(set(np.argsort(a)[:10]) & set(np.argsort(b)[:10])),
    "top10% overlap",
    len(set(np.argsort(a)[: len(a) // 10]) & set(np.argsort(b)[: len(a) // 10])),
    "of",
    len(a) // 10,
)
sp = spearmanr([r["sp1000"] for r in v], [r["sp250"] for r in v])
print("spread spearman", sp)
