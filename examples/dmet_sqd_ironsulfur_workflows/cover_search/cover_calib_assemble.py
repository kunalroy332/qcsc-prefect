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
bank = {}
for f in glob.glob(R + "rdm_calib250/m*_mu*.npz"):
    b = os.path.basename(f)[1:-4]
    m, mu = b.split("_mu")
    bank.setdefault(m, {})[str(float(mu))] = dict(kind="npz", path=f)
mus = [str(x) for x in C.MUS]
bankfull = {m: v for m, v in bank.items() if all(u in v for u in mus)}
print("calib blocks", len(bank), "full5", len(bankfull), flush=True)
cov = json.load(open(R + "cover_calib_covers.json"))
samp = [t for t in cov if all(str(m) in bankfull for m in t["masks"])]
print("covers evaluable", len(samp), "of", len(cov))
t0 = time.time()
rows = []
for i, t in enumerate(samp):
    s = C.score(t["masks"], bankfull)
    rows.append(
        dict(
            name=t["name"],
            rank=t["rank"],
            masks=t["masks"],
            d1000=t["err_cum18"],
            sp1000=t["spread"],
            d250=s["err18"],
            sp250=s["spread18"],
            N250=s["N"],
        )
    )
    if i == 0:
        print("first cover s", time.time() - t0, flush=True)
print("time", time.time() - t0)
json.dump(rows, open(os.path.join(here, "cover_calib_results.json"), "w"))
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
r2 = np.argsort(np.argsort(b))
for j in np.argsort(a):
    print(
        v[j]["name"],
        "rank1000 %d  D1000 %.1f  D250 %.1f  rank250(in sample) %d  spread250 %.0f"
        % (v[j]["rank"], a[j], b[j], r2[j], v[j]["sp250"]),
    )
print("spread spearman", spearmanr([r["sp1000"] for r in v], [r["sp250"] for r in v]))
