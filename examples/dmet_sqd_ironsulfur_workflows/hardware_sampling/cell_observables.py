"""Whole-system observables of an assembled FeMoCo cell from the stored per-block RDMs (same blocks, same mu, same embedding bookkeeping as cumulant_assemble.py).
Per mu: N, Sz, <S^2>, S_eff (distributed like the DMET energy: S^2 = Sz(Sz+1) + N_beta - sum_p s2pair_p), charge and spin density per orbital and per orbital group (the 20 groups of
femoco_groups20.json: 7 Fe, Mo, S, carbide, ...), per-fragment N and Sz, the largest per-orbital spin density, and the natural-occupation multireference count of every block (sum_i min(n_i, 1 - n_i)).
Values are interpolated linearly in mu to N = 113, as the energies are.  Wavefunction quantities (CI coefficients, excitation rank) are NOT here: no wavefunction is stored for these blocks.
usage: cell_observables.py <rdm index json> <partitions json> <out json>   (env STATE as in cumulant_assemble.py; run with the venv that has pyscf)"""

import json
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.argv_saved = list(sys.argv)
idx_file, part_file, OUT = sys.argv[1:4]
sys.argv = [sys.argv[0], idx_file, part_file, "/dev/null"]
src = (
    open(os.path.join(here, "cumulant_assemble.py")).read().split("res = []")[0]
)  # reuse load_block / energies exactly as in the assembler
exec(compile(src, "cumulant_assemble_head", "exec"))
from dmet_sqd.assembly import observables as Q

GROUPS = {nm: g for nm, g in zip(J["names"], J["groups"])}


def cell_at_mu(masks, mu):
    blocks = [load_block(m, mu) for m in masks]
    terms = []
    per_block = []
    for m, b in zip(masks, blocks):
        E = dict(frag=b["frag"], n_frag=b["nf"])
        t = Q.fragment_spin_terms(E, b["d1"], b["d2"])
        terms.append(t)
        o = Q.observables(b["d1"], b["d2"])
        no = np.concatenate([np.linalg.eigvalsh(x) for x in b["d1"]])
        U = float(np.sum(np.minimum(np.clip(no, 0, 1), 1 - np.clip(no, 0, 1))))
        per_block.append(
            dict(
                mask=int(m),
                n_emb=int(b["n"]),
                n_frag=float(b["n_frag"]),
                s2_block=float(o["s2"]),
                sz_block=float(o["sz"]),
                U_spinorb=U,
            )
        )
    s = Q.assemble_spin(terms, n, GROUPS)
    rho = np.zeros(n)
    for b in blocks:
        s_ = np.zeros(n)
        s_[b["frag"]] = 1.0
    ch = np.full(n, np.nan)
    for t in terms:
        ch[np.asarray(t["frag"])] = t["n"]
    s["charge"] = ch.tolist()
    s["group_charge"] = {k: float(np.nansum(ch[list(v)])) for k, v in GROUPS.items()}
    s["max_abs_spin_density"] = float(np.nanmax(np.abs(s["spin_density"])))
    s["blocks"] = per_block
    s["n_electrons"] = float(np.nansum(ch))
    return s


def interp_dict(mus, rows, N, key):
    for i in range(len(mus) - 1):
        if (N[i] - NEL) * (N[i + 1] - NEL) <= 0 and N[i] != N[i + 1]:
            w = (NEL - N[i]) / (N[i + 1] - N[i])
            a, b = rows[i][key], rows[i + 1][key]
            if isinstance(a, list):
                return [x + w * (y - x) for x, y in zip(a, b)]
            if isinstance(a, dict):
                return {k: a[k] + w * (b[k] - a[k]) for k in a}
            return a + w * (b - a)
    return None


out = []
for p in PARTS:
    ms = p["masks"]
    common = sorted(set.intersection(*[{float(u) for u in INDEX.get(str(m), {})} for m in ms]))
    if len(common) < 2:
        continue
    rows = [cell_at_mu(ms, mu) for mu in common]
    N = [r["n_electrons"] for r in rows]
    res = dict(name=p.get("name", ""), masks=ms, mus=common, N=N, per_mu=rows)
    for key in (
        "sz",
        "s2",
        "s_eff",
        "max_abs_spin_density",
        "group_sz",
        "group_charge",
        "spin_density",
        "charge",
    ):
        res[key + "_at_N"] = interp_dict(common, rows, N, key)
    out.append(res)
    print(
        "%s mu %s N %s | <S^2> at N=113: %s  Sz %s  max|spin density| %s"
        % (
            p.get("name", ""),
            common,
            ["%.2f" % x for x in N],
            "%.2f" % res["s2_at_N"] if res["s2_at_N"] is not None else None,
            "%+.3f" % res["sz_at_N"] if res["sz_at_N"] is not None else None,
            "%.2f" % res["max_abs_spin_density_at_N"]
            if res["max_abs_spin_density_at_N"] is not None
            else None,
        ),
        flush=True,
    )
json.dump(out, open(OUT, "w"), indent=1)
