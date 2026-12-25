"""Assemble one table cell (compound x sampler) from SBD frame directories: democratic, Eq.13 and Eq.18 energies, plus ground-state information.
usage: asm_cell.py <f2|f4> <sqd dir> <out json> <tag template with {b} block and {mu}> <block ids,comma> <mu list,comma> [--D largest|<int>]
Per block and mu the largest finished rung (frame.npz + RDMs) is used; the rung actually used is reported.
Ground-state information: per-block N_alpha, N_beta, Sz, S^2 (from the 2-RDM), natural-occupation multireference count U; assembled global alpha/beta density diagonals
(democratic gamma) and the S^2 / Sz of the embedded fragments.  Energies are linearly interpolated in the total electron number to the target N."""

import glob
import importlib.util
import json
import os
import re
import sys
import types

import numpy as np

P0 = os.environ.get("PROOT", ".")
kind, sqd, outf, tmpl, blocks, mus = sys.argv[1:7]
blocks = blocks.split(",")
mus = [float(x) for x in mus.split(",")]
if kind == "f2":
    FE4 = P0 + "/femoco/fe4s4"
    D = P0 + "/f2cum"
    EREF = -116.605417
    NEL = 30
else:
    FE4 = P0 + "/femoco/fe4s4"
    EREF = -327.246726
    NEL = 54
pk = types.ModuleType("pkg")
pk.__path__ = [FE4 + "/pkg"]
sys.modules["pkg"] = pk
for m in ("linalg_backends", "dmet"):
    sp = importlib.util.spec_from_file_location("pkg." + m, FE4 + "/pkg/%s.py" % m)
    mod = importlib.util.module_from_spec(sp)
    sys.modules[sp.name] = mod
    sp.loader.exec_module(mod)
dmet = sys.modules["pkg.dmet"]
sys.path.insert(0, P0 + "/femoco/fe2s2")
sys.path.insert(0, FE4)
sys.path.insert(0, P0 + "/hw")
from dmet_sqd.assembly import cumulant_energy as CE
from dmet_sqd.assembly import observables as Q

if kind == "f2":
    meta = np.load(D + "/fe2s2_redo_fragment_metadata.npz")
    ERI = np.load(D + "/fe2s2_full_eri.npy")
    P = dmet.Problem(
        meta["full_system_h1e"],
        ERI,
        float(meta["full_system_ecore"]),
        30,
        0,
        np.load(D + "/fe2s2_bsuhf_CORRECT_mo_a.npy"),
        np.load(D + "/fe2s2_bsuhf_CORRECT_mo_b.npy"),
        -116.5126916985,
    )
else:
    z = np.load(FE4 + "/fe4s4_bsuhf.npz")
    P = dmet.Problem(
        z["h1"], z["eri"], float(z["ecore"]), 54, 0, z["mo_a"], z["mo_b"], float(z["e_uhf"])
    )


def largest(tag):
    best = None
    for d in glob.glob("%s/%s_D*" % (sqd, tag)):
        m = re.search(r"_D(\d+)$", d)
        if (
            m
            and os.path.exists(d + "/frame.npz")
            and os.path.exists(d + "/2pRDM_block3.bin")
            and (best is None or int(m.group(1)) > best[0])
        ):
            best = (int(m.group(1)), d)
    return best


def s2_from_rdm(d1, d2):
    (da, db), (aa, ab, bb) = d1, d2
    na, nb = np.trace(da), np.trace(db)
    sz = 0.5 * (na - nb)
    return float(sz * sz + 0.5 * (na + nb) - np.einsum("pqqp->", ab)), float(sz)


def load(tag):
    b = largest(tag)
    if b is None:
        raise RuntimeError("no finished rung for " + tag)
    Dn, d = b
    f = np.load(d + "/frame.npz")
    nn = f["h1a"].shape[0]
    d1, d2 = Q.read_sbd_rdms(d, nn)
    d1e, d2e = Q.back_rotate(d1, d2, (f["mo_a"], f["mo_b"]))
    E = Q.embedding_from_frame(f)
    t = Q.fragment_energy_terms(E, d1e, d2e)
    for k in ("coeffs_a", "coeffs_b"):
        E[k] = f[k]
    E["frag"] = [int(i) for i in f["frag"]]
    E["n"] = nn
    E["n_frag"] = int(f["n_frag"])
    s2, sz = s2_from_rdm(d1e, d2e)
    no = np.concatenate([np.linalg.eigvalsh(x) for x in d1e])
    U = float(sum(min(x, 1 - x) for x in np.clip(no, 0, 1)))
    return (
        E,
        (d1e, d2e),
        t,
        dict(
            D=Dn, N=float(t["n_frag"]), S2=s2, Sz=sz, U_spinorb=U, nemb=nn, nfrag=int(f["n_frag"])
        ),
    )


def cell(mu):
    L = [load(tmpl.format(b=b, mu=mu)) for b in blocks]
    embs = [x[0] for x in L]
    rd = [x[1] for x in L]
    terms = [x[2] for x in L]
    N = float(sum(t["n_frag"] for t in terms))
    dem = float(P.ecore + sum(t["e_x"] - 0.5 * t["e_cross"] for t in terms))
    c13 = CE.cumulant_energy(P, embs, rd)
    c18 = CE.cumulant_eq18(P, embs, rd)
    n = P.n
    gam = [np.zeros((n, n)), np.zeros((n, n))]
    for E, (d1, d2) in zip(embs, rd):
        s = np.zeros(n)
        s[E["frag"]] = 1.0
        W = 0.5 * (s[:, None] + s[None, :])
        for sp in (0, 1):
            gam[sp] += W * CE.cluster_full_density(P, E, d1, sp)
    return dict(
        mu=mu,
        N=N,
        dem=dem,
        c13=c13["E"],
        c18=c18,
        blocks=[x[3] for x in L],
        rho_a=np.diag(gam[0]).tolist(),
        rho_b=np.diag(gam[1]).tolist(),
        Sz_global=float(0.5 * (np.trace(gam[0]) - np.trace(gam[1]))),
    )


rows = [cell(mu) for mu in mus]


def interp(key):
    for i in range(len(rows) - 1):
        a, b = rows[i], rows[i + 1]
        if (a["N"] - NEL) * (b["N"] - NEL) <= 0 and a["N"] != b["N"]:
            w = (NEL - a["N"]) / (b["N"] - a["N"])
            return (a[key] + w * (b[key] - a[key]) - EREF) * 1e3, w
    return None, None


res = dict(
    kind=kind,
    tmpl=tmpl,
    blocks=blocks,
    rows=rows,
    err_dem=interp("dem")[0],
    err_c13=interp("c13")[0],
    err_c18=interp("c18")[0],
    w=interp("dem")[1],
    ref=EREF,
    N_target=NEL,
)
json.dump(res, open(outf, "w"), indent=1)
f = lambda x: "n/a" if x is None else "%+.2f" % x
print(
    "%-34s blocks %s | N %s | dem %s | Eq13 %s | Eq18 %s mHa | D %s | S2 %s"
    % (
        tmpl,
        blocks,
        ["%.3f" % r["N"] for r in rows],
        f(res["err_dem"]),
        f(res["err_c13"]),
        f(res["err_c18"]),
        [[b["D"] for b in r["blocks"]] for r in rows][0],
        [["%.2f" % b["S2"] for b in r["blocks"]] for r in rows][0],
    ),
    flush=True,
)
