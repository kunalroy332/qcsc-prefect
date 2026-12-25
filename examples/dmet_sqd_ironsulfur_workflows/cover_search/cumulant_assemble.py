"""Cumulant-partitioned DMET energy of FeMoCo partitions from stored per-block RDMs (SQD blocks from allsqd/<ladder>_D<d>/, DMRG blocks from rdm_out*/m<mask>_mu<mu>.npz).
Needs, for every block of a partition, its spin-resolved RDMs in the embedding basis at the SAME mu.  Per partition and mu:
   gamma_x = P^x (cluster 1-RDM in the full basis incl. the frozen core)   -> democratic gamma
   E = ecore + h.gamma + 1/2 rho.J(rho) - 1/2 sum_s gamma_s.K(gamma_s) + sum_x 1/2 (pq|rs)_x (P^x K~^x)      (K~ = cluster 2-RDM minus its 1-RDM product form)
and, for comparison, the democratic energy ecore + sum_x (e_x - e_cross/2).  Both are interpolated linearly in mu to N = 113 and compared with the reference.
usage: cumulant_assemble.py <rdm file index json> <partitions json> <out json>
  index json: {"<mask>": {"<mu>": {"kind": "npz"|"sqd", "path": ...}}}"""

import json
import os
import sys

import numpy as np
from pyscf import ao2mo

here = os.path.dirname(os.path.abspath(__file__))
EREF = -22140.409107
NEL = 113.0
idx_file, part_file, out_file = sys.argv[1:4]
Z = np.load(os.environ.get("STATE", os.path.join(here, "femoco_state_bs7_235.npz")))
ecore = float(Z["ecore"])
h1 = Z["h1"]
n = h1.shape[0]
ERI = ao2mo.restore(1, Z["eri8"], n)
Ma, Mb = Z["mo_a"], Z["mo_b"]
na, nb = int(Z["na"]), int(Z["nb"])
occ_a, occ_b = Ma[:, :na], Mb[:, :nb]
Docc = (occ_a @ occ_a.T, occ_b @ occ_b.T)
J = json.load(open(os.path.join(here, "femoco_groups20.json")))
G = J["groups"]
INDEX = json.load(open(idx_file))
PARTS = json.load(open(part_file))
sys.path.insert(0, here)


def load_block(mask, mu):
    """-> dict(frag, nf, coeffs_a, coeffs_b, eaa, eab, ebb, d1=(a,b), d2=(aa,ab,bb)) for one block at mu"""
    ent = INDEX[str(mask)][str(mu)]
    if ent["kind"] == "npz":
        z = np.load(ent["path"])
        return dict(
            frag=[int(i) for i in z["frag"]],
            nf=int(z["nf"]),
            n=int(z["n"]),
            ca=z["coeffs_a"],
            cb=z["coeffs_b"],
            eaa=z["eaa"],
            eab=z["eab"],
            ebb=z["ebb"],
            d1=(z["d1a"], z["d1b"]),
            d2=(z["d2aa"], z["d2ab"], z["d2bb"]),
            e_x=float(z["e_x"] - 0.5 * z["e_cross"]),
            n_frag=float(z["n_frag"]),
        )
    from dmet_sqd.assembly import observables as Q

    d = ent["path"]
    f = np.load(d + "/frame.npz")
    nn = f["h1a"].shape[0]
    d1, d2 = Q.read_sbd_rdms(d, nn)
    d1e, d2e = Q.back_rotate(d1, d2, (f["mo_a"], f["mo_b"]))
    E = Q.embedding_from_frame(f)
    t = Q.fragment_energy_terms(E, d1e, d2e)
    if (
        "coeffs_a" in f.files
    ):  # new runs: the frame carries its own embedding orbitals -> nothing to rebuild or check
        ca, cb, eaa, eab, ebb, nn2 = (
            f["coeffs_a"],
            f["coeffs_b"],
            f["emb_eaa"],
            f["emb_eab"],
            f["emb_ebb"],
            f["h1a"].shape[0],
        )
        return dict(
            frag=[int(i) for i in f["frag"]],
            nf=int(f["n_frag"]),
            n=nn2,
            ca=ca,
            cb=cb,
            eaa=eaa,
            eab=eab,
            ebb=ebb,
            d1=d1e,
            d2=d2e,
            e_x=t["e_x"] - 0.5 * t["e_cross"],
            n_frag=t["n_frag"],
            basis="frame",
        )
    # old runs: rebuild the embedding from the mean-field state and VERIFY it is the one the SBD run used (Schmidt-bath mode signs/rotations can differ between machines)
    import importlib.util
    import types

    pkgdir = os.environ.get("PKG", os.path.join(here, "pkg"))
    pk = types.ModuleType("pkg")
    pk.__path__ = [pkgdir]
    sys.modules["pkg"] = pk
    for m in ("linalg_backends", "dmet"):
        if "pkg." + m not in sys.modules:
            sp = importlib.util.spec_from_file_location("pkg." + m, os.path.join(pkgdir, m + ".py"))
            mod = importlib.util.module_from_spec(sp)
            sys.modules[sp.name] = mod
            sp.loader.exec_module(mod)
    dmet = sys.modules["pkg.dmet"]
    if not hasattr(load_block, "P"):
        load_block.P = dmet.Problem(h1, ERI, ecore, 113, 3, Ma, Mb, float(Z["e_uhf"]))
    Eb = dmet.embed(load_block.P, [int(i) for i in f["frag"]])
    chk = Q.check_frame_embedding(Eb, f)
    basis = "rebuilt"
    if not chk["ok"]:
        Eal, rep = Q.align_embedding_to_frame(Eb, f)
        if Eal is None:
            raise RuntimeError(
                "block %s mu %s: rebuilt embedding differs from the SBD frame (dh %.2e, de %.2e) and could not be aligned (residual %.2e); refusing to use it"
                % (mask, mu, chk["dh"], chk["de"], rep["residual"])
            )
        Eb, basis = Eal, "aligned(res %.1e)" % rep["residual"]
    return dict(
        frag=Eb["frag"],
        nf=Eb["n_frag"],
        n=Eb["n"],
        ca=Eb["coeffs_a"],
        cb=Eb["coeffs_b"],
        eaa=Eb["eaa"],
        eab=Eb["eab"],
        ebb=Eb["ebb"],
        d1=d1e,
        d2=d2e,
        e_x=t["e_x"] - 0.5 * t["e_cross"],
        n_frag=t["n_frag"],
        basis=basis,
    )


def eHF_F(d0):
    J = np.einsum("pqrs,rs->pq", ERI, d0[0] + d0[1])
    Fa = h1 + J - np.einsum("prqs,rs->pq", ERI, d0[0])
    Fb = h1 + J - np.einsum("prqs,rs->pq", ERI, d0[1])
    return Fa, Fb


def energies(masks, mu):
    gam = [np.zeros((n, n)), np.zeros((n, n))]
    blocks = [load_block(m, mu) for m in masks]
    dem = ecore
    ntot = 0.0
    for b in blocks:
        s = np.zeros(n)
        s[b["frag"]] = 1.0
        W = 0.5 * (s[:, None] + s[None, :])
        for sp, (C, occ, Dc) in enumerate(((b["ca"], occ_a, Docc[0]), (b["cb"], occ_b, Docc[1]))):
            D0 = C.T @ Dc @ C
            core = Dc - C @ D0 @ C.T
            gam[sp] += W * (C @ b["d1"][sp] @ C.T + core)
        dem += b["e_x"]
        ntot += b["n_frag"]
    ga, gb = gam
    rho = ga + gb
    coul = lambda d: np.einsum("pqrs,rs->pq", ERI, d)
    exch = lambda d: np.einsum("prqs,rs->pq", ERI, d)
    e1 = float(np.sum(h1 * rho))
    e2 = 0.5 * float(np.sum(rho * coul(rho))) - 0.5 * float(
        np.sum(ga * exch(ga)) + np.sum(gb * exch(gb))
    )
    ek = 0.0
    for b in blocks:
        k, nf = b["n"], b["nf"]
        (d1a, d1b), (d2aa, d2ab, d2bb) = b["d1"], b["d2"]
        Kaa = d2aa - (np.einsum("pq,rs->pqrs", d1a, d1a) - np.einsum("ps,rq->pqrs", d1a, d1a))
        Kbb = d2bb - (np.einsum("pq,rs->pqrs", d1b, d1b) - np.einsum("ps,rq->pqrs", d1b, d1b))
        Kab = d2ab - np.einsum("pq,rs->pqrs", d1a, d1b)
        ind = (np.arange(k) < nf).astype(float)
        w4 = 0.25 * (
            ind[:, None, None, None]
            + ind[None, :, None, None]
            + ind[None, None, :, None]
            + ind[None, None, None, :]
        )
        ek += 0.5 * float(
            np.einsum("pqrs,pqrs->", b["eaa"], w4 * Kaa)
            + 2.0 * np.einsum("pqrs,pqrs->", b["eab"], w4 * Kab)
            + np.einsum("pqrs,pqrs->", b["ebb"], w4 * Kbb)
        )
    energies.bases = sorted({str(b.get("basis", "npz")) for b in blocks})
    # Eq. 18 variant: mean-field reference density gamma0 (UHF) for the product part, K = Gamma_cluster - Gamma_MF[gamma0, dgamma]
    Fa0, Fb0 = eHF_F(Docc)
    eHF0 = 0.5 * float(np.sum(Docc[0] * (h1 + Fa0)) + np.sum(Docc[1] * (h1 + Fb0)))
    e18 = ecore + eHF0 + float(np.sum(Fa0 * (ga - Docc[0])) + np.sum(Fb0 * (gb - Docc[1])))
    ek18 = 0.0
    for b in blocks:
        k, nf = b["n"], b["nf"]
        (d1a, d1b), (d2aa, d2ab, d2bb) = b["d1"], b["d2"]
        ind = (np.arange(k) < nf).astype(float)
        w4 = 0.25 * (
            ind[:, None, None, None]
            + ind[None, :, None, None]
            + ind[None, None, :, None]
            + ind[None, None, None, :]
        )
        D0a = b["ca"].T @ Docc[0] @ b["ca"]
        D0b = b["cb"].T @ Docc[1] @ b["cb"]
        dA, dB = d1a - D0a, d1b - D0b
        pr = lambda x, y, same: (
            (np.einsum("pq,rs->pqrs", x, y) - np.einsum("ps,rq->pqrs", x, y))
            if same
            else np.einsum("pq,rs->pqrs", x, y)
        )
        Maa = pr(D0a, D0a, 1) + pr(D0a, dA, 1) + pr(dA, D0a, 1)
        Mbb = pr(D0b, D0b, 1) + pr(D0b, dB, 1) + pr(dB, D0b, 1)
        Mab = pr(D0a, D0b, 0) + pr(D0a, dB, 0) + pr(dA, D0b, 0)
        ek18 += 0.5 * float(
            np.einsum("pqrs,pqrs->", b["eaa"], w4 * (d2aa - Maa))
            + 2.0 * np.einsum("pqrs,pqrs->", b["eab"], w4 * (d2ab - Mab))
            + np.einsum("pqrs,pqrs->", b["ebb"], w4 * (d2bb - Mbb))
        )
    energies.e18 = e18 + ek18
    return dem, ecore + e1 + e2 + ek, ntot, float(np.trace(rho))


def interp(mus, E, N):
    for i in range(len(mus) - 1):
        if (N[i] - NEL) * (N[i + 1] - NEL) <= 0 and N[i] != N[i + 1]:
            w = (NEL - N[i]) / (N[i + 1] - N[i])
            return (E[i] + w * (E[i + 1] - E[i]) - EREF) * 1e3, mus[i] + w * (mus[i + 1] - mus[i])
    return None, None


res = []
for p in PARTS:
    ms = p["masks"]
    common = sorted(set.intersection(*[{float(u) for u in INDEX.get(str(m), {})} for m in ms]))
    if len(common) < 2:
        res.append(dict(masks=ms, status="missing mu points: %s" % common))
        print("partition %s: only mu %s common" % (p.get("name", ""), common), flush=True)
        continue
    D, C, N, Ng, C18 = [], [], [], [], []
    try:
        for mu in common:
            d, c, nt, ng = energies(ms, mu)
            D.append(d)
            C.append(c)
            N.append(nt)
            Ng.append(ng)
            C18.append(energies.e18)
    except RuntimeError as ex:
        res.append(dict(masks=ms, status=str(ex)))
        print("partition %s: SKIPPED (%s)" % (p.get("name", ""), str(ex)[:120]), flush=True)
        continue
    ed, mud = interp(common, D, N)
    ec, muc = interp(common, C, N)
    e18, _ = interp(common, C18, N)
    r = dict(
        name=p.get("name", ""),
        k=len(ms),
        masks=ms,
        mus=common,
        N=N,
        E_dem=[(x - EREF) * 1e3 for x in D],
        E_cum=[(x - EREF) * 1e3 for x in C],
        E_cum18=[(x - EREF) * 1e3 for x in C18],
        err_dem=ed,
        err_cum=ec,
        err_cum18=e18,
        spread_cum18=(max(C18) - min(C18)) * 1e3,
        mu_dem=mud,
        mu_cum=muc,
        spread_dem=(max(D) - min(D)) * 1e3,
        spread_cum=(max(C) - min(C)) * 1e3,
    )
    res.append(r)
    print(
        "partition %-6s k=%d  bases %s  mu %s | N %s | democratic: spread %.0f mHa, err@N=113 %s | cumulant: spread %.0f mHa, err@N=113 %s"
        % (
            p.get("name", ""),
            len(ms),
            getattr(energies, "bases", "?"),
            common,
            ["%.2f" % x for x in N],
            r["spread_dem"],
            "%+.1f" % ed if ed is not None else "n/a",
            r["spread_cum"],
            "%+.1f" % ec if ec is not None else "n/a",
        ),
        flush=True,
    )
json.dump(res, open(out_file, "w"), indent=1)
