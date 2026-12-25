"""Test of the wavefunction-based linear functional E[Psi_x] (femoco/linear_functional.py) on N2 and N2+ in a minimal basis, with spin-resolved Schmidt baths.

Checks (each is an assertion):
  1. every cluster: the eigenvalue identity of the reference row closes (amplitude extraction and sign convention are right);
  2. the fragment projectors are complete on the global occupied space:  sum_x W_x P_x W_x^T = 1  (Eq. 26);
  3. the amplitude-level energy sum_x E_corr,x equals <Phi|H|Psi_global>  evaluated with an explicit global CI vector built from the projected amplitudes
     (checks the projection, the basis change from cluster to global orbitals and the signs end to end);
  4. one fragment = whole system  ->  E[Psi_x] = E_FCI exactly;
  5. N-representability: the 1-RDM of the global wavefunction has spin-resolved eigenvalues in [0,1] and trace N, and its Rayleigh quotient is >= E_FCI;
     the democratically partitioned 1-RDM (sum_x of the symmetrized fragment rows of the cluster RDMs) is reported next to it.
usage: python femoco/test_linear_functional_n2.py     or     pytest femoco/test_linear_functional_n2.py
"""

import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore", message=".*encountered in matmul")
from pyscf import fci, gto, scf
from pyscf.fci import cistring
from scipy import linalg

from dmet_sqd.assembly import linear_functional as LF


class UnequalBath(Exception):
    pass


def build_system(r, charge=0, spin=0, basis="sto-3g"):
    mol = gto.M(atom="N 0 0 0; N 0 0 %g" % r, basis=basis, charge=charge, spin=spin, verbose=0)
    mf = scf.UHF(mol)
    mf.kernel()
    for _ in range(4):  # follow UHF instabilities (spin-symmetry breaking at stretched geometry)
        res = mf.stability(internal=True, external=False, verbose=0)
        mo1 = res[0] if isinstance(res, tuple) else res
        dm1 = mf.make_rdm1(mo1, mf.mo_occ)
        if np.allclose(dm1, mf.make_rdm1(), atol=1e-7):
            break
        mf = scf.UHF(mol)
        mf.kernel(dm1)
    S = mol.intor("int1e_ovlp")
    w, U = np.linalg.eigh(S)
    X = (U / np.sqrt(w)) @ U.T
    Sh = (U * np.sqrt(w)) @ U.T  # Lowdin local basis
    h = X.T @ mf.get_hcore() @ X
    eri = np.einsum("pqrs,pi,qj,rk,sl->ijkl", mol.intor("int2e"), X, X, X, X, optimize=True)
    Cloc = [Sh @ mf.mo_coeff[0], Sh @ mf.mo_coeff[1]]
    nocc = [int(mf.mo_occ[0].sum()), int(mf.mo_occ[1].sum())]
    return dict(
        mol=mol,
        mf=mf,
        h=h,
        eri=eri,
        Cloc=Cloc,
        nocc=nocc,
        n=h.shape[0],
        e_hf=float(mf.energy_elec()[0]),
    )


def mo_integrals(h, eri, Ca, Cb):
    t = lambda g, A, B: np.einsum("pqrs,pi,qj,rk,sl->ijkl", g, A, A, B, B, optimize=True)
    return Ca.T @ h @ Ca, Cb.T @ h @ Cb, t(eri, Ca, Ca), t(eri, Ca, Cb), t(eri, Cb, Cb)


def jk(eri, D):
    return np.einsum("pqrs,rs->pq", eri, D), np.einsum("prqs,rs->pq", eri, D)


def make_cluster(sysd, frag, tol=1e-7):
    h, eri, Cloc, nocc, n = sysd["h"], sysd["eri"], sysd["Cloc"], sysd["nocc"], sysd["n"]
    frag = list(frag)
    nf = len(frag)
    env = [p for p in range(n) if p not in frag]
    R, s_all, clus_occ, bath = [], [], [], []
    for s in (0, 1):
        Co = Cloc[s][:, : nocc[s]]
        U, S, Vt = np.linalg.svd(Co[frag, :], full_matrices=True)
        Rs = Co @ Vt.T
        sk = np.zeros(nocc[s])
        sk[: len(S)] = S
        R.append(Rs)
        s_all.append(sk)
        clus_occ.append([k for k in range(nocc[s]) if sk[k] > tol])
        cols = []
        for k in range(nocc[s]):
            if tol < sk[k] < 1 - tol:
                b = np.zeros(n)
                b[env] = Rs[env, k] / np.sqrt(1 - sk[k] ** 2)
                cols.append(b)
        bath.append(np.array(cols).T if cols else np.zeros((n, 0)))
    nb_ = [b.shape[1] for b in bath]
    if (
        nb_[0] != nb_[1]
    ):  # pad the smaller bath with environment virtual-space orbitals (orthogonal to that spin's core and bath), so both spins share one cluster size
        for s in (0, 1):
            k = max(nb_) - nb_[s]
            if k == 0:
                continue
            core_s = [q for q in range(nocc[s]) if q not in clus_occ[s]]
            Mx = np.hstack([R[s][env][:, core_s], bath[s][env]])
            Qe = linalg.null_space(Mx.T)
            virt = Cloc[s][:, nocc[s] : nocc[s] + 4][env]
            if Qe.shape[1] < k:
                raise UnequalBath(
                    "alpha/beta baths of %s cannot be equalized inside the environment" % nb_
                )
            Uq, _, _ = np.linalg.svd(Qe.T @ virt, full_matrices=False)
            pad = np.zeros((n, k))
            pad[env] = Qe @ Uq[:, :k]
            bath[s] = np.hstack([bath[s], pad])
        nb_ = [b.shape[1] for b in bath]
    assert nb_[0] == nb_[1], "unequal bath sizes for the two spins: %s" % nb_
    nc = nf + nb_[0]
    Ccl = []
    for s in (0, 1):
        E = np.zeros((n, nf))
        E[frag, np.arange(nf)] = 1.0
        Ccl.append(np.hstack([E, bath[s]]))
    core = [[k for k in range(nocc[s]) if k not in clus_occ[s]] for s in (0, 1)]
    Dc = [R[s][:, core[s]] @ R[s][:, core[s]].T for s in (0, 1)]
    Jt = jk(eri, Dc[0] + Dc[1])[0]
    h1eff = [h + Jt - jk(eri, Dc[s])[1] for s in (0, 1)]
    h1c = [Ccl[s].T @ h1eff[s] @ Ccl[s] for s in (0, 1)]
    ra, rb = len(clus_occ[0]), len(clus_occ[1])
    Ocl = [Ccl[s].T @ R[s][:, clus_occ[s]] for s in (0, 1)]
    t = lambda g, A, B: np.einsum("pqrs,pi,qj,rk,sl->ijkl", g, A, A, B, B, optimize=True)
    eaa, eab, ebb = t(eri, Ccl[0], Ccl[0]), t(eri, Ccl[0], Ccl[1]), t(eri, Ccl[1], Ccl[1])
    Dcl = [Ocl[0] @ Ocl[0].T, Ocl[1] @ Ocl[1].T]
    Fa = (
        h1c[0]
        + np.einsum("pqrs,rs->pq", eaa, Dcl[0])
        - np.einsum("prqs,rs->pq", eaa, Dcl[0])
        + np.einsum("pqrs,rs->pq", eab, Dcl[1])
    )
    Fb = (
        h1c[1]
        + np.einsum("pqrs,rs->pq", ebb, Dcl[1])
        - np.einsum("prqs,rs->pq", ebb, Dcl[1])
        + np.einsum("rspq,rs->pq", eab, Dcl[0])
    )
    M = []
    for s, F in ((0, Fa), (1, Fb)):
        Vc = linalg.null_space(Ocl[s].T)
        wo, Uo = np.linalg.eigh(Ocl[s].T @ F @ Ocl[s])
        wv, Uv = np.linalg.eigh(Vc.T @ F @ Vc)
        M.append(np.hstack([Ocl[s] @ Uo, Vc @ Uv]))
    ints = [
        M[0].T @ h1c[0] @ M[0],
        M[1].T @ h1c[1] @ M[1],
        t(eri, Ccl[0] @ M[0], Ccl[0] @ M[0])
        if False
        else np.einsum("pqrs,pi,qj,rk,sl->ijkl", eaa, M[0], M[0], M[0], M[0], optimize=True),
        np.einsum("pqrs,pi,qj,rk,sl->ijkl", eab, M[0], M[0], M[1], M[1], optimize=True),
        np.einsum("pqrs,pi,qj,rk,sl->ijkl", ebb, M[1], M[1], M[1], M[1], optimize=True),
    ]
    return dict(frag=frag, nf=nf, nc=nc, ra=ra, rb=rb, Ccl=Ccl, M=M, ints=ints, Dc=Dc)


def solve_cluster(cl):
    nc, ra, rb = cl["nc"], cl["ra"], cl["rb"]
    h1a, h1b, eaa, eab, ebb = cl["ints"]
    e, ci = fci.direct_uhf.kernel((h1a, h1b), (eaa, eab, ebb), nc, (ra, rb), conv_tol=1e-13)
    sa = cistring.make_strings(range(nc), ra)
    sb = cistring.make_strings(range(nc), rb)
    fr = LF.Frame(sa, sb, nc, ra, rb, "alphafirst")
    C = np.asarray(ci).reshape(len(sa), len(sb))
    t = LF.extract_amplitudes(C, fr)
    blocks = LF.integral_blocks(h1a, h1b, eaa, eab, ebb, ra, rb)
    # identity of the reference row
    resid = (e - LF.reference_energy(h1a, h1b, eaa, eab, ebb, ra, rb)) - LF.correlation_energy(
        t, blocks
    )
    Pa = LF.fragment_projector(cl["M"][0], cl["nf"], ra)
    Pb = LF.fragment_projector(cl["M"][1], cl["nf"], rb)
    tp = LF.project_amplitudes(t, Pa, Pb)
    tT = LF.c_to_t(t)
    tTp = LF.project_amplitudes(tT, Pa, Pb)
    cl.update(
        e=e,
        ci=ci,
        t=t,
        tp=tp,
        tTp=tTp,
        Pa=Pa,
        Pb=Pb,
        blocks=blocks,
        identity_resid=resid,
        dE=LF.correlation_energy(tp, blocks),
        dE_cluster=LF.correlation_energy(t, blocks),
    )
    dm = fci.direct_uhf.make_rdm1s(ci, nc, (ra, rb))
    cl["dm1_loc"] = [
        cl["Ccl"][s] @ cl["M"][s] @ dm[s] @ cl["M"][s].T @ cl["Ccl"][s].T + cl["Dc"][s]
        for s in (0, 1)
    ]
    return cl


def global_state(sysd, clusters, key="tp"):
    n, nocc, Cloc = sysd["n"], sysd["nocc"], sysd["Cloc"]
    na, nb = nocc
    nv = [n - na, n - nb]
    T = dict(
        t1a=np.zeros((na, nv[0])),
        t1b=np.zeros((nb, nv[1])),
        t2aa=np.zeros((na, na, nv[0], nv[0])),
        t2bb=np.zeros((nb, nb, nv[1], nv[1])),
        t2ab=np.zeros((na, nb, nv[0], nv[1])),
    )
    comp = [np.zeros((na, na)), np.zeros((nb, nb))]
    leak = 0.0
    for cl in clusters:
        W, V = [], []
        for s, r in ((0, cl["ra"]), (1, cl["rb"])):
            g = Cloc[s].T @ (
                cl["Ccl"][s] @ cl["M"][s]
            )  # global MO coefficients of the frame orbitals (n x nc)
            no = nocc[s]
            W.append(g[:no, :r])
            V.append(g[no:, r:])
            leak = max(
                leak,
                abs(g[no:, :r]).max() if r else 0.0,
                abs(g[:no, r:]).max() if r < cl["nc"] else 0.0,
            )
        comp[0] += W[0] @ cl["Pa"] @ W[0].T
        comp[1] += W[1] @ cl["Pb"] @ W[1].T
        tp = cl[key]
        T["t1a"] += np.einsum("Ki,ia,Ca->KC", W[0], tp["t1a"], V[0])
        T["t1b"] += np.einsum("Ki,ia,Ca->KC", W[1], tp["t1b"], V[1])
        T["t2aa"] += np.einsum(
            "Ki,Lj,ijab,Ca,Db->KLCD", W[0], W[0], tp["t2aa"], V[0], V[0], optimize=True
        )
        T["t2bb"] += np.einsum(
            "Ki,Lj,ijab,Ca,Db->KLCD", W[1], W[1], tp["t2bb"], V[1], V[1], optimize=True
        )
        T["t2ab"] += np.einsum(
            "Ki,Lj,ijab,Ca,Db->KLCD", W[0], W[1], tp["t2ab"], V[0], V[1], optimize=True
        )
    return T, comp, leak


def run_case(r, charge, spin, partition, verbose=True):
    sysd = build_system(r, charge, spin)
    n, nocc = sysd["n"], sysd["nocc"]
    Ca, Cb = sysd["Cloc"]
    ints = mo_integrals(sysd["h"], sysd["eri"], Ca, Cb)
    e_fci, ci_fci = fci.direct_uhf.kernel(
        (ints[0], ints[1]), (ints[2], ints[3], ints[4]), n, tuple(nocc), conv_tol=1e-13
    )
    clusters = [solve_cluster(make_cluster(sysd, f)) for f in partition]
    T, comp, leak = global_state(sysd, clusters)
    # --- explicit global wavefunction C1 + C2
    sa = cistring.make_strings(range(n), nocc[0])
    sb = cistring.make_strings(range(n), nocc[1])
    frg = LF.Frame(sa, sb, n, nocc[0], nocc[1], "alphafirst")
    Cg = LF.vector_from_amplitudes(T, frg)
    h2e = fci.direct_uhf.absorb_h1e(
        (ints[0], ints[1]), (ints[2], ints[3], ints[4]), n, tuple(nocc), 0.5
    )
    Hc = fci.direct_uhf.contract_2e(h2e, Cg, n, tuple(nocc))
    e_ref_vec = Hc[frg.ia0, frg.ib0]
    e_hf = LF.reference_energy(*ints, nocc[0], nocc[1])
    dE_amp = sum(c["dE"] for c in clusters)
    Tg, _, _ = global_state(sysd, clusters, "tTp")
    dE_T = LF.t_energy(Tg, LF.integral_blocks(*ints, nocc[0], nocc[1]))
    e_var = float(np.sum(Cg * Hc) / np.sum(Cg * Cg))
    # --- N-representability
    psi = Cg / np.sqrt(np.sum(Cg * Cg))
    g_psi = fci.direct_uhf.make_rdm1s(psi, n, tuple(nocc))
    ev_psi = [np.linalg.eigvalsh(g) for g in g_psi]
    ga_f, gb_f, N2_, wts = LF.rdm1_from_amplitudes(T)  # 1-RDM straight from the global amplitudes
    rdm_err = max(abs(ga_f - g_psi[0]).max(), abs(gb_f - g_psi[1]).max())
    s2_amp = LF.spin_square_from_amplitudes(Tg_c := T, Ca.T @ Cb)
    s2_exp = fci.spin_op.spin_square(psi, n, tuple(nocc), mo_coeff=(Ca, Cb), ovlp=np.eye(n))[0]
    dem = [np.zeros((n, n)), np.zeros((n, n))]
    for c in clusters:
        Pi = np.zeros((n, n))
        Pi[c["frag"], c["frag"]] = 1.0
        for s in (0, 1):
            dem[s] += 0.5 * (Pi @ c["dm1_loc"][s] + c["dm1_loc"][s] @ Pi)
    ev_dem = [np.linalg.eigvalsh(0.5 * (d + d.T)) for d in dem]
    res = dict(
        e_fci=e_fci,
        e_hf=e_hf,
        e_hf_pyscf=sysd["e_hf"],
        dE_exact=e_fci - e_hf,
        dE_amp=dE_amp,
        dE_vec=e_ref_vec - e_hf,
        e_var=e_var,
        comp_err=max(abs(comp[0] - np.eye(nocc[0])).max(), abs(comp[1] - np.eye(nocc[1])).max()),
        leak=leak,
        ident=max(abs(c["identity_resid"]) for c in clusters),
        sizes=[c["nc"] for c in clusters],
        ev_psi=(
            min(e.min() for e in ev_psi),
            max(e.max() for e in ev_psi),
            sum(np.trace(g) for g in g_psi),
        ),
        ev_dem=(
            min(e.min() for e in ev_dem),
            max(e.max() for e in ev_dem),
            sum(np.trace(d) for d in dem),
        ),
        dE_cluster_sum=sum(c["dE_cluster"] for c in clusters),
        N=sum(nocc),
        dE_T=dE_T,
        rdm_err=rdm_err,
        s2_err=abs(s2_amp - s2_exp),
        s2=s2_amp,
    )
    if verbose:
        print(
            "N2 r=%.2f charge=%d spin=%d  fragments %s  cluster sizes %s"
            % (r, charge, spin, [len(f) for f in partition], res["sizes"])
        )
        print(
            "  E_FCI-E_HF %.8f | E[Psi_x] amplitudes %.8f  explicit <Phi|H|Psi> %.8f | error %.3f mHa | unprojected sum %.8f | T-projection %.8f (error %.3f mHa)"
            % (
                res["dE_exact"],
                dE_amp,
                res["dE_vec"],
                (dE_amp - res["dE_exact"]) * 1e3,
                res["dE_cluster_sum"],
                dE_T,
                (dE_T - res["dE_exact"]) * 1e3,
            )
        )
        print(
            "  1-RDM from amplitudes vs explicit vector: max deviation %.1e | <S^2> from amplitudes %.6f (deviation %.1e)\n  identity %.1e  completeness %.1e  basis leak %.1e  Rayleigh quotient - E_FCI %.3e Ha"
            % (
                res["rdm_err"],
                res["s2"],
                res["s2_err"],
                res["ident"],
                res["comp_err"],
                leak,
                e_var - e_fci,
            )
        )
        print(
            "  1-RDM of global wavefunction: eig in [%.3e, %.6f] trace %.6f | democratic: eig in [%.3e, %.6f] trace %.6f"
            % (*res["ev_psi"][:2], res["ev_psi"][2], *res["ev_dem"][:2], res["ev_dem"][2])
        )
    return res


CASES = [(1.1, 0, 0), (2.2, 0, 0), (1.2, 1, 1)]
PARTS = {
    "whole": lambda n: [list(range(n))],
    "atoms": lambda n: [list(range(5)), list(range(5, 10))],
    "four": lambda n: [[0, 1], [2, 3, 4], [5, 6], [7, 8, 9]],
}


def check(res, whole):
    assert res["ident"] < 1e-7, res["ident"]
    assert res["comp_err"] < 1e-8, res["comp_err"]
    assert res["leak"] < 1e-7, res["leak"]
    assert abs(res["dE_amp"] - res["dE_vec"]) < 1e-8, (res["dE_amp"], res["dE_vec"])
    assert abs(res["e_hf"] - res["e_hf_pyscf"]) < 1e-8
    assert (
        res["ev_psi"][0] > -1e-10
        and res["ev_psi"][1] < 1 + 1e-10
        and abs(res["ev_psi"][2] - res["N"]) < 1e-9
    )
    assert res["e_var"] >= res["e_fci"] - 1e-9
    assert res["rdm_err"] < 1e-9, res["rdm_err"]
    assert res["s2_err"] < 1e-9, res["s2_err"]
    if whole:
        assert abs(res["dE_amp"] - res["dE_exact"]) < 5e-8, (res["dE_amp"], res["dE_exact"])
        assert abs(res["dE_T"] - res["dE_exact"]) < 5e-8, (res["dE_T"], res["dE_exact"])


def test_n2_linear_functional():
    for r, q, sp in CASES:
        for name, mk in PARTS.items():
            try:
                check(run_case(r, q, sp, mk(10), verbose=False), name == "whole")
            except UnequalBath:
                pass


if __name__ == "__main__":
    for r, q, sp in CASES:
        for name, mk in PARTS.items():
            try:
                res = run_case(r, q, sp, mk(10))
                check(res, name == "whole")
            except UnequalBath as e:
                print("N2 r=%.2f charge=%d spin=%d  partition %s skipped: %s" % (r, q, sp, name, e))
    print("all checks passed")
