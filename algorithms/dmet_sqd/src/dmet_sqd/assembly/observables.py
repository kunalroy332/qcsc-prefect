"""Observables from spin-resolved fragment RDMs (any solver: SQD/SBD, compact SQD, DMRG, FCI). Convention (as everywhere in this repo):
d1 = (gamma_a, gamma_b) with gamma[p,q] = <a+_p a_q>;  d2 = (aa, ab, bb) with Gamma[p,q,r,s] = <a+_p a+_r a_s a_q>  (p,q first; ab: p,q alpha, r,s beta).
All quantities refer to the embedding basis (shared spatial orbitals for both spins); back-rotate from an MO frame first (back_rotate below). <S^2> is NOT valid in a frame whose alpha and beta orbitals differ (UHF MO frame).
  spin_density      per-orbital  gamma_a[p,p] - gamma_b[p,p]
  Sz, N             totals
  S2                <S^2> = Sz(Sz+1) + N_b - sum_pq Gamma_ab[p,q,q,p]
  energy            h1.d1 + 1/2 eri.d2  (G2 check against the solver energy)
"""

import numpy as np


def observables(d1, d2, h1=None, eri=None, n_frag=None):
    (ga, gb), (gaa, gab, gbb) = d1, d2
    na, nb = float(np.trace(ga)), float(np.trace(gb))
    sz = 0.5 * (na - nb)
    s2 = sz * (sz + 1.0) + nb - float(np.einsum("pqqp->", gab))
    out = dict(
        n_alpha=na,
        n_beta=nb,
        sz=sz,
        s2=s2,
        s_eff=0.5 * (-1 + np.sqrt(1 + 4 * max(s2, 0.0))),
        spin_density=(np.diag(ga) - np.diag(gb)).tolist(),
    )
    if n_frag is not None:
        out["fragment_sz"] = 0.5 * float(np.sum(np.diag(ga)[:n_frag] - np.diag(gb)[:n_frag]))
        out["fragment_n"] = float(np.sum(np.diag(ga)[:n_frag] + np.diag(gb)[:n_frag]))
    if h1 is not None and eri is not None:
        (ha, hb), (eaa, eab, ebb) = h1, eri
        e = (
            np.sum(ha * ga)
            + np.sum(hb * gb)
            + 0.5 * np.einsum("pqrs,pqrs->", eaa, gaa)
            + 0.5 * np.einsum("pqrs,pqrs->", ebb, gbb)
            + np.einsum("pqrs,pqrs->", eab, gab)
        )
        out["energy_from_rdm"] = float(e)
    return out


def group_spin(spin_density, groups):
    """local <Sz> per orbital group (e.g. Fe1..Fe4): dict name -> 1/2 sum of the spin densities of its embedding orbitals."""
    sd = np.asarray(spin_density)
    return {k: 0.5 * float(sd[list(v)].sum()) for k, v in groups.items()}


if __name__ == "__main__":
    # formula check against pyscf on an open-shell-like random UHF-FCI problem with a shared orbital basis
    from pyscf import ao2mo, fci

    n, nel = 5, (3, 2)
    rng = np.random.default_rng(1)
    h = rng.normal(size=(n, n))
    h = 0.5 * (h + h.T)
    g = rng.normal(size=(n, n, n, n)) * 0.2
    g = g + g.transpose(1, 0, 2, 3)
    g = g + g.transpose(0, 1, 3, 2)
    g = g + g.transpose(2, 3, 0, 1)
    s = fci.direct_spin1.FCI()
    e, c = s.kernel(h, g, n, nel)
    (da, db), (daa, dab, dbb) = s.make_rdm12s(c, n, nel)
    ss, mult = fci.spin_op.spin_square(c, n, nel)
    o = observables((da, db), (daa, dab, dbb), (h, h), (g, g, g))
    print(
        "S2 pyscf %.10f  ours %.10f   E %.10f  ours %.10f" % (ss, o["s2"], e, o["energy_from_rdm"])
    )


# ------------------------------------------------------------------------------------------------------ SBD run directories
def sbd_sign(sa, sb, n):
    """SBD's determinant phase relative to ours (|alpha> then |beta>, ascending orbital index):
    (-1)^(number of (alpha electron p, beta electron q) pairs with q < p). Verified: |amplitudes| identical, signs 100% up to a global sign."""
    sa = np.asarray(sa, dtype=np.int64)
    sb = np.asarray(sb, dtype=np.int64)
    t = np.zeros((len(sa), len(sb)), dtype=np.int64)
    for p in range(n):
        occ = ((sa >> p) & 1)[:, None]
        t += occ * np.array([bin(int(b) & ((1 << p) - 1)).count("1") for b in sb])[None, :]
    return 1 - 2 * (t & 1)


def read_strings(path, n):
    b = (n + 7) // 8
    raw = np.fromfile(path, dtype=np.uint8).reshape(-1, b)
    return np.array([int.from_bytes(r.tobytes(), "big") for r in raw], dtype=np.int64)


def read_sbd_wavefunction(d, n):
    """(alpha strings, beta strings, C[alpha, beta]) in OUR phase convention from wf.bin (row-major float64 in the order of adet.bin/bdet.bin)."""
    sa, sb = read_strings(d + "/adet.bin", n), read_strings(d + "/bdet.bin", n)
    C = np.fromfile(d + "/wf.bin", dtype=np.float64).reshape(len(sa), len(sb)) * sbd_sign(sa, sb, n)
    return sa, sb, C / np.linalg.norm(C)


def read_sbd_rdms(d, n):
    """Spin-resolved RDMs in our convention from the patched SBD dump (1pRDM_a/b.bin, 2pRDM_block0..3.bin).
    Calibrated: block0 = aa, block1 = ab (p,q alpha; r,s beta), block2 = ba, block3 = bb, each as block.transpose(0,2,1,3)."""
    d1 = tuple(np.fromfile(d + "/1pRDM_%s.bin" % s).reshape(n, n) for s in "ab")
    b = [
        np.fromfile(d + "/2pRDM_block%d.bin" % k).reshape(n, n, n, n).transpose(0, 2, 1, 3)
        for k in range(4)
    ]
    return d1, (b[0], b[1], b[3])


def back_rotate(d1, d2, mo):
    """MO frame -> embedding basis (shared spatial orbitals for both spins)."""
    Ma, Mb = (np.asarray(m) for m in mo)
    g = lambda x, A, B: np.einsum("ijkl,pi,qj,rk,sl->pqrs", x, A, A, B, B, optimize=True)
    return (
        (Ma @ d1[0] @ Ma.T, Mb @ d1[1] @ Mb.T),
        (g(d2[0], Ma, Ma), g(d2[1], Ma, Mb), g(d2[2], Mb, Mb)),
    )


def popcount(x):
    x = np.asarray(x, dtype=np.int64)
    c = np.zeros(x.shape, dtype=np.int64)
    while np.any(x):
        c += x & 1
        x = x >> 1
    return c


def excitation_rank_weights(sa, sb, C, na, nb, max_rank=12, chunk=2000):
    """Weight of the wavefunction by excitation rank relative to the mean-field (Fermi-sea) determinant of the MO frame:
    rank = (# alpha electrons in virtual orbitals) + (# beta electrons in virtual orbitals). Returns weights[0..max_rank] (rank >= max_rank lumped into the last entry)
    and the rank-resolved determinant counts. Requires the strings to be in the semicanonical MO frame (occupied orbitals first)."""
    ra = popcount(np.asarray(sa) & ~np.int64((1 << na) - 1))
    rb = popcount(np.asarray(sb) & ~np.int64((1 << nb) - 1))
    w = np.zeros(max_rank + 1)
    cnt = np.zeros(max_rank + 1, dtype=np.int64)
    for i in range(0, len(sa), chunk):
        R = np.minimum(ra[i : i + chunk, None] + rb[None, :], max_rank)
        np.add.at(w, R.ravel(), (C[i : i + chunk] ** 2).ravel())
        np.add.at(cnt, R.ravel(), 1)
    return w, cnt


def wavefunction_summary(C):
    """norm, largest amplitude, number of determinants carrying 99 % / 99.9 % of the weight, participation ratio (1/sum p^2)."""
    p = np.sort((C**2).ravel())[::-1]
    cs = np.cumsum(p) / p.sum()
    return dict(
        norm=float(np.sqrt(p.sum())),
        c_max=float(np.sqrt(p[0])),
        n99=int(np.searchsorted(cs, 0.99) + 1),
        n999=int(np.searchsorted(cs, 0.999) + 1),
        participation_ratio=float(1.0 / np.sum((p / p.sum()) ** 2)),
        n_dets=int(p.size),
    )


def read_wavefunction_any(d, n):
    import os

    sa, sb = read_strings(d + "/adet.bin", n), read_strings(d + "/bdet.bin", n)
    if os.path.exists(d + "/wf.bin"):
        C = np.fromfile(d + "/wf.bin", dtype=np.float64).reshape(len(sa), len(sb)) * sbd_sign(
            sa, sb, n
        )
    elif os.path.exists(d + "/wf.txt"):
        ia = {int(v): i for i, v in enumerate(sa)}
        ib = {int(v): i for i, v in enumerate(sb)}
        C = np.zeros((len(sa), len(sb)))
        for line in open(d + "/wf.txt"):
            amp, rest = line.split("#")
            t = rest.replace(":", " ").split()
            C[ia[int(t[1], 2)], ib[int(t[3], 2)]] = float(amp)
        C = C * sbd_sign(sa, sb, n)
    else:
        return sa, sb, None
    return sa, sb, C / np.linalg.norm(C)


def embedding_from_frame(f):
    """embedding-basis Hamiltonian pieces stored by the drivers (emb_* arrays) -> dict usable by fragment energy/spin terms."""
    return dict(
        frag=[int(i) for i in f["frag"]],
        n_frag=int(f["n_frag"]),
        h1_a=f["emb_h1a"],
        h1_b=f["emb_h1b"],
        h1bare_a=f["emb_h1bare_a"],
        h1bare_b=f["emb_h1bare_b"],
        eaa=f["emb_eaa"],
        eab=f["emb_eab"],
        ebb=f["emb_ebb"],
    )


def fragment_energy_terms(E, d1, d2):
    """e_x, e_cross, n_frag as in the DMET energy assembly E = ecore + sum_x (e_x - e_cross/2); d1, d2 in the embedding basis."""
    (d1a, d1b), (d2aa, d2ab, d2bb) = d1, d2
    nf = E["n_frag"]
    e_x = (
        np.sum(E["h1_a"][:nf] * d1a[:nf])
        + np.sum(E["h1_b"][:nf] * d1b[:nf])
        + 0.5 * np.einsum("pqrs,pqrs->", E["eaa"][:nf], d2aa[:nf])
        + 0.5
        * (
            np.einsum("pqrs,pqrs->", E["eab"][:nf], d2ab[:nf])
            + np.einsum("pqrs,pqrs->", E["eab"][:, :, :nf], d2ab[:, :, :nf])
        )
        + 0.5 * np.einsum("pqrs,pqrs->", E["ebb"][:nf], d2bb[:nf])
    )
    va, vb = E["h1_a"] - E["h1bare_a"], E["h1_b"] - E["h1bare_b"]
    e_cross = np.sum(va[:nf] * d1a[:nf]) + np.sum(vb[:nf] * d1b[:nf])
    return dict(
        e_x=float(e_x),
        e_cross=float(e_cross),
        n_frag=float(np.trace(d1a[:nf, :nf]) + np.trace(d1b[:nf, :nf])),
    )


def analyse_sbd_dir(d, energy=None, groups=None):
    """Everything derivable from one SBD run directory written by sbd_saturation.py/fe4s4_sbd_saturation.py --rdm; written to <d>/observables.json:
    energy from RDMs (G2), N, Sz, <S^2> (embedding basis), spin density, fragment Sz/N, local moment <S_x^2> of the fragment's orbitals (and of `groups`, name -> global
    orbital indices), the DMET energy pieces (e_x, e_cross), the per-orbital spin terms used to combine fragments, wavefunction summary and excitation-rank weights
    (when the wavefunction was dumped)."""
    import json

    f = np.load(d + "/frame.npz")
    n = f["h1a"].shape[0]
    d1, d2 = read_sbd_rdms(d, n)
    o_mo = observables(d1, d2, (f["h1a"], f["h1b"]), (f["eaa"], f["eab"], f["ebb"]))
    d1e, d2e = back_rotate(d1, d2, (f["mo_a"], f["mo_b"]))
    o = observables(d1e, d2e, n_frag=int(f["n_frag"]))
    o["energy_from_rdm"] = o_mo["energy_from_rdm"]
    if energy is not None:
        o["g2_residual"] = o["energy_from_rdm"] - energy
    g1, G = spin_free_rdms(d1e, d2e)
    nf = int(f["n_frag"])
    o["local_s2_fragment"] = local_spin(g1, G, range(nf))
    if "frag" in f.files:
        frag = [int(i) for i in f["frag"]]
        if groups:
            pos = {g: i for i, g in enumerate(frag)}
            o["local_s2_groups"] = {
                k: local_spin(g1, G, [pos[x] for x in v if x in pos])
                for k, v in groups.items()
                if any(x in pos for x in v)
            }
            o["group_sz"] = {
                k: 0.5
                * float(sum(d1e[0][pos[x], pos[x]] - d1e[1][pos[x], pos[x]] for x in v if x in pos))
                for k, v in groups.items()
                if any(x in pos for x in v)
            }
        if "emb_h1a" in f.files:
            E = embedding_from_frame(f)
            o["energy_terms"] = fragment_energy_terms(E, d1e, d2e)
            t = fragment_spin_terms(E, d1e, d2e)
            o["spin_terms"] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in t.items()}
    sa, sb, C = read_wavefunction_any(d, n)
    if C is not None:
        o["wavefunction"] = wavefunction_summary(C)
        w, cnt = excitation_rank_weights(sa, sb, C, int(f["ne_a"]), int(f["ne_b"]))
        o["excitation_rank_weights"] = w.tolist()
        o["excitation_rank_counts"] = cnt.tolist()
    json.dump(o, open(d + "/observables.json", "w"), indent=1)
    return o


# ------------------------------------------------------------------------------------------------ combining fragments (whole system)
def fragment_spin_terms(E, d1, d2):
    """Per-fragment-orbital spin pieces (first n_frag embedding indices = the fragment's global orbitals E['frag'], same bookkeeping as the DMET energy):
      n_p, sz_p = (gamma^a_pp - gamma^b_pp)/2, nb_p = gamma^b_pp,
      s2_p = sum_q [Gamma^ab[p,q,q,p] + Gamma^ab[q,p,p,q]] / 2 over ALL embedding q (fragment and bath),
    the alpha-beta term symmetrised (first index alpha / first index beta) exactly as in the energy. The embedding basis must be the shared spatial basis (back-rotate first)."""
    (ga, gb), (_, gab, _) = d1, d2
    nf = E["n_frag"]
    p = np.arange(nf)
    s2 = 0.5 * (
        np.einsum("pqqp->pq", gab)[:nf].sum(axis=1) + np.einsum("qppq->pq", gab)[:nf].sum(axis=1)
    )
    return dict(
        frag=list(E["frag"]),
        n=ga[p, p] + gb[p, p],
        sz=0.5 * (ga[p, p] - gb[p, p]),
        nb=gb[p, p],
        s2pair=s2,
    )


def assemble_spin(terms, n_orb, groups=None):
    """Whole-system spin information from the fragments' terms (every global orbital belongs to exactly one fragment):
      spin_density[p]  = 2 sz_p,   local Sz per orbital group,   N, Sz = sum_p sz_p,
      <S^2> = Sz(Sz+1) + N_beta - sum_p s2pair_p     (the exact operator identity with the 2-RDM sum distributed like the energy).
    The result is approximate in the same sense as E_DMET: Sz, N and S^2 are not constrained to the exact values. Also returns the per-fragment S^2 for comparison."""
    sd = np.full(n_orb, np.nan)
    n = np.zeros(n_orb)
    nb = np.zeros(n_orb)
    s2p = np.zeros(n_orb)
    seen = np.zeros(n_orb, int)
    for t in terms:
        f = np.asarray(t["frag"])
        sd[f] = 2 * t["sz"]
        n[f] = t["n"]
        nb[f] = t["nb"]
        s2p[f] = t["s2pair"]
        seen[f] += 1
    assert (seen == 1).all(), "fragments must partition the orbitals exactly once"
    sz = 0.5 * float(np.nansum(sd))
    s2 = sz * (sz + 1) + float(nb.sum()) - float(s2p.sum())
    out = dict(
        n=float(n.sum()),
        sz=sz,
        s2=s2,
        spin_density=sd.tolist(),
        s_eff=0.5 * (-1 + np.sqrt(1 + 4 * max(s2, 0.0))),
    )
    if groups:
        out["group_sz"] = {k: 0.5 * float(np.nansum(sd[list(v)])) for k, v in groups.items()}
        out["group_n"] = {k: float(n[list(v)].sum()) for k, v in groups.items()}
    return out


# ------------------------------------------------------------------------- spin-symmetry-invariant local spin (from the SPIN-SUMMED 2-RDM)
def spin_free_rdms(d1, d2):
    """spin-summed gamma[p,q] = <E_pq> and Gamma[p,q,r,s] = sum_{sigma tau} <a+_p,sigma a+_r,tau a_s,tau a_q,sigma> from the spin-resolved (aa, ab, bb) blocks."""
    (ga, gb), (gaa, gab, gbb) = d1, d2
    return ga + gb, gaa + gbb + gab + gab.transpose(2, 3, 0, 1)


def local_spin_pairs(g1, G):
    """<s_p . s_q> matrix (spin-invariant; valid for ANY state, spin-pure or not) from spin-summed RDMs:
      p != q :  -1/2 G[p,q,q,p] - 1/4 G[p,p,q,q]
      p == q :   3/4 (n_p - G[p,p,p,p])
    (Fierz identity s_p.s_q = 1/2 sum_{st} a+_ps a_pt a+_qt a_qs - 1/4 n_p n_q). Sum over a set A gives <S_A^2>; A x B gives <S_A.S_B> twice summed pairs."""
    n = g1.shape[0]
    M = -0.5 * np.einsum("pqqp->pq", G) - 0.25 * np.einsum("ppqq->pq", G)
    np.fill_diagonal(M, 0.75 * (np.diag(g1) - np.einsum("pppp->p", G)))
    return M


def local_spin(g1, G, A, B=None):
    """<S_A^2> for B=None, else <S_A . S_B> for disjoint orbital sets (embedding basis; A,B must be inside the RDM's orbital space)."""
    M = local_spin_pairs(g1, G)
    A = list(A)
    return float(M[np.ix_(A, A)].sum()) if B is None else float(M[np.ix_(A, list(B))].sum())


if __name__ == "__main__":
    pass


# ------------------------------------------------------------------------------------------------------------------ BS-state gate
def check_spin_gate(
    fragments,
    expected,
    n_orb,
    sz_total=None,
    n_total=None,
    n_electrons=None,
    ref_abs=None,
    sz_tol=0.1,
    n_tol=0.05,
    min_fraction=0.3,
    require_coupling=None,
):
    """Gate: did the embedded/assembled result stay in the intended broken-symmetry (BS) state?
      fragments : list of dicts with 'group_sz' {group: <Sz_group>} (groups fully inside the fragment), 'n_embedding' (number of embedding orbitals) and optionally
                  'coupling' {(g1, g2): <S_g1 . S_g2>} for pairs inside the fragment
      expected  : {group: +1/-1} local spin orientation of the intended BS state (e.g. BS1 of [4Fe-4S]: Fe1 +, Fe2 +, Fe3 -, Fe4 -)
      ref_abs   : optional {group: |Sz| of the reference determinant}; the result must keep at least `min_fraction` of it (default 0.3 of 1 if not given)
    Checks (all must hold):
      1. |Sz_total| <= sz_tol and |N - n_electrons| <= n_tol (when given)
      2. each group's <Sz> has the intended sign and magnitude >= min_fraction*|Sz_ref| -- except in a fragment whose embedding is the whole system (n_embedding == n_orb), where the
         Hamiltonian is spin-symmetric and the overall sign is arbitrary: there only the RELATIVE signs are tested
      3. relative signs of every pair of groups inside one fragment match the intended pattern (invariant to a global spin flip)
      4. when 'coupling' is given: pairs with opposite intended orientation must have <S_i . S_j> < 0 and pairs with equal orientation > 0 (or the requested `require_coupling` sign)
    Returns dict(passed, violations, checked, whole_system_fragments)."""
    viol, checked, whole = [], 0, 0
    if sz_total is not None:
        checked += 1
        if abs(sz_total) > sz_tol:
            viol.append("total Sz = %+.3f exceeds %.2f" % (sz_total, sz_tol))
    if n_total is not None and n_electrons is not None:
        checked += 1
        if abs(n_total - n_electrons) > n_tol:
            viol.append(
                "N = %.3f differs from %s by more than %.2f" % (n_total, n_electrons, n_tol)
            )
    for i, fr in enumerate(fragments):
        gsz = fr.get("group_sz") or {}
        is_whole = fr.get("n_embedding") == n_orb
        whole += int(is_whole)
        for g, v in gsz.items():
            if g not in expected:
                continue
            checked += 1
            ref = (ref_abs or {}).get(g, 1.0)
            floor = min_fraction * ref
            if abs(v) < floor:
                viol.append(
                    "fragment %d: |Sz(%s)| = %.2f below %.2f (spin localisation lost)"
                    % (i, g, abs(v), floor)
                )
            elif not is_whole and np.sign(v) != expected[g]:
                viol.append(
                    "fragment %d: Sz(%s) = %+.2f has the wrong sign (BS pattern flipped)"
                    % (i, g, v)
                )
        gs = [g for g in gsz if g in expected]
        for a in range(len(gs)):
            for b in range(a + 1, len(gs)):
                checked += 1
                want = expected[gs[a]] * expected[gs[b]]
                if np.sign(gsz[gs[a]]) * np.sign(gsz[gs[b]]) != want:
                    viol.append(
                        "fragment %d: relative orientation of %s and %s differs from the intended pattern"
                        % (i, gs[a], gs[b])
                    )
        for (g1, g2), c in (fr.get("coupling") or {}).items():
            if g1 in expected and g2 in expected:
                checked += 1
                want = (
                    require_coupling
                    if require_coupling is not None
                    else expected[g1] * expected[g2]
                )  # same sign as the orientation product: opposite -> negative, equal -> positive
                if np.sign(c) != want:
                    viol.append(
                        "fragment %d: <S_%s.S_%s> = %+.2f has the wrong sign" % (i, g1, g2, c)
                    )
    return dict(passed=not viol, violations=viol, checked=checked, whole_system_fragments=whole)


# ------------------------------------------------------------------------------------------------ embedding-basis consistency gate
def check_frame_embedding(E, f, tol=1e-8):
    """Gate for any code that combines the RDMs stored with an SBD frame with an embedding it REBUILT from the mean-field state: the Schmidt bath is only defined up to signs/rotations of
    (near-)degenerate modes and the eigensolver can pick different ones on different machines, so the rebuilt embedded integrals may differ from the ones the SBD run used (seen for 1 of 19 FeMoCo
    blocks).  Returns dict(ok, dh, de); ok = integrals agree to `tol`."""
    dh = max(np.abs(E["h1_a"] - f["emb_h1a"]).max(), np.abs(E["h1_b"] - f["emb_h1b"]).max())
    de = max(
        np.abs(E["eaa"] - f["emb_eaa"]).max(),
        np.abs(E["eab"] - f["emb_eab"]).max(),
        np.abs(E["ebb"] - f["emb_ebb"]).max(),
    )
    return dict(ok=bool(max(dh, de) < tol), dh=float(dh), de=float(de))


def align_embedding_to_frame(E, f, tol=1e-8):
    """Find per-spin orthogonal U (acting on the bath block only; fragment orbitals are fixed unit vectors) such that rotating the rebuilt embedding by U reproduces the frame's integrals.
    Eigen-matching of the one-body matrices gives U up to signs; signs are then fixed by coordinate descent on the two-electron mismatch.  Returns (E_rotated, report) or (None, report) if no
    rotation reproduces the frame to `tol` (e.g. exactly degenerate bath modes) -- callers must then drop the block, not use it."""
    nf = E["n_frag"]
    out = dict(E)
    rep = {}
    Us = []
    for sp in ("a", "b"):
        k = E["n_embed_alpha"] if sp == "a" else E["n_embed_beta"]
        A, B = E["h1_" + sp][:k, :k], f["emb_h1" + sp][:k, :k]
        wa, Va = np.linalg.eigh(A[nf:, nf:])
        wb, Vb = np.linalg.eigh(B[nf:, nf:])
        U = np.eye(E["n"])
        U[nf:k, nf:k] = Va @ Vb.T
        Us.append(U)

    def rot(Ua, Ub):
        o = dict(E)
        o["h1_a"] = Ua.T @ E["h1_a"] @ Ua
        o["h1_b"] = Ub.T @ E["h1_b"] @ Ub
        t = lambda g, A, B: np.einsum("pqrs,pi,qj,rk,sl->ijkl", g, A, A, B, B, optimize=True)
        o["eaa"] = t(E["eaa"], Ua, Ua)
        o["ebb"] = t(E["ebb"], Ub, Ub)
        o["eab"] = np.einsum("pqrs,pi,qj,rk,sl->ijkl", E["eab"], Ua, Ua, Ub, Ub, optimize=True)
        o["coeffs_a"] = E["coeffs_a"] @ Ua
        o["coeffs_b"] = E["coeffs_b"] @ Ub
        return o

    def err(o):
        return max(
            np.abs(o["eaa"] - f["emb_eaa"]).max(),
            np.abs(o["eab"] - f["emb_eab"]).max(),
            np.abs(o["ebb"] - f["emb_ebb"]).max(),
            np.abs(o["h1_a"] - f["emb_h1a"]).max(),
            np.abs(o["h1_b"] - f["emb_h1b"]).max(),
        )

    best = err(rot(*Us))
    ka, kb = E["n_embed_alpha"], E["n_embed_beta"]
    for sweep in range(4):
        improved = False
        for si, k in ((0, ka), (1, kb)):
            for j in range(nf, k):
                U2 = [Us[0].copy(), Us[1].copy()]
                U2[si][:, j] *= -1
                e2 = err(rot(*U2))
                if e2 < best * 0.999:
                    Us, best, improved = U2, e2, True
        if not improved:
            break
    rep = dict(residual=float(best), ok=bool(best < tol))
    return (rot(*Us) if rep["ok"] else None), rep
