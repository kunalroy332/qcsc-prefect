"""
Compact SQD backend: diagonalise and take RDMs in a subspace of the form (alpha strings A) x (beta strings B),
optionally masked, WITHOUT ever forming the full FCI space. Memory is |A|*|B| (the product of the *sampled* string sets), not
C(n,na)*C(n,nb), so it applies to the 16-30 orbital FeMoco fragments.

Operators (all sparse, per spin):  Q_rs : X -> X+ is E_rs = a+_r a_s on the string set X, X+ = X plus all single excitations
of X (exactly the intermediate states needed to evaluate <I|E_pq E_rs|J> for I,J in X).
  H_X       = sum_ps h'_ps E_ps + 1/2 sum g_pqrs Q_qp^T Q_rs ,  h'_ps = h_ps - 1/2 sum_q g_pqqs         (same-spin block)
  sigma     = H_A C + C H_B^T + sum_pq,rs g^ab_pqrs E^a_pq C E^b_rs^T                                      (alpha-beta block)
  Gamma_aa  [pqrs] = <E_pq E_rs> - delta_qr <E_ps>,  <E_pq E_rs> = tr(rho_A  Q_qp^T Q_rs)  with rho_A = C C^T
  Gamma_ab  [pqrs] = <E^a_pq E^b_rs>
Conventions match pyscf fci.direct_uhf (eri[p,q,r,s] = (pq|rs); dm2aa[p,q,r,s] = <a+_p a+_r a_s a_q>).
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh


def _popcount(x):
    x = x.astype(np.uint64)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)


def _excite(strs, p, q):
    """strings after a+_p a_q, sign, validity mask (strs int64 array)."""
    hasq = ((strs >> q) & 1) == 1
    if p == q:
        return strs.copy(), np.ones(len(strs)), hasq
    ok = hasq & (((strs >> p) & 1) == 0)
    new = (strs & ~(1 << q)) | (1 << p)
    lo, hi = min(p, q), max(p, q)
    between = ((1 << hi) - 1) & ~((1 << (lo + 1)) - 1)
    sign = 1.0 - 2.0 * (_popcount(strs & between) & 1)
    return new, sign, ok


class StringSet:
    def __init__(self, norb, strs):
        self.n = norb
        self.X = np.unique(np.asarray(strs, dtype=np.int64))
        ext = [self.X]
        for p in range(norb):
            for q in range(norb):
                if p != q:
                    new, _, ok = _excite(self.X, p, q)
                    ext.append(new[ok])
        self.Xp = np.unique(np.concatenate(ext))
        self.nx, self.nxp = len(self.X), len(self.Xp)
        self.pos_in_xp = np.searchsorted(self.Xp, self.X)
        self.Q = {}
        for r in range(norb):
            for s in range(norb):
                new, sign, ok = _excite(self.X, r, s)
                cols = np.nonzero(ok)[0]
                rows = np.searchsorted(self.Xp, new[cols])
                self.Q[(r, s)] = sp.csr_matrix(
                    (sign[cols], (rows, cols)), shape=(self.nxp, self.nx)
                )
        # restriction X+ -> X
        self.Rx = sp.csr_matrix(
            (np.ones(self.nx), (np.arange(self.nx), self.pos_in_xp)), shape=(self.nx, self.nxp)
        )
        self.S = {k: (self.Rx @ v).tocsr() for k, v in self.Q.items()}  # E_pq on X -> X

    def hamiltonian(self, h, g):
        n = self.n
        hp = h - 0.5 * np.einsum("pqqs->ps", g)
        H = sp.csr_matrix((self.nx, self.nx))
        for p in range(n):
            for s in range(n):
                if hp[p, s] != 0.0:
                    H = H + hp[p, s] * self.S[(p, s)]
        for p in range(n):
            for q in range(n):
                R = None
                for r in range(n):
                    for s in range(n):
                        v = g[p, q, r, s]
                        if v != 0.0:
                            R = v * self.Q[(r, s)] if R is None else R + v * self.Q[(r, s)]
                if R is not None:
                    H = H + 0.5 * (self.Q[(q, p)].T @ R)
        return H.tocsr()


class CompactSpace:
    def __init__(self, E, mu, a_ints, b_ints, mask=None):
        n = E["n"]
        self.n = n
        self.nelec = (E["ne_a"], E["ne_b"])
        nf = E["n_frag"]
        h1a, h1b = E["h1_a"].copy(), E["h1_b"].copy()
        h1a[:nf, :nf] -= mu * np.eye(nf)
        h1b[:nf, :nf] -= mu * np.eye(nf)
        self.h1 = (h1a, h1b)
        self.eaa, self.eab, self.ebb = E["eaa"], E["eab"], E["ebb"]
        self.A, self.B = StringSet(n, a_ints), StringSet(n, b_ints)
        self.mask = mask if mask is not None else np.ones((self.A.nx, self.B.nx), dtype=bool)
        self.HA = self.A.hamiltonian(h1a, self.eaa)
        self.HB = self.B.hamiltonian(h1b, self.ebb)
        # alpha-beta: G_pq = sum_rs g_ab[p,q,r,s] E^b_rs  (sparse, |B|x|B|)
        self.G = {}
        for p in range(n):
            for q in range(n):
                M = None
                for r in range(n):
                    for s in range(n):
                        v = self.eab[p, q, r, s]
                        if v != 0.0:
                            M = v * self.B.S[(r, s)] if M is None else M + v * self.B.S[(r, s)]
                if M is not None:
                    self.G[(p, q)] = M.tocsr()

    def sigma(self, C):
        C = C * self.mask
        out = self.HA @ C + (self.HB @ C.T).T
        for (p, q), G in self.G.items():
            out += self.A.S[(p, q)] @ (G @ C.T).T
        return out * self.mask

    def diagonalize(self, c0=None, tol=1e-9, maxiter=800):
        ia, ib = np.nonzero(self.mask)
        nsel = len(ia)

        def matvec(x):
            C = np.zeros(self.mask.shape)
            C[ia, ib] = x
            return self.sigma(C)[ia, ib]

        if c0 is None:
            hd = self.HA.diagonal()
            hb = self.HB.diagonal()
            v0 = np.zeros(nsel)
            v0[np.argmin(hd[ia] + hb[ib])] = 1.0
        else:
            v0 = c0[ia, ib]
            v0 = v0 / np.linalg.norm(v0)
        w, v = eigsh(
            LinearOperator((nsel, nsel), matvec=matvec, dtype=np.float64),
            k=1,
            which="SA",
            v0=v0,
            tol=tol,
            maxiter=maxiter,
        )
        C = np.zeros(self.mask.shape)
        C[ia, ib] = v[:, 0]
        return float(w[0]), C

    def rdms(self, C):
        n = self.n
        gam = []
        for X, rho in ((self.A, C @ C.T), (self.B, C.T @ C)):
            g1 = np.array(
                [[(X.S[(p, q)].multiply(rho.T)).sum() for q in range(n)] for p in range(n)]
            )
            gam.append(g1)
        # same-spin 2-RDMs
        d2 = []
        for X, rho, g1 in ((self.A, C @ C.T, gam[0]), (self.B, C.T @ C, gam[1])):
            G = np.zeros((n, n, n, n))
            for p in range(n):
                for q in range(n):
                    T = X.Q[(q, p)] @ rho  # (|X+| x |X|) = Q_qp rho
                    for r in range(n):
                        for s in range(n):
                            G[p, q, r, s] = X.Q[(r, s)].multiply(T).sum()
            for q in range(n):
                for p in range(n):
                    G[p, q, q, :] -= g1[p, :]
            d2.append(G)
        # alpha-beta
        Gab = np.zeros((n, n, n, n))
        Ys = {k: (self.A.S[k] @ C) for k in self.A.S}
        for r in range(n):
            for s in range(n):
                Z = (self.B.S[(r, s)].T @ C.T).T  # C @ E^b_rs
                for p in range(n):
                    for q in range(n):
                        Gab[p, q, r, s] = np.sum(Ys[(p, q)] * Z)
        return (gam[0], gam[1]), (d2[0], Gab, d2[1])


# ----------------------------------------------------------------------------------------- SQD fragment solve (compact)
def _neighbour_indices(X, norb, universe):
    """for each string in X: indices (into sorted `universe`) of its single excitations that lie in universe."""
    out = [[] for _ in range(len(X))]
    for p in range(norb):
        for q in range(norb):
            if p == q:
                continue
            new, _, ok = _excite(X, p, q)
            idx = np.nonzero(ok)[0]
            pos = np.searchsorted(universe, new[idx])
            pos = np.minimum(pos, len(universe) - 1)
            good = universe[pos] == new[idx]
            for i, j in zip(idx[good], pos[good]):
                out[i].append(j)
    return [np.array(o, dtype=np.int64) for o in out]


def solve_sqd_compact(
    E, mu, a_ints, b_ints, mode="closure", refine_rounds=2, add_per_round=200_000, log=print
):
    """SQD on sampled strings with the compact backend. a_ints/b_ints: sampled alpha/beta strings (per shot, same length).
    product: A x B of unique sampled strings. closure: one-hop closure of the sampled determinants, then `refine_rounds` of
    ranked additions drawn from the product of the closure's alpha and beta string sets (a restricted pool, unlike the
    full-space pool of the masked backend). Returns (e, d1, d2, (h1a,h1b), info)."""
    import time

    t0 = time.time()
    n = E["n"]
    ua, ub = np.unique(a_ints), np.unique(b_ints)
    if mode == "product":
        cs = CompactSpace(E, mu, ua, ub)
        mask = np.ones((cs.A.nx, cs.B.nx), dtype=bool)
        cs.mask = mask
        info = dict(n_unique_alpha=int(len(ua)), n_unique_beta=int(len(ub)))
    else:
        Aext, Bext = (
            StringSet(n, ua).Xp,
            StringSet(n, ub).Xp,
        )  # sampled strings + all their single excitations
        cs = CompactSpace(E, mu, Aext, Bext)
        A, B = cs.A.X, cs.B.X
        na_, nb_ = _neighbour_indices(A, n, A), _neighbour_indices(B, n, B)
        pairs = np.unique(
            np.stack([np.searchsorted(A, a_ints), np.searchsorted(B, b_ints)], axis=1), axis=0
        )
        mask = np.zeros((len(A), len(B)), dtype=bool)
        for ia, ib in pairs:
            sa, sb = na_[ia], nb_[ib]
            mask[ia, ib] = True
            mask[sa, ib] = True
            mask[ia, sb] = True
            if len(sa) and len(sb):
                mask[np.ix_(sa, sb)] = True
        cs.mask = mask
        info = dict(n_sampled_dets=int(len(pairs)))
    e, C = cs.diagonalize()
    hist = [(int(cs.mask.sum()), e)]
    if mode == "closure" and refine_rounds > 0:
        Oa = ((cs.A.X[:, None] >> np.arange(n)) & 1).astype(float)
        Ob = ((cs.B.X[:, None] >> np.arange(n)) & 1).astype(float)
        eab_d = np.einsum("ppqq->pq", E["eab"])
        hdiag = cs.HA.diagonal()[:, None] + cs.HB.diagonal()[None, :] + Oa @ eab_d @ Ob.T
        for _ in range(refine_rounds):
            hpsi = cs.sigma_unmasked(C)
            score = hpsi**2 / (np.abs(e - hdiag) + 1e-2)
            score[cs.mask] = -1.0
            k = min(add_per_round, int((~cs.mask).sum()))
            if k <= 0:
                break
            cs.mask.ravel()[np.argpartition(score.ravel(), -k)[-k:]] = True
            e_new, C = cs.diagonalize(c0=C)
            hist.append((int(cs.mask.sum()), e_new))
            done = abs(e_new - e) < 1e-4
            e = e_new
            if done:
                break
    d1, d2 = cs.rdms(C)
    info.update(
        space=int(cs.mask.sum()),
        n_alpha_strings=int(cs.A.nx),
        n_beta_strings=int(cs.B.nx),
        history=[(a, float(b)) for a, b in hist],
        seconds=round(time.time() - t0, 1),
    )
    return float(e), d1, d2, cs.h1, info


def _sigma_unmasked(self, C):
    out = self.HA @ C + (self.HB @ C.T).T
    for (p, q), G in self.G.items():
        out += self.A.S[(p, q)] @ (G @ C.T).T
    return out


CompactSpace.sigma_unmasked = _sigma_unmasked
