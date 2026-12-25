"""
Controlled-growth SQD: diagonalise on a product subspace A_k x B_k whose per-spin string counts follow a schedule
(e.g. 5000x5000 -> 10000x10000 -> 50000x50000), with configuration recovery re-done at every stage from the previous
stage's wavefunction, warm-started diagonalisation, and the wavefunction saved per stage.

Everything is plain numpy/scipy (+ compact_sqd, pyscf only for string tables): no dependence on the sampler, so the module
can be lifted into a qcsc-prefect SQD task unchanged.  All knobs live in SQDConfig (JSON round-trippable).
"""

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import List, Optional

import numpy as np

from dmet_sqd.solvers import compact_sqd as CS


@dataclass
class SQDConfig:
    # ---- sampling (consumed by the caller that owns the sampler)
    shots: int = 100_000
    n_reps: int = 2
    seed: int = 0
    readout_flip: float = 0.0
    # ---- subspace schedule: per-stage cap on distinct alpha / beta strings (the subspace is A_k x B_k)
    mode: str = "scheduled"  # product | closure | scheduled
    schedule: List[List[int]] = field(
        default_factory=lambda: [[5000, 5000], [10000, 10000], [50000, 50000]]
    )
    rank_by: str = (
        "frequency"  # how new strings are ranked: frequency | weight (prev. wavefunction marginal)
    )
    fill: str = (
        "closure"  # none | closure: reach the cap by single excitations of high-weight strings
    )
    carryover: bool = True  # keep every previous-stage string (nested subspaces)
    # ---- recovery
    recovery_iterations: int = (
        1  # recovery -> diagonalise cycles per stage (occupancies from latest wavefunction)
    )
    # ---- convergence / solver
    stage_tol: float = (
        1e-5  # stop growing when |E_k - E_{k-1}| < stage_tol (Ha); 0 = run all stages
    )
    min_stages: int = 1
    eig_tol: float = 1e-9
    eig_maxiter: int = 800
    # ---- closure mode only (determinant-level subspace)
    refine_rounds: int = 2
    add_per_round: int = 200_000
    # ---- outputs
    save_wavefunction: Optional[str] = None  # directory; one npz per stage + final
    save_every_stage: bool = True
    save_rdms: bool = False
    tag: str = "frag"

    @staticmethod
    def from_json(path_or_dict):
        d = json.load(open(path_or_dict)) if isinstance(path_or_dict, str) else dict(path_or_dict)
        return SQDConfig(**d)

    def to_json(self, path=None):
        s = json.dumps(asdict(self), indent=1)
        if path:
            open(path, "w").write(s)
        return s


def save_wavefunction(path, cs, C, E_sqd, mu, cfg, stage, extra=None):
    """npz: alpha_strings, beta_strings (bit-ints, bit p = orbital p), ci (|A| x |B|), norb, nelec, energy, mu, config json."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(
        path,
        alpha_strings=cs.A.X,
        beta_strings=cs.B.X,
        ci=C,
        norb=cs.n,
        nelec=np.array(cs.nelec),
        energy=E_sqd,
        mu=mu,
        stage=stage,
        config=cfg.to_json(),
        **(extra or {}),
    )


def load_wavefunction(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def _bits(strs, n):
    return ((strs[:, None] >> np.arange(n)) & 1).astype(float)


def _rank_and_cap(cands, counts, prev, weight, cap, n, fill, rank_by):
    """Choose <= cap strings. prev: strings carried over (kept first). Then new strings by frequency (or previous-weight marginal),
    then, if fill == 'closure', single excitations of the heaviest strings until the cap is reached."""
    chosen = list(prev)
    seen = set(int(x) for x in chosen)
    order = np.argsort(-counts, kind="stable")
    for i in order:
        if len(chosen) >= cap:
            break
        v = int(cands[i])
        if v not in seen:
            seen.add(v)
            chosen.append(v)
    if fill == "closure" and len(chosen) < cap:
        # breadth-first closure under single excitations, heaviest parents first (weights decay by half per hop); ends when the cap is
        # reached or no new string exists, so a cap above the number of reachable strings really saturates the space
        import heapq

        wt = (
            weight if len(weight) > 0 else {int(c): float(k) for c, k in zip(cands, counts)}
        )  # stage 0: parents ranked by sample frequency
        heap = [(-w, int(s_)) for s_, w in wt.items()]
        heapq.heapify(heap)
        while heap and len(chosen) < cap:
            negw, s_ = heapq.heappop(heap)
            arr = np.array([s_], dtype=np.int64)
            for p in range(n):
                for q in range(n):
                    if p == q:
                        continue
                    new, _, ok = CS._excite(arr, p, q)
                    if ok[0]:
                        v = int(new[0])
                        if v not in seen:
                            seen.add(v)
                            chosen.append(v)
                            heapq.heappush(heap, (negw * 0.5, v))
                            if len(chosen) >= cap:
                                break
                if len(chosen) >= cap:
                    break
    return np.array(sorted(chosen), dtype=np.int64)


def scheduled_sqd(E, mu, a_raw, b_raw, cfg: SQDConfig, recover_fn=None, log=print):
    """a_raw / b_raw: per-shot alpha / beta bit-ints as measured (possibly out of sector if readout noise is on).
    recover_fn(a, b, occ_a, occ_b, seed) -> (a_in, b_in): configuration recovery (default: identity after post-selection).
    Returns dict(e, C, space (CompactSpace), stages=[...], d1, d2 if cfg.save_rdms)."""
    n = E["n"]
    nelec = (E["ne_a"], E["ne_b"])
    ok = (CS._popcount(a_raw) == nelec[0]) & (CS._popcount(b_raw) == nelec[1])
    if recover_fn is None:
        recover_fn = lambda a, b, oa, ob, seed: (a[ok], b[ok])
    prevA = prevB = None
    C_prev, E_prev = None, None
    wA = wB = {}
    stages = []
    occ_a = occ_b = None
    for k, (capA, capB) in enumerate(cfg.schedule):
        t0 = time.time()
        for it in range(max(1, cfg.recovery_iterations)):
            a_in, b_in = recover_fn(a_raw, b_raw, occ_a, occ_b, cfg.seed + 7 * k + it)
            ua, ca = np.unique(a_in, return_counts=True)
            ub, cb = np.unique(b_in, return_counts=True)
            if cfg.rank_by == "weight" and wA:
                ca = ca + 1e6 * np.array([wA.get(int(x), 0.0) for x in ua])
                cb = cb + 1e6 * np.array([wB.get(int(x), 0.0) for x in ub])
            keepA = prevA if (cfg.carryover and prevA is not None) else []
            keepB = prevB if (cfg.carryover and prevB is not None) else []
            A = _rank_and_cap(ua, ca, keepA, wA, capA, n, cfg.fill, cfg.rank_by)
            B = _rank_and_cap(ub, cb, keepB, wB, capB, n, cfg.fill, cfg.rank_by)
            cs = CS.CompactSpace(E, mu, A, B)
            c0 = None
            if C_prev is not None:
                c0 = np.zeros((cs.A.nx, cs.B.nx))
                ia = np.searchsorted(cs.A.X, prevA)
                ib = np.searchsorted(cs.B.X, prevB)
                okA = (ia < cs.A.nx) & (cs.A.X[np.minimum(ia, cs.A.nx - 1)] == prevA)
                okB = (ib < cs.B.nx) & (cs.B.X[np.minimum(ib, cs.B.nx - 1)] == prevB)
                c0[np.ix_(ia[okA], ib[okB])] = C_prev[np.ix_(okA, okB)]
            e, C = cs.diagonalize(c0=c0, tol=cfg.eig_tol, maxiter=cfg.eig_maxiter)
            # recovery occupancies for the next iteration / stage come from this wavefunction
            pa, pb = (C**2).sum(axis=1), (C**2).sum(axis=0)
            wA = {int(s_): float(w) for s_, w in zip(cs.A.X, pa)}
            wB = {int(s_): float(w) for s_, w in zip(cs.B.X, pb)}
            occ_a = (_bits(cs.A.X, n) * pa[:, None]).sum(axis=0) / pa.sum()
            occ_b = (_bits(cs.B.X, n) * pb[:, None]).sum(axis=0) / pb.sum()
            prevA, prevB, C_prev = cs.A.X.copy(), cs.B.X.copy(), C
        rec = dict(
            stage=k,
            cap=[int(capA), int(capB)],
            n_alpha=int(cs.A.nx),
            n_beta=int(cs.B.nx),
            dim=int(cs.A.nx * cs.B.nx),
            energy=float(e),
            dE=None if E_prev is None else float(e - E_prev),
            seconds=round(time.time() - t0, 1),
        )
        stages.append(rec)
        log(
            f"[{cfg.tag}] stage {k}: cap {capA}x{capB} -> {cs.A.nx}x{cs.B.nx} (dim {rec['dim']}) E={e:.8f}"
            + ("" if E_prev is None else f" dE={e - E_prev:+.2e}")
            + f" ({rec['seconds']}s)"
        )
        if cfg.save_wavefunction and cfg.save_every_stage:
            save_wavefunction(
                os.path.join(cfg.save_wavefunction, f"{cfg.tag}_stage{k}.npz"),
                cs,
                C,
                e,
                mu,
                cfg,
                k,
                dict(stages=json.dumps(stages)),
            )
        converged = (
            E_prev is not None and abs(e - E_prev) < cfg.stage_tol and (k + 1) >= cfg.min_stages
        )
        E_prev = e
        saturated = (
            cs.A.nx < capA and cs.B.nx < capB
        )  # cap exceeds what exists: further stages cannot grow
        if converged or saturated:
            log(
                f"[{cfg.tag}] stop after stage {k}: {'converged' if converged else 'subspace saturated (all reachable strings used)'}"
            )
            break
    out = dict(e=float(e), C=C, space=cs, stages=stages)
    if cfg.save_wavefunction:
        save_wavefunction(
            os.path.join(cfg.save_wavefunction, f"{cfg.tag}_final.npz"),
            cs,
            C,
            e,
            mu,
            cfg,
            len(stages) - 1,
            dict(stages=json.dumps(stages)),
        )
    return out
