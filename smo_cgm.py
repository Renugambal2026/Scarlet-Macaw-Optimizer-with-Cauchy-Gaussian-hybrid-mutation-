"""Scarlet Macaw Optimizer with Cauchy-Gaussian hybrid Mutation (SMO-CGM).

Biological metaphor (Ara macao):
  Phase 1  Pair-bond courtship and mating  - each macaw meets a random group of
           flock members and bonds with the one that is best on proximity rank +
           strength (fitness) rank; the offspring copies a few genes (rate CR_m)
           of x_i + phi*(x_i - x_mate), phi ~ U(-1, 1) (mutual allopreening).
           mate_mode="blend" gives the alternative alpha-weighted blend of the two
           parents, kept for the ablation study.
  Phase 2  Flock foraging flights          - long-distance flights to new clay
           licks / feeding trees (DE/rand-type exploration) or following
           experienced flock members (current-to-pbest exploitation).
  Phase 3  Roosting and parental feeding   - elite birds refine their positions
           locally with steps scaled by the flock's spread.
  Phase 4  Cauchy-Gaussian hybrid mutation - the flock leader (best macaw)
           is perturbed by lambda1*Cauchy + lambda2*Gaussian noise, with
           lambda1 = 1-(t/T)^2 (heavy-tailed jumps early) and lambda2 = (t/T)^2
           (fine Gaussian steps late); a stagnation-triggered dispersal re-seeds
           the weakest birds around the leader with the same operator.

Every phase uses greedy (survivor) selection, so a bird never loses quality.
The `use_*` switches and keyword parameters exist for the ablation and the
sensitivity studies.
"""
import numpy as np
from .core import Evaluator, init_pop


def _bounce(Xn, Xo, lb, ub):
    """Out-of-bound coordinates are placed midway between the parent and the bound."""
    lo = Xn < lb
    hi = Xn > ub
    Xn = np.where(lo, (lb + Xo) / 2, Xn)
    Xn = np.where(hi, (ub + Xo) / 2, Xn)
    return Xn


def _binomial(rng, Xi, V, CR):
    n, d = Xi.shape
    mask = rng.random((n, d)) < np.reshape(CR, (-1, 1))
    mask[np.arange(n), rng.integers(0, d, n)] = True
    return np.where(mask, V, Xi)


def _rand_idx(rng, n, k):
    """k distinct random indices per row, each different from the row index."""
    R = rng.random((n, n))
    np.fill_diagonal(R, 2.0)
    return np.argpartition(R, k, axis=1)[:, :k]


def smo_cgm(problem, N, max_fe, rng, alpha0=0.5, alpha1=0.95, elite_ratio=0.1,
            pbest_ratio=0.1, n_mut=3, stall_limit=20, disperse_ratio=0.2,
            mutation="hybrid", mate_mode="courtship", mate_cr=0.2, encounter="random", k_frac=0.2,
            disperse_mode="global", use_mating=True, use_foraging=True, use_roost=True,
            use_cgm=True, track=False):
    lb, ub, D = problem.lb, problem.ub, problem.dim
    ev = Evaluator(problem, max_fe)
    X = init_pop(rng, N, lb, ub)
    F = ev(X)
    best_prev = ev.best_f
    stall = 0
    div_hist, it_fe, mean_f, traj, snaps = [], [], [], [], []
    span = ub - lb
    E = max(1, int(np.ceil(elite_ratio * N)))
    P = max(2, int(np.ceil(pbest_ratio * N)))
    k_near = max(2, int(np.ceil(k_frac * N)))

    while not ev.done:
        p = min(ev.nfe / max_fe, 1.0)          # progress ratio t/T (by evaluations)

        # ---------------- Phase 1: pair-bond courtship and mating ----------------
        if use_mating and not ev.done:
            alpha = alpha0 + (alpha1 - alpha0) * np.sqrt(p)
            if encounter == "nearest":
                Dm = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
                np.fill_diagonal(Dm, np.inf)
                near = np.argsort(Dm, axis=1)[:, :k_near]        # k nearest candidate mates
            else:                                                 # random encounter group, sorted by distance
                near = _rand_idx(rng, N, k_near)
                dd = ((X[near] - X[:, None, :]) ** 2).sum(-1)
                near = np.take_along_axis(near, np.argsort(dd, axis=1), 1)
            rank_f = np.empty(N); rank_f[np.argsort(F)] = np.arange(N)
            score = np.arange(k_near)[None, :] + rank_f[near]      # proximity rank + strength rank
            mate = near[np.arange(N), np.argmin(score, axis=1)]
            if mate_mode == "blend":
                i_better = F <= F[mate]
                Xb = np.where(i_better[:, None], X, X[mate])
                Xw = np.where(i_better[:, None], X[mate], X)
                sig = 2.0 * (1 - p)
                child = alpha * Xb + (1 - alpha) * Xw + sig * (rng.random((N, D)) - 0.5) * np.abs(Xb - Xw)
                child = _binomial(rng, X, child, 0.9)
            else:
                phi = rng.uniform(-1, 1, (N, D))
                child = X + phi * (X - X[mate])
                child = _binomial(rng, X, child, mate_cr)
            child = _bounce(child, X, lb, ub)
            Fc = ev(child)
            m = Fc < F
            X[m], F[m] = child[m], Fc[m]

        # ---------------- Phase 2: flock foraging flights ----------------
        if use_foraging and not ev.done:
            order = np.argsort(F)
            Fi = np.clip(rng.normal(0.5, 0.15, N), 0.1, 1.0)[:, None]
            CR = rng.uniform(0.6, 1.0, N)
            r = _rand_idx(rng, N, 3)
            pb = order[rng.integers(0, P, N)]
            pe = 0.1 + 0.5 * (1 - p)                              # probability of a long flight
            explore = rng.random(N) < pe
            V_far = X[r[:, 0]] + Fi * (X[r[:, 1]] - X[r[:, 2]])
            V_near = X + Fi * (X[pb] - X) + Fi * (X[r[:, 0]] - X[r[:, 1]])
            V = np.where(explore[:, None], V_far, V_near)
            V = _binomial(rng, X, V, CR)
            V = _bounce(V, X, lb, ub)
            Fv = ev(V)
            m = Fv < F
            X[m], F[m] = V[m], Fv[m]

        sd = X.std(axis=0) + 1e-12 * span

        # ---------------- Phase 3: roosting / parental feeding ----------------
        if use_roost and not ev.done:
            eidx = np.argsort(F)[:E]
            Xe = X[eidx] + rng.normal(0, 1, (E, D)) * sd * rng.random((E, 1))
            Xe = _bounce(Xe, X[eidx], lb, ub)
            Fe = ev(Xe)
            m = Fe < F[eidx]
            X[eidx[m]], F[eidx[m]] = Xe[m], Fe[m]

        # ---------------- Phase 4: Cauchy-Gaussian hybrid mutation ----------------
        if use_cgm and not ev.done:
            if mutation == "hybrid":
                lam1, lam2 = 1 - p ** 2, p ** 2
            elif mutation == "cauchy":
                lam1, lam2 = 1.0, 0.0
            else:  # "gauss"
                lam1, lam2 = 0.0, 1.0
            ib = int(np.argmin(F))
            noise = lam1 * rng.standard_cauchy((n_mut, D)) + lam2 * rng.normal(0, 1, (n_mut, D))
            Xm = X[ib] + sd * noise
            Xm = _bounce(Xm, np.repeat(X[ib][None], n_mut, 0), lb, ub)
            Fm = ev(Xm)
            j = int(np.argmin(Fm))
            if Fm[j] < F[ib]:
                X[ib], F[ib] = Xm[j], Fm[j]
            # stagnation-triggered dispersal of the weakest birds
            stall = stall + 1 if ev.best_f >= best_prev - 1e-15 * abs(best_prev) else 0
            best_prev = min(best_prev, ev.best_f)
            if stall >= stall_limit and not ev.done:
                k = max(1, int(disperse_ratio * N))
                worst = np.argsort(F)[-k:]
                ib = int(np.argmin(F))
                noise = lam1 * rng.standard_cauchy((k, D)) + lam2 * rng.normal(0, 1, (k, D))
                if disperse_mode == "global":
                    Xd = X[ib] + 0.5 * span * (1 - p) * noise * rng.random((k, 1)) + sd * rng.normal(0, 1, (k, D))
                else:   # "local": dispersal around the leader on the flock's own scale
                    Xd = X[ib] + sd * noise
                Xd = np.clip(Xd, lb, ub)
                X[worst], F[worst] = Xd, ev(Xd)
                stall = 0

        if track:
            c = X.mean(axis=0)
            div_hist.append(np.mean(np.abs(X - c) / span))
            it_fe.append(ev.nfe)
            mean_f.append(F.mean())
            traj.append(X[0, 0])
            snaps.append(X.copy())

    out = dict(best_f=ev.best_f, best_x=ev.best_x, curve=ev.curve(), nfe=ev.nfe)
    if track:
        out.update(div=np.array(div_hist), it_fe=np.array(it_fe), mean_f=np.array(mean_f),
                   traj=np.array(traj), snaps=np.array(snaps))
    return out
