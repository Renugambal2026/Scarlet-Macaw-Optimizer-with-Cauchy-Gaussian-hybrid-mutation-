"""Competitor algorithms (nature-inspired, published 2023-2026), re-implemented in
vectorised NumPy from the update equations of the original papers.

  WaOA  Walrus Optimization Algorithm        Trojovsky & Dehghani, Sci Rep 2023
  COA   Crayfish Optimization Algorithm      Jia, Peng & Rao, Artif Intell Rev 2023
  HO    Hippopotamus Optimization            Amiri et al., Sci Rep 2024
  SBOA  Secretary Bird Optimization          Fu et al., Artif Intell Rev 2024
  BKA   Black-winged Kite Algorithm          Wang et al., Artif Intell Rev 2024
  PO    Parrot Optimizer                     Lian et al., Comput Biol Med 2024
  POA   Pufferfish Optimization Algorithm    Al-Baik et al., Biomimetics 2024
  HoSeO Hooded Seal Optimizer (reference)    Omar & Rahman, Neural Comput Appl 2026

These are independent re-implementations (not the authors' MATLAB code). Each
loop is vectorised over the population, but the per-individual equations,
parameter values and selection rules follow the original descriptions. All
algorithms stop at the same budget of function evaluations.
"""
import numpy as np
from .core import Evaluator, init_pop, levy, greedy


def _clip(X, lb, ub):
    return np.clip(X, lb, ub)


def _out(ev):
    return dict(best_f=ev.best_f, best_x=ev.best_x, curve=ev.curve(), nfe=ev.nfe)


def _peer(rng, n):
    k = rng.integers(0, n - 1, n)
    return k + (k >= np.arange(n))       # random index != i


# ----------------------------------------------------------------------------- WaOA
def waoa(problem, N, max_fe, rng):
    lb, ub, D = problem.lb, problem.ub, problem.dim
    ev = Evaluator(problem, max_fe)
    X = init_pop(rng, N, lb, ub); F = ev(X)
    t = 0
    while not ev.done:
        t += 1
        # Phase 1 feeding: move towards the strongest walrus
        SW = X[np.argmin(F)]
        I = rng.integers(1, 3, (N, 1))
        Xn = _clip(X + rng.random((N, D)) * (SW - I * X), lb, ub)
        X, F = greedy(X, F, Xn, ev(Xn))
        if ev.done: break
        # Phase 2 migration: towards / away from a random walrus
        k = _peer(rng, N)
        better = (F[k] < F)[:, None]
        I = rng.integers(1, 3, (N, 1))
        Xn = np.where(better, X + rng.random((N, D)) * (X[k] - I * X),
                      X + rng.random((N, D)) * (X - X[k]))
        Xn = _clip(Xn, lb, ub)
        X, F = greedy(X, F, Xn, ev(Xn))
        if ev.done: break
        # Phase 3 escaping / fighting: local search in a shrinking box
        lbl, ubl = lb / t, ub / t
        Xn = _clip(X + (lbl + rng.random((N, D)) * (ubl - lbl)), lb, ub)
        X, F = greedy(X, F, Xn, ev(Xn))
    return _out(ev)


# ----------------------------------------------------------------------------- COA
def coa(problem, N, max_fe, rng):
    lb, ub, D = problem.lb, problem.ub, problem.dim
    ev = Evaluator(problem, max_fe)
    X = init_pop(rng, N, lb, ub); F = ev(X)
    T_est = max(1, max_fe // N)
    t = 0
    Xg = X[np.argmin(F)].copy(); fg = F.min()
    C1, C3, mu, sig = 0.2, 3.0, 25.0, 3.0
    while not ev.done:
        t += 1
        C2 = 2 - t / T_est
        temp = rng.random() * 15 + 20
        XL = X[np.argmin(F)]
        Xshade = (Xg + XL) / 2
        if temp > 30:
            r = rng.random(N)[:, None] < 0.5
            z = rng.integers(0, N, N)
            Xn = np.where(r, X + C2 * rng.random((N, D)) * (Xshade - X),   # summer resort
                          X - X[z] + Xshade)                                # competition
        else:
            pfood = C1 * (1 / (np.sqrt(2 * np.pi) * sig)) * np.exp(-(temp - mu) ** 2 / (2 * sig ** 2))
            Q = C3 * rng.random(N) * (np.abs(F) + 1e-300) / (abs(fg) + 1e-300)
            big = (Q > (C3 + 1) / 2)[:, None]
            Xfood = np.where(big, np.exp(-1 / np.maximum(Q, 1e-12))[:, None] * Xg, Xg)
            th = 2 * np.pi * rng.random((N, D))
            Xn = np.where(big, X + Xfood * pfood * (np.cos(th) - np.sin(th)),
                          (X - Xg) * pfood + pfood * rng.random((N, D)) * X)
        Xn = _clip(Xn, lb, ub)
        X, F = greedy(X, F, Xn, ev(Xn))
        if F.min() < fg:
            fg = F.min(); Xg = X[np.argmin(F)].copy()
    return _out(ev)


# ----------------------------------------------------------------------------- HO
def ho(problem, N, max_fe, rng):
    lb, ub, D = problem.lb, problem.ub, problem.dim
    ev = Evaluator(problem, max_fe)
    X = init_pop(rng, N, lb, ub); F = ev(X)
    T_est = max(1, max_fe // int(2.5 * N))
    t = 0
    half = N // 2
    while not ev.done:
        t += 1
        Dh = X[np.argmin(F)]
        # Phase 1: position in the river or pond (exploration)
        I1 = rng.integers(1, 3, (N, 1)); I2 = rng.integers(1, 3, (N, 1))
        y1 = rng.random((N, 1))
        Xm = X + y1 * (Dh - I1 * X)                                   # male hippopotamus
        MG = np.empty_like(X)
        for i in range(N):
            g = rng.choice(N, rng.integers(1, N + 1), replace=False)
            MG[i] = X[g].mean(0)
        A = rng.integers(0, 2, (N, 1)); B = rng.integers(0, 2, (N, 1))
        hset = np.stack([I2 * rng.random((N, D)) + (1 - A),
                         2 * rng.random((N, D)) - 1,
                         rng.random((N, D)),
                         I1 * rng.random((N, D)) + (1 - B),
                         rng.random((N, 1)) * np.ones((N, D))])
        h = hset[rng.integers(0, 5, N), np.arange(N)]
        Tf = np.exp(-t / T_est)
        if Tf > 0.6:
            Xf = X + h * (Dh - I2 * MG)
        else:
            Xf = np.where(rng.random((N, 1)) > 0.5, X + h * (MG - Dh),
                          lb + rng.random((N, D)) * (ub - lb))
        Xn = np.where((np.arange(N) < half)[:, None], Xm, Xf)
        Xn = _clip(Xn, lb, ub)
        X, F = greedy(X, F, Xn, ev(Xn))
        if ev.done: break
        # Phase 2: defence against predators (second half of the herd)
        idx = np.arange(half, N); n2 = len(idx)
        pred = lb + rng.random((n2, D)) * (ub - lb)
        Fp = ev(pred)
        if ev.done: break
        dist = np.abs(pred - X[idx]) + 1e-12
        RL = 0.05 * levy(rng, (n2, D))
        b = rng.uniform(2, 4, (n2, 1)); c = rng.uniform(1, 1.5, (n2, 1))
        d = rng.uniform(2, 3, (n2, 1)); gg = rng.uniform(-1, 1, (n2, 1))
        fac = b / (c - d * np.cos(2 * np.pi * gg))
        Xn = np.where((Fp < F[idx])[:, None], RL * pred + fac * (1 / dist),
                      RL * pred + fac * (1 / (2 * dist + rng.random((n2, D)))))
        Xn = _clip(Xn, lb, ub)
        Xs, Fs = greedy(X[idx], F[idx], Xn, ev(Xn))
        X[idx], F[idx] = Xs, Fs
        if ev.done: break
        # Phase 3: escaping from the predator (exploitation)
        lbl, ubl = lb / t, ub / t
        s = rng.integers(0, 3, N)
        sset = np.stack([2 * rng.random((N, D)) - 1,
                         rng.normal(0, 1, (N, 1)) * np.ones((N, D)),
                         rng.normal(0, 1, (N, D))])
        S = sset[s, np.arange(N)]
        Xn = _clip(X + rng.random((N, 1)) * (lbl + S * (ubl - lbl)), lb, ub)
        X, F = greedy(X, F, Xn, ev(Xn))
    return _out(ev)


# ----------------------------------------------------------------------------- SBOA
def sboa(problem, N, max_fe, rng):
    lb, ub, D = problem.lb, problem.ub, problem.dim
    ev = Evaluator(problem, max_fe)
    X = init_pop(rng, N, lb, ub); F = ev(X)
    T_est = max(1, max_fe // (2 * N))
    t = 0
    while not ev.done:
        t += 1
        p = min(t / T_est, 1.0)
        Xb = X[np.argmin(F)]
        # Exploration: hunting strategy (searching, consuming, attacking prey)
        if p < 1 / 3:
            r1 = rng.integers(0, N, N); r2 = rng.integers(0, N, N)
            Xn = X + (X[r1] - X[r2]) * rng.random((N, D))
        elif p < 2 / 3:
            RB = rng.normal(0, 1, (N, D))
            Xn = Xb + np.exp(p ** 4) * (RB - 0.5) * (Xb - X)
        else:
            RL = 0.5 * levy(rng, (N, D))
            Xn = Xb + ((1 - p) ** (2 * p)) * X * RL
        Xn = _clip(Xn, lb, ub)
        X, F = greedy(X, F, Xn, ev(Xn))
        if ev.done: break
        # Exploitation: escape strategy (camouflage or fly/run away)
        Xb = X[np.argmin(F)]
        RB = rng.normal(0, 1, (N, D))
        K = np.round(1 + rng.random((N, 1)))
        xr = init_pop(rng, N, lb, ub)
        Xn = np.where(rng.random((N, 1)) < 0.5,
                      Xb + (2 * RB - 1) * (1 - p) ** 2 * X,
                      X + rng.normal(0, 1, (N, D)) * (xr - K * X))
        Xn = _clip(Xn, lb, ub)
        X, F = greedy(X, F, Xn, ev(Xn))
    return _out(ev)


# ----------------------------------------------------------------------------- BKA
def bka(problem, N, max_fe, rng):
    lb, ub, D = problem.lb, problem.ub, problem.dim
    ev = Evaluator(problem, max_fe)
    X = init_pop(rng, N, lb, ub); F = ev(X)
    T_est = max(1, max_fe // (2 * N))
    t = 0; pp = 0.9
    while not ev.done:
        t += 1
        n = 0.05 * np.exp(-2 * (min(t / T_est, 1.0)) ** 2)
        # Attacking behaviour
        r = rng.random((N, 1))
        Xn = np.where(pp < r, X + n * (1 + np.sin(r)) * X, X + n * (2 * r - 1) * X)
        Xn = _clip(Xn, lb, ub)
        X, F = greedy(X, F, Xn, ev(Xn))
        if ev.done: break
        # Migration behaviour (Cauchy-guided by the leader)
        L = X[np.argmin(F)]
        k = rng.integers(0, N, N)
        m = 2 * np.sin(rng.random((N, 1)) + np.pi / 2)
        C = rng.standard_cauchy((N, D))
        Xn = np.where((F < F[k])[:, None], X + C * (X - L), X + C * (L - m * X))
        Xn = _clip(Xn, lb, ub)
        X, F = greedy(X, F, Xn, ev(Xn))
    return _out(ev)


# ----------------------------------------------------------------------------- PO
def po(problem, N, max_fe, rng):
    lb, ub, D = problem.lb, problem.ub, problem.dim
    ev = Evaluator(problem, max_fe)
    X = init_pop(rng, N, lb, ub); F = ev(X)
    T_est = max(1, max_fe // N)
    t = 0
    while not ev.done:
        t += 1
        p = min(t / T_est, 1.0)
        Xb = ev.best_x if ev.best_x is not None else X[np.argmin(F)]
        Xmean = X.mean(0)
        St = rng.integers(1, 5, N)[:, None]
        L = levy(rng, (N, D))
        forage = (X - Xb) * L + rng.random((N, 1)) * (1 - p) ** (2 * p) * Xmean
        stay = X + Xb * L + rng.random((N, 1)) * np.ones((N, D))
        H = rng.random((N, 1))
        comm = np.where(H <= 0.2, X + 0.2 * rng.random((N, 1)) * (1 - p) * (X - Xmean),
                        X + 0.2 * rng.random((N, 1)) * np.exp(-p / rng.random((N, 1))))
        fear = X + rng.random((N, 1)) * np.cos(0.5 * np.pi * p) * (Xb - X) \
            - np.cos(rng.random((N, 1)) * np.pi) * p ** (2 / T_est) * (X - Xb)
        Xn = np.select([St == 1, St == 2, St == 3], [forage, stay, comm], fear)
        X = _clip(Xn, lb, ub)
        F = ev(X)
    return _out(ev)


# ----------------------------------------------------------------------------- POA
def poa(problem, N, max_fe, rng):
    lb, ub, D = problem.lb, problem.ub, problem.dim
    ev = Evaluator(problem, max_fe)
    X = init_pop(rng, N, lb, ub); F = ev(X)
    t = 0
    while not ev.done:
        t += 1
        # Phase 1: predator attack towards a pufferfish (exploration)
        SP = np.empty_like(X)
        for i in range(N):
            cand = np.flatnonzero(F < F[i])
            j = rng.choice(cand) if len(cand) else int(np.argmin(F))
            SP[i] = X[j]
        I = rng.integers(1, 3, (N, 1))
        Xn = _clip(X + rng.random((N, D)) * (SP - I * X), lb, ub)
        X, F = greedy(X, F, Xn, ev(Xn))
        if ev.done: break
        # Phase 2: defence mechanism (exploitation)
        Xn = _clip(X + (1 - 2 * rng.random((N, D))) * (ub - lb) / t, lb, ub)
        X, F = greedy(X, F, Xn, ev(Xn))
    return _out(ev)


# ----------------------------------------------------------------------------- HoSeO
def hoseo(problem, N, max_fe, rng, alpha0=0.60, alpha1=0.99, mr0=0.25, mr1=0.40,
          af0=0.30, af1=0.70, elite_ratio=0.09, scale=0.05, beta=1.5):
    """Hooded Seal Optimizer, rebuilt from Eqs. (1)-(23) of Omar & Rahman (2026)."""
    lb, ub, D = problem.lb, problem.ub, problem.dim
    ev = Evaluator(problem, max_fe)
    X = init_pop(rng, N, lb, ub); F = ev(X)
    T_est = max(1, max_fe // N)
    t = 0
    while not ev.done:
        t += 1
        p = min(t / T_est, 1.0); sp = np.sqrt(p)
        order = np.argsort(F); X, F = X[order], F[order]
        # Phase 1 mating
        Nm = max(1, int(round(N * (mr0 + (mr1 - mr0) * sp))))
        males = np.arange(Nm); fem = np.arange(Nm, N)
        Nf = max(1, int(round(len(fem) * (af0 + (af1 - af0) * sp))))
        avail = rng.choice(fem, min(Nf, len(fem)), replace=False) if len(fem) else males[:1]
        Fm = F[males] + np.finfo(float).eps * rng.random(Nm)
        dist = np.sqrt(((X[avail][:, None, :] - X[males][None, :, :]) ** 2).sum(-1))
        rd = np.argsort(np.argsort(dist, axis=1), axis=1)
        rf = np.argsort(np.argsort(Fm))[None, :]
        sel = males[np.argmin(rd + rf, axis=1)]
        alpha = alpha0 + (alpha1 - alpha0) * p ** 0.25
        off = _clip(alpha * X[sel] + (1 - alpha) * X[avail], lb, ub)
        Fo = ev(off)
        if ev.done: break
        ne = max(1, int(round(N * elite_ratio)))
        pool_X = np.vstack([off, X[:ne], X[ne:]])
        pool_F = np.concatenate([Fo, F[:ne], F[ne:]])
        # new population = offspring + elites + next best remaining
        keep = list(range(len(off))) + list(range(len(off), len(off) + ne))
        rest = np.arange(len(off) + ne, len(pool_F))
        rest = rest[np.argsort(pool_F[rest])][:max(0, N - len(keep))]
        keep = np.array(keep + list(rest))[:N]
        X, F = pool_X[keep], pool_F[keep]
        # Phase 2 mentoring of the elites
        order = np.argsort(F); X, F = X[order], F[order]
        if t % 3 == 0:
            Xe = X[:ne] + scale * levy(rng, (ne, D), beta) * (ub - lb)
        else:
            Xe = X[:ne] + 0.2 * (1 - sp) * (rng.random((ne, D)) - 0.5) * (ub - lb)
        Xe = _clip(Xe, lb, ub)
        Xs, Fs = greedy(X[:ne], F[:ne], Xe, ev(Xe))
        X[:ne], F[:ne] = Xs, Fs
        if ev.done: break
        # Phase 3 seasonal movement (every third iteration)
        if t % 3 == 0:
            j = rng.permutation(N)
            RF = rng.integers(1, 3, (N, 1))
            Xn = np.where((F[j] < F)[:, None], X + rng.random((N, D)) * (X[j] - RF * X), X)
            mv = F[j] < F
            if mv.any():
                Xn = _clip(Xn, lb, ub)
                Fn = F.copy(); Fn[mv] = ev(Xn[mv])
                X, F = Xn, Fn
    return _out(ev)


ALGORITHMS = {
    "WaOA": waoa, "COA": coa, "HO": ho, "SBOA": sboa,
    "BKA": bka, "PO": po, "POA": poa, "HoSeO": hoseo,
}

YEARS = {"WaOA": 2023, "COA": 2023, "HO": 2024, "SBOA": 2024, "BKA": 2024,
         "PO": 2024, "POA": 2024, "HoSeO": 2026}
