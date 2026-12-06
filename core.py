"""Core utilities: problem wrapper, budget-aware evaluator, random helpers.

All optimisers in this package are compared under an identical budget of
function evaluations (FEs), which is the fairest protocol when algorithms use
different numbers of evaluations per iteration.
"""
import math
import numpy as np


class Problem:
    """A minimisation problem with box bounds and a vectorised objective.

    f : callable mapping an (n, dim) array to an (n,) array of costs.
    integer : optional boolean mask of integer-valued variables (rounded before evaluation).
    """

    def __init__(self, name, f, lb, ub, dim, fmin=None, integer=None, suite=""):
        self.name = name
        self.f = f
        self.dim = dim
        self.lb = np.broadcast_to(np.asarray(lb, float), (dim,)).copy()
        self.ub = np.broadcast_to(np.asarray(ub, float), (dim,)).copy()
        self.fmin = fmin
        self.integer = integer
        self.suite = suite

    def __call__(self, X):
        X = np.atleast_2d(X)
        if self.integer is not None:
            X = X.copy()
            X[:, self.integer] = np.round(X[:, self.integer])
        return np.asarray(self.f(X), float).reshape(-1)


class Evaluator:
    """Counts FEs, tracks the best-so-far solution and records the convergence history.

    Evaluations beyond the budget are computed but ignored for best tracking, so the
    reported best is exactly the best within `max_fe` evaluations.
    """

    def __init__(self, problem, max_fe):
        self.p = problem
        self.max_fe = int(max_fe)
        self.nfe = 0
        self.best_f = np.inf
        self.best_x = None
        self.hist_fe = []
        self.hist_f = []

    def __call__(self, X):
        X = np.atleast_2d(X)
        F = self.p(X)
        F = np.where(np.isfinite(F), F, 1e300)
        remaining = self.max_fe - self.nfe
        if remaining > 0:
            k = min(remaining, len(F))
            j = int(np.argmin(F[:k]))
            if F[j] < self.best_f:
                self.best_f = float(F[j])
                self.best_x = X[j].copy()
        self.nfe += len(F)
        self.hist_fe.append(min(self.nfe, self.max_fe))
        self.hist_f.append(self.best_f)
        return F

    @property
    def done(self):
        return self.nfe >= self.max_fe

    def curve(self, n_points=200):
        """Best-so-far cost on an evenly spaced FE grid (n_points values)."""
        grid = np.linspace(self.max_fe / n_points, self.max_fe, n_points)
        fe = np.asarray(self.hist_fe)
        fv = np.asarray(self.hist_f)
        idx = np.searchsorted(fe, grid, side="right") - 1
        idx = np.clip(idx, 0, len(fv) - 1)
        return fv[idx]


def clip(X, lb, ub):
    return np.clip(X, lb, ub)


def init_pop(rng, n, lb, ub):
    return lb + rng.random((n, len(lb))) * (ub - lb)


def levy(rng, shape, beta=1.5):
    """Mantegna's algorithm for Levy-stable steps."""
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
             (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.normal(0, sigma, shape)
    v = rng.normal(0, 1, shape)
    return u / np.abs(v) ** (1 / beta)


def greedy(X, F, Xn, Fn):
    """Keep the better of the old and new solution, row by row."""
    m = Fn < F
    X = X.copy(); F = F.copy()
    X[m] = Xn[m]; F[m] = Fn[m]
    return X, F
