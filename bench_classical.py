"""The 23 classical benchmark functions (F1-F23), vectorised over rows.

F1-F13 are used in D = 30. To remove the origin bias that lets some
algorithms 'find' an optimum sitting exactly at x = 0, F1-F7 and F9-F11 are
shifted by a fixed vector o (seed 2024, |o_j| <= 0.4*ub); F8 (Schwefel),
F12 and F13 (penalised) already have their optimum away from the origin.
F14-F23 are the standard fixed-dimension functions.
"""
import numpy as np
from .core import Problem

DIM = 30


def _u(x, a, k, m):
    return np.where(x > a, k * (x - a) ** m, np.where(x < -a, k * (-x - a) ** m, 0.0))


_a14 = np.array([[-32, -16, 0, 16, 32] * 5,
                 [v for v in (-32, -16, 0, 16, 32) for _ in range(5)]], float)
_a15 = np.array([.1957, .1947, .1735, .16, .0844, .0627, .0456, .0342, .0323, .0235, .0246])
_b15 = 1 / np.array([.25, .5, 1, 2, 4, 6, 8, 10, 12, 14, 16])
_a19 = np.array([[3, 10, 30], [.1, 10, 35], [3, 10, 30], [.1, 10, 35]], float)
_c19 = np.array([1, 1.2, 3, 3.2])
_p19 = np.array([[.3689, .117, .2673], [.4699, .4387, .747], [.1091, .8732, .5547], [.03815, .5743, .8828]])
_a20 = np.array([[10, 3, 17, 3.5, 1.7, 8], [.05, 10, 17, .1, 8, 14],
                 [3, 3.5, 1.7, 10, 17, 8], [17, 8, .05, 10, .1, 14]], float)
_p20 = np.array([[.1312, .1696, .5569, .0124, .8283, .5886], [.2329, .4135, .8307, .3736, .1004, .9991],
                 [.2348, .1415, .3522, .2883, .3047, .6650], [.4047, .8828, .8732, .5743, .1091, .0381]])
_aSH = np.array([[4, 4, 4, 4], [1, 1, 1, 1], [8, 8, 8, 8], [6, 6, 6, 6], [3, 7, 3, 7],
                 [2, 9, 2, 9], [5, 5, 3, 3], [8, 1, 8, 1], [6, 2, 6, 2], [7, 3.6, 7, 3.6]], float)
_cSH = np.array([.1, .2, .2, .4, .4, .6, .3, .7, .5, .5])


def _shekel(m):
    def f(X):
        s = np.zeros(len(X))
        for i in range(m):
            s -= 1.0 / (((X - _aSH[i]) ** 2).sum(1) + _cSH[i])
        return s
    return f


def _hart(A, P):
    def f(X):
        s = np.zeros(len(X))
        for i in range(4):
            s -= _c19[i] * np.exp(-(A[i] * (X - P[i]) ** 2).sum(1))
        return s
    return f


def _noise_seed():
    return np.random.default_rng()


def build(dim=DIM, seed=2024):
    rng = np.random.default_rng(seed)
    D = dim
    idx = np.arange(1, D + 1)
    probs = []

    def add(name, f, lb, ub, d, fmin, shift=False):
        if shift:
            o = rng.uniform(-0.4, 0.4, d) * ub
            g = (lambda ff, oo: (lambda X: ff(X - oo)))(f, o)
        else:
            g = f
        probs.append(Problem(name, g, lb, ub, d, fmin, suite="classical"))

    noise = np.random.default_rng(seed + 7)
    add("F1", lambda X: (X ** 2).sum(1), -100, 100, D, 0, True)
    add("F2", lambda X: np.abs(X).sum(1) + np.prod(np.abs(X), 1), -10, 10, D, 0, True)
    add("F3", lambda X: (np.cumsum(X, 1) ** 2).sum(1), -100, 100, D, 0, True)
    add("F4", lambda X: np.abs(X).max(1), -100, 100, D, 0, True)
    add("F5", lambda X: (100 * ((X[:, 1:] + 1) - (X[:, :-1] + 1) ** 2) ** 2 + X[:, :-1] ** 2).sum(1),
        -30, 30, D, 0, True)
    add("F6", lambda X: (np.floor(X + 0.5) ** 2).sum(1), -100, 100, D, 0, True)
    add("F7", lambda X: (idx * X ** 4).sum(1) + noise.random(len(X)), -1.28, 1.28, D, 0, True)
    add("F8", lambda X: (-X * np.sin(np.sqrt(np.abs(X)))).sum(1), -500, 500, D, -418.9829 * D)
    add("F9", lambda X: (X ** 2 - 10 * np.cos(2 * np.pi * X) + 10).sum(1), -5.12, 5.12, D, 0, True)
    add("F10", lambda X: -20 * np.exp(-0.2 * np.sqrt((X ** 2).mean(1))) - np.exp(np.cos(2 * np.pi * X).mean(1))
        + 20 + np.e, -32, 32, D, 0, True)
    add("F11", lambda X: (X ** 2).sum(1) / 4000 - np.prod(np.cos(X / np.sqrt(idx)), 1) + 1, -600, 600, D, 0, True)

    def f12(X):
        y = 1 + (X + 1) / 4
        return (np.pi / D) * (10 * np.sin(np.pi * y[:, 0]) ** 2
                              + (((y[:, :-1] - 1) ** 2) * (1 + 10 * np.sin(np.pi * y[:, 1:]) ** 2)).sum(1)
                              + (y[:, -1] - 1) ** 2) + _u(X, 10, 100, 4).sum(1)

    def f13(X):
        return 0.1 * (np.sin(3 * np.pi * X[:, 0]) ** 2
                      + (((X[:, :-1] - 1) ** 2) * (1 + np.sin(3 * np.pi * X[:, 1:]) ** 2)).sum(1)
                      + (X[:, -1] - 1) ** 2 * (1 + np.sin(2 * np.pi * X[:, -1]) ** 2)) + _u(X, 5, 100, 4).sum(1)
    add("F12", f12, -50, 50, D, 0)
    add("F13", f13, -50, 50, D, 0)

    def f14(X):
        s = np.zeros(len(X))
        for j in range(25):
            s += 1.0 / (j + 1 + ((X - _a14[:, j]) ** 6).sum(1))
        return 1.0 / (1 / 500 + s)

    def f15(X):
        x1, x2, x3, x4 = X.T
        num = x1[:, None] * (_b15 ** 2 + _b15 * x2[:, None])
        den = _b15 ** 2 + _b15 * x3[:, None] + x4[:, None]
        return ((_a15 - num / den) ** 2).sum(1)

    add("F14", f14, -65.536, 65.536, 2, 0.998004)
    add("F15", f15, -5, 5, 4, 0.0003075)
    add("F16", lambda X: 4 * X[:, 0] ** 2 - 2.1 * X[:, 0] ** 4 + X[:, 0] ** 6 / 3 + X[:, 0] * X[:, 1]
        - 4 * X[:, 1] ** 2 + 4 * X[:, 1] ** 4, -5, 5, 2, -1.0316285)
    add("F17", lambda X: (X[:, 1] - 5.1 / (4 * np.pi ** 2) * X[:, 0] ** 2 + 5 / np.pi * X[:, 0] - 6) ** 2
        + 10 * (1 - 1 / (8 * np.pi)) * np.cos(X[:, 0]) + 10, [-5, 0], [10, 15], 2, 0.397887)

    def f18(X):
        x1, x2 = X[:, 0], X[:, 1]
        a = 1 + (x1 + x2 + 1) ** 2 * (19 - 14 * x1 + 3 * x1 ** 2 - 14 * x2 + 6 * x1 * x2 + 3 * x2 ** 2)
        b = 30 + (2 * x1 - 3 * x2) ** 2 * (18 - 32 * x1 + 12 * x1 ** 2 + 48 * x2 - 36 * x1 * x2 + 27 * x2 ** 2)
        return a * b
    add("F18", f18, -2, 2, 2, 3.0)
    add("F19", _hart(_a19, _p19), 0, 1, 3, -3.86278)
    add("F20", _hart(_a20, _p20), 0, 1, 6, -3.32237)
    add("F21", _shekel(5), 0, 10, 4, -10.1532)
    add("F22", _shekel(7), 0, 10, 4, -10.4029)
    add("F23", _shekel(10), 0, 10, 4, -10.5364)
    return probs


TYPE = {**{f"F{i}": "Unimodal" for i in range(1, 8)},
        **{f"F{i}": "Multimodal" for i in range(8, 14)},
        **{f"F{i}": "Fixed-dim multimodal" for i in range(14, 24)}}
