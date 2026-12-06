"""Vectorised CEC-2019 (100-digit challenge) and CEC-2022 (D = 10) test suites.

The shift vectors, rotation matrices and shuffle permutations are the official
data files distributed with the `opfunu` package; the formulas follow opfunu's
transcription of the official C code. `check()` verifies every function against
opfunu's scalar implementation on random points.
"""
import numpy as np
from opfunu.cec_based import cec2019, cec2022
from .core import Problem

TWO_PI = 2 * np.pi


# ---------------------------------------------------------------- basic operators (row-wise)
def rastrigin(z):
    return (z ** 2 - 10 * np.cos(TWO_PI * z) + 10).sum(1)


def griewank(z):
    i = np.sqrt(np.arange(1, z.shape[1] + 1))
    return (z ** 2).sum(1) / 4000 - np.prod(np.cos(z / i), 1) + 1


_k = np.arange(21)
_ak, _bk = 0.5 ** _k, 3.0 ** _k


def weierstrass_norm(z):
    D = z.shape[1]
    t = (_ak * np.cos(TWO_PI * _bk * (z[..., None] + 0.5))).sum(-1).sum(1)
    c = D * (_ak * np.cos(np.pi * _bk)).sum()
    t0 = D * (_ak * np.cos(TWO_PI * _bk * 0.5)).sum()
    return (t - c) - (t0 - c)


def mod_schwefel(z):
    z = z + 4.209687462275036e2
    D = z.shape[1]
    a = np.fmod(np.abs(z), 500)
    hi = (500.0 + a) * np.sin(np.sqrt(500.0 - a)) - ((z - 500.0) / 100.) ** 2 / D
    lo = (-500.0 + a) * np.sin(np.sqrt(500.0 - a)) - ((z + 500.0) / 100.) ** 2 / D
    mid = z * np.sin(np.sqrt(np.abs(z)))
    fx = -np.where(z > 500, hi, np.where(z < -500, lo, mid))
    return fx.sum(1) + 4.189828872724338e2 * D


def schaffer_pairs(z):
    s = z ** 2 + np.roll(z, -1, axis=1) ** 2
    return (0.5 + (np.sin(np.sqrt(s)) ** 2 - 0.5) / (1 + 0.001 * s) ** 2).sum(1)


def happy_cat(z, shift=-1.0):
    z = z + shift
    D = z.shape[1]
    t1, t2 = z.sum(1), (z ** 2).sum(1)
    return np.abs(t2 - D) ** 0.25 + (0.5 * t2 + t1) / D + 0.5


def ackley(z):
    D = z.shape[1]
    return -20 * np.exp(-0.2 * np.sqrt((z ** 2).sum(1) / D)) - np.exp(np.cos(TWO_PI * z).sum(1) / D) + 20 + np.e


def rosenbrock(z):
    return (100 * (z[:, :-1] ** 2 - z[:, 1:]) ** 2 + (z[:, :-1] - 1) ** 2).sum(1)


def zakharov(z):
    t = (0.5 * z).sum(1)
    return (z ** 2).sum(1) + t ** 2 + t ** 4


def _rounder(x):
    t = 2 * x
    dec, inter = np.modf(t)
    t = np.where(t <= 0.0, inter - (dec >= 0.5), t)
    t = np.where(dec < 0.5, inter, t)
    t = np.where(dec >= 0.5, inter + 1, t)
    return np.where(np.abs(x) < 0.5, x, t / 2)


def noncont_rastrigin(z):
    y = _rounder(z)
    return 2 * rastrigin(y)       # opfunu sums the Rastrigin terms of y and of roll(y)


def levy(z, shift=1.0):
    x = z + shift
    w = 1 + (x - 1) / 4
    t1 = np.sin(np.pi * w[:, 0]) ** 2 + (w[:, -1] - 1) ** 2 * (1 + np.sin(TWO_PI * w[:, -1]) ** 2)
    t2 = ((w[:, :-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:, :-1] + 1) ** 2)).sum(1)
    return t1 + t2


def bent_cigar(z):
    return z[:, 0] ** 2 + 1e6 * (z[:, 1:] ** 2).sum(1)


def hgbat(z, shift=-1.0):
    z = z + shift
    D = z.shape[1]
    t1, t2 = z.sum(1), (z ** 2).sum(1)
    return np.abs(t2 ** 2 - t1 ** 2) ** 0.5 + (0.5 * t2 + t1) / D + 0.5


_j2 = 2.0 ** np.arange(1, 33)


def katsuura(z):
    D = z.shape[1]
    v = z[..., None] * _j2
    temp = (np.abs(v - np.round(v)) / _j2).sum(-1)
    i = np.arange(1, D + 1)
    return (np.prod((1 + i * temp) ** (10.0 / D ** 1.2), 1) - 1) * 10 / D ** 2


def schaffer_f7(z):
    D = z.shape[1]
    t = z[:, :-1] ** 2 + z[:, 1:] ** 2
    r = (np.sqrt(t) * (np.sin(50. * t ** 0.2) + 1)).sum(1)
    return (r / (D - 1)) ** 2


def grie_rosen(z):
    z = z + 1.0
    zn = np.roll(z, -1, axis=1)
    temp = 100.0 * (z ** 2 - zn) ** 2 + (z - 1.0) ** 2
    return (temp ** 2 / 4000.0 - np.cos(temp) + 1.0).sum(1)


def elliptic(z):
    D = z.shape[1]
    return (10 ** (6.0 * np.arange(D) / (D - 1)) * z ** 2).sum(1)


def discus(z):
    return 1e6 * z[:, 0] ** 2 + (z[:, 1:] ** 2).sum(1)


def weight(d, delta):
    D = d.shape[1]
    s = (d ** 2).sum(1)
    with np.errstate(divide="ignore"):
        w = np.where(s != 0, np.sqrt(1.0 / np.where(s == 0, 1, s)) * np.exp(-s / (2 * D * delta ** 2)), 1e99)
    return w


def chebyshev(X):
    n, D = X.shape
    sample = 32 * D
    dxa = np.zeros(D); dxa[:2] = [1.0, 1.2]
    for i in range(2, D):
        dxa[i] = 2.4 * dxa[i - 1] - dxa[i - 2]
    dx = dxa[-1]
    y = -1 + np.arange(sample + 1) * (2.0 / sample)
    px = np.repeat(X[:, :1], sample + 1, 1)
    for j in range(1, D):
        px = y * px + X[:, j:j + 1]
    out = np.where((px < -1) | (px > 1), (1.0 - np.abs(px)) ** 2, 0).sum(1)
    pz = (1.2 * X[:, 1:]).sum(1) + X[:, 0]
    out = out + 2 * np.where(pz < dx, pz ** 2, 0)
    return out


def inv_hilbert(X):
    n, D = X.shape
    b = int(np.sqrt(D))
    i, j = np.indices((b, b))
    H = 1.0 / (i + j + 1)
    M = X.reshape(n, b, b)
    Y = H @ M @ H.T
    return np.abs(Y - np.eye(b)).sum((1, 2))


_LJmin = np.array([-1., -3., -6., -9.103852, -12.712062, -16.505384, -19.821489, -24.113360])


def lennard_jones(X):
    n, D = X.shape
    k = D // 3
    P = X.reshape(n, k, 3)
    s = np.zeros(n)
    for a in range(k - 1):
        for b in range(a + 1, k):
            ed = ((P[:, a] - P[:, b]) ** 2).sum(1)
            ud = ed ** 3
            with np.errstate(divide="ignore", over="ignore"):
                s += np.where(ud > 1e-10, (1.0 / np.where(ud > 1e-10, ud, 1) - 2.0) / np.where(ud > 1e-10, ud, 1), 1e20)
    return s - _LJmin[k - 2]


# ---------------------------------------------------------------- suites
def _rot(M, X, o, scale=1.0, add=0.0):
    return (scale * (X - o)) @ M.T + add


def build_cec2019():
    probs = []
    info = [
        ("CEC01", "Storn's Chebyshev polynomial fitting"), ("CEC02", "Inverse Hilbert matrix"),
        ("CEC03", "Lennard-Jones minimum energy cluster"), ("CEC04", "Shifted rotated Rastrigin"),
        ("CEC05", "Shifted rotated Griewank"), ("CEC06", "Shifted rotated Weierstrass"),
        ("CEC07", "Shifted rotated Schwefel"), ("CEC08", "Shifted rotated expanded Schaffer F6"),
        ("CEC09", "Shifted rotated Happy Cat"), ("CEC10", "Shifted rotated Ackley")]
    for k in range(1, 11):
        ref = getattr(cec2019, f"F{k}2019")()
        D, b = ref.ndim, ref.f_bias
        if k == 1:
            f = lambda X, b=b: chebyshev(X) + b
        elif k == 2:
            f = lambda X, b=b: inv_hilbert(X) + b
        elif k == 3:
            f = lambda X, b=b: lennard_jones(X) + b
        else:
            M, o = ref.f_matrix, ref.f_shift
            g = {4: rastrigin, 5: griewank, 6: weierstrass_norm, 7: mod_schwefel,
                 8: schaffer_pairs, 9: happy_cat, 10: ackley}[k]
            sc = 0.005 if k == 8 else 1.0
            f = (lambda X, M=M, o=o, g=g, sc=sc, b=b: g(_rot(M, X, o, sc)) + b)
        # every CEC-2019 function has its optimum at 1 (Price et al. 2018); opfunu's f_global
        # attribute differs for F2 and F3, so the documented value is used for error reporting
        p = Problem(info[k - 1][0], f, ref.lb, ref.ub, D, 1.0, suite="CEC2019")
        p.long_name = info[k - 1][1]
        p.ref = ref
        probs.append(p)
    return probs


def build_cec2022(D=10):
    probs = []
    names = ["Shifted rotated Zakharov", "Shifted rotated Rosenbrock", "Shifted rotated expanded Schaffer f6",
             "Shifted rotated non-continuous Rastrigin", "Shifted rotated Levy", "Hybrid function 1 (N=3)",
             "Hybrid function 2 (N=6)", "Hybrid function 3 (N=5)", "Composition function 1 (N=5)",
             "Composition function 2 (N=3)", "Composition function 3 (N=5)", "Composition function 4 (N=6)"]
    for k in range(1, 13):
        ref = getattr(cec2022, f"F{k}2022")(ndim=D)
        b = ref.f_bias
        if k <= 5:
            M, o = ref.f_matrix, ref.f_shift
            if k == 1:
                f = lambda X, M=M, o=o, b=b: zakharov(_rot(M, X, o)) + b
            elif k == 2:
                f = lambda X, M=M, o=o, b=b: rosenbrock(_rot(M, X, o, 2.048 / 100, 1.0)) + b
            elif k == 3:
                f = lambda X, M=M, o=o, b=b: schaffer_pairs(_rot(M, X, o, 0.5 / 100)) + b
            elif k == 4:
                f = lambda X, M=M, o=o, b=b: noncont_rastrigin(_rot(M, X, o, 5.12 / 100)) + b
            else:
                f = lambda X, M=M, o=o, b=b: levy(_rot(M, X, o, 5.12 / 100)) + b
        elif k <= 8:
            M, o = ref.f_matrix, ref.f_shift
            sh = ref.f_shuffle[:D]
            if k == 6:
                cuts = [ref.n1, ref.n2, D]; gs = [bent_cigar, hgbat, rastrigin]
            elif k == 7:
                cuts = [ref.n1, ref.n2, ref.n3, ref.n4, ref.n5, D]
                gs = [hgbat, katsuura, ackley, rastrigin, mod_schwefel, schaffer_f7]
            else:
                cuts = [ref.n1, ref.n2, ref.n3, ref.n4, D]
                gs = [katsuura, happy_cat, grie_rosen, mod_schwefel, ackley]

            def f(X, M=M, o=o, sh=sh, cuts=cuts, gs=gs, b=b):
                mz = (X - o)[:, sh] @ M.T
                s, start = b, 0
                for c, g in zip(cuts, gs):
                    s = s + g(mz[:, start:c]); start = c
                return s
        else:
            M, O = ref.f_matrix, ref.f_shift
            if k == 9:
                spec = [(rosenbrock, 2.048 / 100, 1.0), (elliptic, 1, 0), (bent_cigar, 1, 0), (discus, 1, 0), (elliptic, 1, 0)]
            elif k == 10:
                spec = [(mod_schwefel, 1000. / 100, 0), (rastrigin, 5.12 / 100, 0), (hgbat, 5 / 100, 0)]
            elif k == 11:
                spec = [(schaffer_pairs, 0.5 / 100, 0), (mod_schwefel, 1000. / 100, 0), (griewank, 600. / 100, 0),
                        (rosenbrock, 2.048 / 100, 0), (rastrigin, 1, 0)]
            else:
                spec = [(hgbat, 5. / 100, 0), (rastrigin, 5.12 / 100, 0), (mod_schwefel, 1000. / 100, 0),
                        (bent_cigar, 1, 0), (elliptic, 1, 0), (schaffer_pairs, 1, 0)]
            lam, bias, dl = np.array(ref.lamdas, float), np.array(ref.bias, float), ref.xichmas

            def f(X, M=M, O=O, spec=spec, lam=lam, bias=bias, dl=dl, b=b):
                gs, ws = [], []
                for i, (g, sc, ad) in enumerate(spec):
                    z = (sc * (X - O[0])) @ M[i * D:(i + 1) * D, :].T + ad   # opfunu shifts all by O[0]
                    gs.append(lam[i] * g(z) + bias[i])
                    ws.append(weight(X - O[i], dl[i]))
                gs, ws = np.array(gs), np.array(ws)
                ws = ws / ws.sum(0)
                return (ws * gs).sum(0) + b
        p = Problem(f"CEC{k:02d}", f, ref.lb, ref.ub, D, ref.f_global, suite="CEC2022")
        p.long_name = names[k - 1]
        p.ref = ref
        probs.append(p)
    return probs


def check(n=20, seed=0):
    """Largest relative deviation from opfunu's scalar implementation for each function."""
    rng = np.random.default_rng(seed)
    out = {}
    for suite, probs in (("2019", build_cec2019()), ("2022", build_cec2022())):
        for p in probs:
            X = p.lb + rng.random((n, p.dim)) * (p.ub - p.lb)
            X = np.vstack([X, p.ref.x_global if np.ndim(p.ref.x_global) == 1 else p.ref.x_global[0]])
            mine = p(X)
            ref = np.array([p.ref.evaluate(x) for x in X])
            out[f"{suite}-{p.name}"] = float(np.max(np.abs(mine - ref) / (np.abs(ref) + 1e-12)))
    return out
