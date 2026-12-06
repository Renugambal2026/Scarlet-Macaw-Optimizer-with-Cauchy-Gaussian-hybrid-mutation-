"""Real-world problems: four classical constrained engineering designs, the 25-bar
space truss (two load cases, matrix-stiffness FEM) and the generalised
assignment of court cases to justice teams.

Constraints are handled with a static penalty, f + 1e6 * sum(v + v^2), v = max(0, g), for the
continuous designs (1e4 per normalised violation for the truss); the penalised value
is what the optimisers minimise, and `feasible()` reports whether a design meets all
constraints.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from .core import Problem

PEN = 1e6


def _pen(f, G):
    """Exact (linear) plus quadratic static penalty; the linear term keeps the penalised
    optimum feasible, the quadratic term steers strongly infeasible designs back."""
    v = np.nan_to_num(np.maximum(0, G), nan=1e10, posinf=1e10)
    return f + PEN * (v.sum(1) + (v ** 2).sum(1))


# --------------------------------------------------------------- welded beam
def welded_g(X):
    h, l, t, b = X.T
    P, L, E, G = 6000., 14., 30e6, 12e6
    tmax, smax, dmax = 13600., 30000., 0.25
    tp = P / (np.sqrt(2) * h * l)
    M = P * (L + l / 2)
    R = np.sqrt(l ** 2 / 4 + ((h + t) / 2) ** 2)
    J = 2 * (np.sqrt(2) * h * l * (l ** 2 / 12 + ((h + t) / 2) ** 2))
    tpp = M * R / J
    tau = np.sqrt(tp ** 2 + 2 * tp * tpp * l / (2 * R) + tpp ** 2)
    sig = 6 * P * L / (b * t ** 2)
    dlt = 4 * P * L ** 3 / (E * t ** 3 * b)
    Pc = 4.013 * E * np.sqrt(t ** 2 * b ** 6 / 36) / L ** 2 * (1 - t / (2 * L) * np.sqrt(E / (4 * G)))
    return np.stack([tau - tmax, sig - smax, h - b,
                     0.10471 * h ** 2 + 0.04811 * t * b * (14 + l) - 5, 0.125 - h,
                     dlt - dmax, P - Pc], 1)


def welded_f(X):
    h, l, t, b = X.T
    return 1.10471 * h ** 2 * l + 0.04811 * t * b * (14 + l)


# --------------------------------------------------------------- three-bar truss
def truss3_g(X):
    x1, x2 = X.T
    P = sg = 2.0
    den = np.sqrt(2) * x1 ** 2 + 2 * x1 * x2
    return np.stack([(np.sqrt(2) * x1 + x2) / den * P - sg, x2 / den * P - sg,
                     1 / (np.sqrt(2) * x2 + x1) * P - sg], 1)


def truss3_f(X):
    return (2 * np.sqrt(2) * X[:, 0] + X[:, 1]) * 100


# --------------------------------------------------------------- tension/compression spring
def spring_g(X):
    d, Dm, N = X.T
    return np.stack([1 - Dm ** 3 * N / (71785 * d ** 4),
                     (4 * Dm ** 2 - d * Dm) / (12566 * (Dm * d ** 3 - d ** 4)) + 1 / (5108 * d ** 2) - 1,
                     1 - 140.45 * d / (Dm ** 2 * N), (d + Dm) / 1.5 - 1], 1)


def spring_f(X):
    d, Dm, N = X.T
    return (N + 2) * Dm * d ** 2


# --------------------------------------------------------------- gear train
def gear_f(X):
    X = np.round(X)
    return (1 / 6.931 - (X[:, 1] * X[:, 2]) / (X[:, 0] * X[:, 3])) ** 2


# --------------------------------------------------------------- 25-bar space truss
NODES = np.array([[-37.5, 0, 200], [37.5, 0, 200], [-37.5, 37.5, 100], [37.5, 37.5, 100],
                  [37.5, -37.5, 100], [-37.5, -37.5, 100], [-100, 100, 0], [100, 100, 0],
                  [100, -100, 0], [-100, -100, 0]], float)
GROUPS = [[(1, 2)],
          [(1, 4), (2, 3), (1, 5), (2, 6)],
          [(2, 5), (2, 4), (1, 3), (1, 6)],
          [(3, 6), (4, 5)],
          [(3, 4), (5, 6)],
          [(3, 10), (6, 7), (4, 9), (5, 8)],
          [(3, 8), (4, 7), (6, 9), (5, 10)],
          [(3, 7), (4, 8), (5, 9), (6, 10)]]
MEMBERS = [(a - 1, b - 1, g) for g, grp in enumerate(GROUPS) for a, b in grp]
SIG_C = np.array([35092, 11590, 17305, 35092, 35092, 6759, 6959, 11082], float)
SIG_T = 40000.0
E_T, RHO, DMAX = 1e7, 0.1, 0.35
LOADS = []
_l1 = np.zeros((10, 3)); _l1[0] = [1000, 10000, -5000]; _l1[1] = [0, 10000, -5000]
_l1[2] = [500, 0, 0]; _l1[5] = [500, 0, 0]
_l2 = np.zeros((10, 3)); _l2[0] = [0, 20000, -5000]; _l2[1] = [0, -20000, -5000]
LOADS = [_l1.ravel(), _l2.ravel()]
FREE = np.arange(18)                       # nodes 1-6 free, 7-10 pinned
_mi = np.array([m[0] for m in MEMBERS]); _mj = np.array([m[1] for m in MEMBERS])
_mg = np.array([m[2] for m in MEMBERS])
_vec = NODES[_mj] - NODES[_mi]
_len = np.linalg.norm(_vec, axis=1)
_dir = _vec / _len[:, None]


_KU = np.zeros((25, 30, 30))                # unit-area element stiffness matrices
for _e in range(25):
    _k = E_T / _len[_e] * np.outer(_dir[_e], _dir[_e])
    _ii = np.r_[3 * _mi[_e]:3 * _mi[_e] + 3]; _jj = np.r_[3 * _mj[_e]:3 * _mj[_e] + 3]
    _KU[_e][np.ix_(_ii, _ii)] += _k; _KU[_e][np.ix_(_jj, _jj)] += _k
    _KU[_e][np.ix_(_ii, _jj)] -= _k; _KU[_e][np.ix_(_jj, _ii)] -= _k
_KUF = _KU[:, FREE][:, :, FREE]
_PF = np.array([L[FREE] for L in LOADS]).T   # (18, 2)


def truss25_analyse(A8):
    """Batch analysis. A8: (n, 8) group areas. Returns weight (n,), stress (n,2,25), disp (n,2,18)."""
    A8 = np.atleast_2d(A8)
    A = A8[:, _mg]
    Kf = np.einsum("ne,eij->nij", A, _KUF)
    Uf = np.linalg.solve(Kf, np.broadcast_to(_PF, (len(A), 18, 2)))      # (n,18,2)
    U = np.zeros((len(A), 2, 30))
    U[:, :, FREE] = Uf.transpose(0, 2, 1)
    Ui = U.reshape(len(A), 2, 10, 3)
    strain = ((Ui[:, :, _mj] - Ui[:, :, _mi]) * _dir).sum(-1) / _len
    stress = E_T * strain
    w = RHO * (A * _len).sum(1)
    return w, stress, U[:, :, FREE]


def truss25_viol(A8):
    w, s, u = truss25_analyse(A8)
    n = len(w)
    lim_c = SIG_C[_mg]
    v = np.concatenate([np.maximum(0, s / SIG_T - 1).reshape(n, -1),
                        np.maximum(0, -s / lim_c - 1).reshape(n, -1),
                        np.maximum(0, np.abs(u) / DMAX - 1).reshape(n, -1)], 1)
    return w, v


def truss25_f(X):
    w, v = truss25_viol(X)
    return w + 1e4 * v.sum(1)              # static penalty on normalised violations


# --------------------------------------------------------------- generalised assignment (court cases)
def gap_cost(n, seed=11):
    """Hours needed by justice team j to resolve case i (integers 10-50)."""
    return np.random.default_rng(seed + n).integers(10, 51, (n, n)).astype(float)


def gap_problem(n):
    C = gap_cost(n)
    r, c = linear_sum_assignment(C)
    opt = C[r, c].sum()

    def f(X):
        perm = np.argsort(X, axis=1)          # random-key decoding: case perm[j] -> team j
        return C[perm, np.arange(n)].sum(1)
    p = Problem(f"GAP {n}x{n}", f, 0, 1, n, opt, suite="GAP")
    p.C = C
    return p


# --------------------------------------------------------------- registry
def build():
    probs = []
    pw = Problem("Welded beam", lambda X: _pen(welded_f(X), welded_g(X)),
                 [0.1, 0.1, 0.1, 0.1], [2, 10, 10, 2], 4, 1.724852, suite="ENG")
    pw.obj, pw.g, pw.vars = welded_f, welded_g, ["h", "l", "t", "b"]
    p3 = Problem("Three-bar truss", lambda X: _pen(truss3_f(X), truss3_g(X)),
                 [0, 0], [1, 1], 2, 263.895843, suite="ENG")
    p3.obj, p3.g, p3.vars = truss3_f, truss3_g, ["A1", "A2"]
    ps = Problem("Tension/compression spring", lambda X: _pen(spring_f(X), spring_g(X)),
                 [0.05, 0.25, 2.0], [2.0, 1.3, 15.0], 3, 0.012665, suite="ENG")
    ps.obj, ps.g, ps.vars = spring_f, spring_g, ["d", "D", "N"]
    pg = Problem("Gear train", gear_f, 12, 60, 4, 2.70086e-12, integer=np.ones(4, bool), suite="ENG")
    pg.obj, pg.g, pg.vars = gear_f, None, ["Td", "Tb", "Ta", "Tf"]
    pt = Problem("25-bar space truss", truss25_f, 0.01, 3.4, 8, 545.2, suite="ENG")
    pt.obj, pt.g, pt.vars = None, None, [f"A{i}" for i in range(1, 9)]
    return [pw, p3, ps, pg, pt]


def feasible(p, x, tol=1e-6):
    x = np.atleast_2d(x)
    if p.name == "25-bar space truss":
        return bool(truss25_viol(x[:1])[1].sum() <= tol)
    if p.g is None:
        return True
    return bool((p.g(x) <= tol).all())
