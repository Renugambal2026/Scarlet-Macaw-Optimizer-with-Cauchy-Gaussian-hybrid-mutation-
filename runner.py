"""Parallel experiment runner: 30 independent, seeded runs of every algorithm on every problem.

Results are written one file per (suite, problem, algorithm) under `out_dir/raw/`, so an
interrupted campaign resumes where it stopped.
"""
import os
import pickle
import time
import zlib
import numpy as np
from multiprocessing import Pool

from . import ALGORITHMS, bench_classical, bench_cec, bench_engineering

SUITES = {
    "classical": dict(build=bench_classical.build, N=50, iters=1000),
    "CEC2019": dict(build=bench_cec.build_cec2019, N=80, iters=1000),
    "CEC2022": dict(build=bench_cec.build_cec2022, N=80, iters=1000),
    "ENG": dict(build=bench_engineering.build, N=50, iters=1000),
    "GAP": dict(build=lambda: [bench_engineering.gap_problem(n) for n in (10, 15, 20, 30)], N=80, iters=200),
}
_CACHE = {}


def get_problems(suite):
    if suite not in _CACHE:
        _CACHE[suite] = SUITES[suite]["build"]()
    return _CACHE[suite]


def seed_of(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode())


def run_one(args):
    suite, pi, alg, runs, out_dir, kw, tag = args
    prob = get_problems(suite)[pi]
    name = f"{suite}__{prob.name.replace('/', '-').replace(' ', '_')}__{tag or alg}.pkl"
    path = os.path.join(out_dir, "raw", name)
    if os.path.exists(path):
        return path
    N, iters = SUITES[suite]["N"], SUITES[suite]["iters"]
    max_fe = N * iters
    best, curves, times, xs = [], [], [], []
    for r in range(runs):
        rng = np.random.default_rng(seed_of(suite, prob.name, tag or alg, r))
        t0 = time.process_time()
        res = ALGORITHMS[alg](prob, N, max_fe, rng, **(kw or {}))
        times.append(time.process_time() - t0)
        best.append(res["best_f"]); curves.append(res["curve"]); xs.append(res["best_x"])
    rec = dict(suite=suite, problem=prob.name, alg=tag or alg, best=np.array(best),
               curves=np.array(curves), time=np.array(times), x=np.array(xs), max_fe=max_fe, N=N)
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(rec, fh)
    os.replace(path + ".tmp", path)
    return path


def run_campaign(suites, algs, out_dir, runs=30, procs=2, kw=None, tag=None, problems=None):
    os.makedirs(os.path.join(out_dir, "raw"), exist_ok=True)
    tasks = []
    for s in suites:
        n = len(get_problems(s))
        for pi in (problems if problems is not None else range(n)):
            for a in algs:
                tasks.append((s, pi, a, runs, out_dir, kw, tag))
    # heaviest first for better load balance
    tasks.sort(key=lambda t: (t[0] != "CEC2019", t[0] != "CEC2022"))
    with Pool(procs) as pool:
        for i, _ in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1)):
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(tasks)} done", flush=True)
    return len(tasks)


def quick_eval(args):
    """(suite, problem index, algorithm, list of seeds, kwargs) -> list of best values."""
    suite, pi, alg, seeds, kw = args
    prob = get_problems(suite)[pi]
    N, iters = SUITES[suite]["N"], SUITES[suite]["iters"]
    return [ALGORITHMS[alg](prob, N, N * iters, np.random.default_rng(s), **(kw or {}))["best_f"]
            for s in seeds]


def load(out_dir):
    recs = []
    raw = os.path.join(out_dir, "raw")
    for f in sorted(os.listdir(raw)):
        if f.endswith(".pkl"):
            with open(os.path.join(raw, f), "rb") as fh:
                recs.append(pickle.load(fh))
    return recs
