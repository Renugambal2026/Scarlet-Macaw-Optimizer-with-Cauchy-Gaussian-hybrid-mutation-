# SMO-CGM — Scarlet Macaw Optimizer with Cauchy–Gaussian hybrid Mutation

A population-based metaheuristic inspired by the scarlet macaw (*Ara macao*), plus the full,
reproducible benchmark study used in the accompanying manuscript.

| Phase | Macaw behaviour | Operator |
|---|---|---|
| 1 | Pair-bond courtship & mating | mate = best (proximity rank + strength rank) in a random encounter group; `x + φ(x − x_mate)`, φ ~ U(−1, 1), applied to a fraction CR_m of genes |
| 2 | Flock foraging flights | DE/rand/1 (probability `p_e = 0.1 + 0.5(1 − t/T)`) or current-to-pbest/1 |
| 3 | Roosting & parental feeding | elites + `N(0, σ_pop)` local search |
| 4 | Escape / dispersal flights | Cauchy–Gaussian hybrid mutation of the leader, `λ1 = 1 − (t/T)²`, `λ2 = (t/T)²`; stagnation-triggered dispersal of the weakest 20 % |

Greedy (survivor) selection follows every phase.

## Install

```bash
pip install -r requirements.txt
```

Python ≥ 3.9. `opfunu` supplies the official CEC-2019/CEC-2022 shift, rotation and shuffle data.

## Use SMO-CGM on your own problem

```python
import numpy as np
from smocgm import smo_cgm
from smocgm.core import Problem

sphere = Problem("sphere", lambda X: (X ** 2).sum(1), lb=-100, ub=100, dim=30)
res = smo_cgm(sphere, N=50, max_fe=50_000, rng=np.random.default_rng(0))
print(res["best_f"], res["best_x"])
```

The objective receives a 2-D array (one row per candidate) and returns one value per row.

## Algorithms included

`smocgm/competitors.py` contains independent, vectorised re-implementations (from the
published equations) of:

| Code | Algorithm | Reference |
|---|---|---|
| WaOA | Walrus Optimization Algorithm | Trojovský & Dehghani, *Sci Rep* 13:8775 (2023) |
| COA | Crayfish Optimization Algorithm | Jia et al., *Artif Intell Rev* 56:1919 (2023) |
| HO | Hippopotamus Optimization | Amiri et al., *Sci Rep* 14:5032 (2024) |
| SBOA | Secretary Bird Optimization Algorithm | Fu et al., *Artif Intell Rev* 57:123 (2024) |
| BKA | Black-winged Kite Algorithm | Wang et al., *Artif Intell Rev* 57:98 (2024) |
| PO | Parrot Optimizer | Lian et al., *Comput Biol Med* 172:108064 (2024) |
| POA | Pufferfish Optimization Algorithm | Al-Baik et al., *Biomimetics* 9:65 (2024) |
| HoSeO | Hooded Seal Optimizer (reference) | Omar & Rahman, *Neural Comput Appl* 38:875 (2026) |

They are not the authors' original MATLAB codes.

## Test problems

* `bench_classical.py` – F1–F23 (D = 30 for F1–F13; F1–F7 and F9–F11 shifted to remove origin bias)
* `bench_cec.py` – CEC-2019 (10 functions) and CEC-2022 (12 functions, D = 10), vectorised;
  `bench_cec.check()` compares them with opfunu's reference implementation
* `bench_engineering.py` – welded beam, three-bar truss, tension/compression spring, gear train,
  25-bar space truss (direct-stiffness FEM, two load cases) and the court-case assignment problem
  (random-key decoding; exact optimum by the Hungarian method)

## Reproduce the paper

```bash
python scripts/run_main.py  experiments        2   # 9 algorithms x 54 problems x 30 runs (~25 min on 2 cores)
python scripts/run_extra.py experiments_extra  2   # ablation, sensitivity, search-behaviour runs
python scripts/make_figures.py experiments experiments_extra assets   # Fig. 1-25, Table 1-10 (CSV)
python manuscript/make_manuscript.py assets assets/manuscript/manuscript.json
node   manuscript/build_docx.js assets/manuscript/manuscript.json SMO-CGM_manuscript.docx   # needs `npm install docx`
```

Every run uses a recorded seed (`crc32` of suite, problem, algorithm and run index), and all
algorithms stop at the same number of function evaluations (N × 1000; N × 200 for the
assignment problem). Raw results are stored one pickle per algorithm–problem pair, and the
campaign resumes where it stopped.

## Repository layout

```
smocgm/            core.py (Problem, Evaluator), smo_cgm.py, competitors.py,
                   bench_classical.py, bench_cec.py, bench_engineering.py, runner.py, stats.py
scripts/           run_main.py, run_extra.py, make_figures.py
manuscript/        make_manuscript.py, builders.py, build_docx.js
```

## Licence

MIT (see `LICENSE`).
