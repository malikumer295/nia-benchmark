# Benchmarking nature-inspired optimisers (PSO, Bat Algorithm, ACO_R)

Code and raw results for the paper *System Benchmarking of Nature-Inspired Optimisers:
PSO vs. Bat Algorithm vs. ACO_R on Continuous Test Functions* (Research Methods WS2026, group G5, TU Wien).

All three algorithms run in the same Python code, see the objective only through a counting
wrapper and get the same budget and the same random seeds.

## Setup

You need Python 3.9 or newer (tested with 3.11 and 3.13) and about 100 MB of disk space.
Open a terminal in the folder that contains `bench.py`, then:

Windows (PowerShell or cmd):

    py -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

macOS / Linux:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Then check the installation (15 tests, about a second):

    python -m unittest discover -s tests

The paper's runs used Python 3.15.2, numpy 2.5.5 and scipy 1.18.1, but any recent versions work.
Only numpy, scipy and matplotlib are needed (no compiler, no other packages).
On Windows use `python` instead of `python3` if `python3` is not found.

## Quick start

    python bench.py demo                                  # D=10, 5 runs, about 15 seconds, with statistics and charts
    python bench.py run --mode full --workers 4           # the experiment of the paper (720 runs)
    python bench.py analyze results/full                  # statistics and charts again from runs.csv
    python bench.py sensitivity                           # parameter sensitivity (Sphere and Rastrigin, D=10)

`python bench.py <command> -h` lists all options. Results go to `results/<mode>/`.

## Reproducing the paper

The paper uses `--mode full`: D = 10 and 30, Sphere, Rosenbrock, Ackley and Rastrigin, 30 runs
per problem, budget 10 000 x D evaluations, base seed 2026 (3 x 8 x 30 = 720 runs).

* `python bench.py verify results/full` re-runs a few stored runs and checks that they give the same
  final errors (relative difference below 1e-9) and the same evaluation counts for every target.
  On a different machine the last digits can differ; the evaluation counts must be identical.
* `python bench.py analyze results/full` rebuilds `results/full/analysis/` (tables, tests, charts).
  The numbers in the paper come from `summary.csv`, `stats_pairwise.csv`, `stats_kruskal.csv` and `friedman.json`.
* `curves.csv` (convergence curves) is not shipped; `run` recreates it and the convergence plot is skipped without it.
* Runtimes depend on the machine and on the number of workers. The paper's runtimes come from 4 parallel
  workers, so use `--workers 1` for clean timing.

## What is in the experiment

| | Setting |
|---|---|
| Budget | 10 000 x D function evaluations, enforced by `Evaluator` (it refuses to evaluate more) |
| Runs | 30 independent runs per algorithm and problem |
| Seeds | `seed = base + 100000 * function_index + 1000 * D + run`, the same for every algorithm (common random numbers) |
| Functions | Sphere [-100, 100], Rosenbrock [-30, 30], Ackley [-32.768, 32.768], Rastrigin [-5.12, 5.12]; minimum 0 |
| Error floor | final errors below 1e-8 are set to 1e-8 (CEC convention) |
| Criteria | quality: median final error; efficiency: ERT to 1e-2, runtime ECDF over 8 targets, ms per 1000 evaluations; robustness: success rate (error <= 1e-2) |
| Statistics | Kruskal-Wallis per problem; pairwise Mann-Whitney U with Holm correction and Vargha-Delaney A12; Friedman test over the 8 problems and Nemenyi critical difference |

Default parameters (`nia/algorithms.py`):

| Algorithm | Parameters |
|---|---|
| PSO (global best) | N = 30, w = 0.7298, c1 = c2 = 1.49618, vmax = 0.2 x range |
| Bat (variant of Yang 2010) | N = 30, f in [0, 2], A0 = 1, r0 = 0.5, alpha = gamma = 0.9, velocity clipped to the range |
| ACO_R (Socha and Dorigo 2008) | archive k = 50, m = 2 new solutions per iteration, q = 1e-4, xi = 0.85 |
| GA (baseline, not in the paper's run) | N = 30, BLX-0.5, Gaussian mutation, 1 elite |

## Things to know

* **Bat is a variant**, not a copy of Yang's algorithm (docstring in `algorithms.py` lists the differences).
  The result for Bat holds for these parameters only; `fmax` changes the Sphere error by almost seven orders of magnitude.
* **ACO_R with q = 1e-4 (and 1e-3) always samples around the best archive member**: the rank weights of
  all other solutions underflow to exactly 0. It then works like a (1+m) evolution strategy, which fits its good
  results on Sphere and Rosenbrock. The sensitivity runs for q = 1e-4 and q = 1e-3 are identical for this reason.
* **The optimum is in or next to the centre of the box**: exactly at the centre for Sphere, Ackley and Rastrigin, at (1, ..., 1) for Rosenbrock. `--shift`
  moves it to a fixed random point (80 % of the box, same point for every algorithm and run) for a check
  of this threat to validity: `python bench.py run --mode full --shift --out results/full_shifted`.
* **Interrupted runs** can be continued with `--resume`: finished runs are kept in `partial.jsonl`.
  Do not resume if the runtimes matter, because they would come from different sessions.
* `config.json` stores the parameters, library versions, hardware and a hash of the code (`code_sha256`).
