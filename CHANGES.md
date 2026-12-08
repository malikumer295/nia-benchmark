# Changes to the code of the paper

The algorithms, test functions and seeds are unchanged, so every result in `results/full` is still
produced by this code (checked: see below).

## Fixed
* `nia/table.py` was missing from the zip, so nothing could be imported. It is now included
  (it reads and writes the CSV files; a round trip of `runs.csv` gives the same file).
* The y-axis label of the ECDF figure said "(function, target) pairs", but the plot counts
  (function, target, run) triples. The label is fixed and the figure in the paper was redrawn with it.
* `analyze` needed `curves.csv`, which is not in `results/full`. It now skips the convergence plot if the file is missing.
* `Evaluator` treats a NaN objective value as infinity, so it can never count as the best value.
* The docstring said "Bat Algorithm - Yang 2010 (f in [0, 2], ...)". It now lists how this variant differs from Yang.

## Added
* Nemenyi critical difference and pairwise rank comparison in the analysis (printed and stored in `friedman.json`).
  The paper's CD = 1.17 (k = 3, N = 8) was calculated by hand before.
* `python bench.py verify <results folder>`: re-runs stored runs and compares them with `runs.csv`.
* `--resume`: continue an interrupted experiment (finished runs are saved after every run).
* `--shift`: shifted-optimum versions of the four functions (off by default).
* `code_sha256`, `shifted` and `resumed_runs` in `config.json`.
* `tests/` with 15 unit tests; `README.md`.

## Checked
* All 720 runs of the full experiment were re-run from scratch with the original algorithms (untouched snapshot
  of this code) on a Linux machine and compared with `results/full/runs.csv`: every evaluation count
  (`evals_used` and all eight `evals_to_*` columns) is identical. 641 final errors are bit-identical; of the other 79,
  16 are below the 1e-8 error floor and 63 differ by at most 1e-11 relative (floating-point noise between machines).
  Re-analysing the re-run gives the same medians, success rates, ERT, ranks, Friedman test and Nemenyi result.
* The edited code (this version) was also run in full: all 720 runs again, and the full sensitivity experiment (15 runs, 5000*D budget). Every evaluation count is identical to `results/full/runs.csv`; 641 final errors are bit-identical, 704 agree to 1e-9 relative, and the other 16 are below 3.3e-14 (under the 1e-8 error floor, so no result changes). The six sensitivity indices equal the stored ones exactly (PSO w 10.53 / 1.23, Bat fmax 6.89 / 0.13, ACO_R q 0.00 / 0.92) and all 30 median lines of the log are identical.
* Re-analysing the stored `runs.csv` with this code gives the same `summary.csv`, `stats_pairwise.csv`, `stats_kruskal.csv`,
  `friedman_ranks_per_problem.csv` and `results_table.tex` as in `results/full/analysis` (apart from Windows/Linux line endings).
* Runtime ratios do not depend on the machine: ACO_R needs about 22 times (paper machine) and 22 times (re-run on a
  2-core Linux machine with 4 workers) the time per evaluation of PSO.
