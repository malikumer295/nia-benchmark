#!/usr/bin/env python3
"""Benchmarking nature-inspired algorithms - command-line entry point.

  python bench.py demo                          # live demo: quick run + analysis (about 15 s)
  python bench.py run --mode full --workers 4   # full experiment for poster/paper
  python bench.py analyze results/full          # statistics + charts
  python bench.py single --algo pso --func rastrigin --dim 10 --run 3 --mode full
  python bench.py verify results/full           # re-run a few stored runs and compare them
  python bench.py run --mode full --shift --out results/full_shifted   # shifted optimum (opt-in)
  python bench.py sensitivity                   # parameter-sensitivity experiment

Run `python bench.py <command> -h` for all options.
"""
import argparse
import json
import os
import sys

import numpy as np


from nia.algorithms import ALGORITHMS
from nia.functions import FUNCTIONS
from nia.runner import MODES, run_experiment, run_one, seed_for
from nia.table import read_csv, select

DEFAULT_ALGOS = ["pso", "bat", "acor"]
HERE = os.path.dirname(os.path.abspath(__file__))


def cmd_run(args):
    m = MODES[args.mode]
    outdir = args.out or os.path.join(HERE, "results", args.mode)
    run_experiment(outdir, args.algos, args.funcs, args.dims or m["dims"], args.runs or m["runs"],
                   args.budget_per_dim or m["budget_per_dim"], base_seed=args.seed, workers=args.workers,
                   shift=args.shift, resume=args.resume)
    if not args.no_analyze:
        from nia.analysis import analyze
        analyze(outdir, target=args.target)


def cmd_analyze(args):
    from nia.analysis import analyze
    analyze(args.resdir, target=args.target)


def cmd_demo(args):
    print("=" * 78)
    print(" LIVE DEMO - quick mode: D=10, budget 1000*D evaluations, 5 runs per problem")
    print(" Same code as the full experiment (30 runs, 10000*D) - only the size differs.")
    print("=" * 78)
    m = MODES["quick"]
    outdir = os.path.join(HERE, "results", "quick")
    run_experiment(outdir, args.algos, list(FUNCTIONS), m["dims"], m["runs"], m["budget_per_dim"],
                   base_seed=args.seed, workers=1)
    from nia.analysis import analyze
    analyze(outdir, target=args.target)


def cmd_single(args):
    """Re-run exactly one run of an experiment - for 'show me that result' questions."""
    m = MODES[args.mode]
    dim = args.dim
    budget = (args.budget_per_dim or m["budget_per_dim"]) * dim
    seed = seed_for(args.seed, args.func, dim, args.run)
    lab = ALGORITHMS[args.algo]["label"]
    print(f"{lab} on {args.func} D={dim}, run {args.run} (seed {seed}), budget {budget} evaluations")
    print(f"parameters: {ALGORITHMS[args.algo]['params']}\n")
    step = [0]

    def progress(evals, best):
        step[0] += 1
        if step[0] % 6 == 0 or evals == budget:
            print(f"  evals {evals:>8d}   best error {best:.6e}", flush=True)

    row, _ = run_one(args.algo, args.func, dim, seed, budget, callback=progress, shift=args.shift)
    print(f"\nFINAL error = {row['final_error']:.6e}   time = {row['time_s']:.2f} s")

    stored = os.path.join(HERE, "results", args.mode, "runs.csv")
    if os.path.exists(stored) and not args.shift:
        df = read_csv(stored)
        m = select(df, algo=args.algo, func=args.func, dim=dim, run=args.run)
        if m.any():
            s = df["final_error"][m][0]
            same = abs(s - row["final_error"]) <= 1e-12 * max(1.0, abs(s))
            print(f"stored result in {os.path.relpath(stored, HERE)}: {s:.6e}  ->  "
                  f"{'MATCH (fixed seed => identical result)' if same else 'DIFFERENT - check versions/seed'}")


def cmd_verify(args):
    """Re-run some of the stored runs and compare them with runs.csv (reproducibility check).

    Final errors must agree to 1e-9 (relative; the last digits can differ between machines
    and numpy builds) and the evaluation counts at which each target was reached must be
    identical. Exit code 1 if anything differs."""
    stored = read_csv(os.path.join(args.resdir, "runs.csv"))
    with open(os.path.join(args.resdir, "config.json")) as fh:
        cfg = json.load(fh)
    shift = bool(cfg.get("shifted", False))
    ev_cols = [c for c in stored if c.startswith("evals_to_")]
    dim = int(min(stored["dim"])) if args.dim is None else args.dim
    n_ok = n_exact = 0
    problems = []
    for algo in cfg["algos"]:
        for func in cfg["functions"]:
            for run in range(args.runs):
                m = select(stored, algo=algo, func=func, dim=dim, run=run)
                if not m.any():
                    continue
                i = int(np.flatnonzero(m)[0])
                row, _ = run_one(algo, func, dim, int(stored["seed"][i]), int(stored["budget"][i]),
                                 cfg["algos"][algo]["params"], shift=shift)
                a, b = row["final_error"], float(stored["final_error"][i])
                same_err = a == b or abs(a - b) <= 1e-9 * max(1.0, abs(b))
                same_hits = all((np.isnan(row[c]) and np.isnan(stored[c][i])) or row[c] == stored[c][i]
                                for c in ev_cols)
                n_exact += a == b
                if same_err and same_hits:
                    n_ok += 1
                else:
                    problems.append(f"{algo} {func} D={dim} run {run}: new {a:.6e} vs stored {b:.6e}")
                print(f"  {label_of(algo):<8} {func:<10} D={dim} run {run}: "
                      f"{'ok' if same_err and same_hits else 'DIFFERENT'}", flush=True)
    total = n_ok + len(problems)
    print(f"\n{n_ok} of {total} runs reproduced ({n_exact} bit-identical).")
    if cfg.get("code_sha256"):
        from nia.runner import code_sha256
        print(f"code hash stored with the results: {cfg['code_sha256']}, current code: {code_sha256()}")
    for p in problems:
        print("  " + p)
    return 1 if problems or total == 0 else 0


def label_of(algo):
    return ALGORITHMS[algo]["label"].split()[0]


def cmd_sensitivity(args):
    from nia.sensitivity import run_sensitivity
    outdir = args.out or os.path.join(HERE, "results", "sensitivity" + ("_quick" if args.quick else ""))
    runs = args.runs or (5 if args.quick else 15)
    bpd = args.budget_per_dim or (1000 if args.quick else 5000)
    run_sensitivity(outdir, args.algos, args.funcs, args.dim, runs, bpd, base_seed=args.seed)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    algo_choices = list(ALGORITHMS)
    func_choices = list(FUNCTIONS)

    def common(sp):
        sp.add_argument("--algos", nargs="+", default=DEFAULT_ALGOS, choices=algo_choices,
                        help="algorithms to compare (add 'ga' for the GA baseline)")
        sp.add_argument("--seed", type=int, default=2026, help="base random seed")
        sp.add_argument("--target", type=float, default=1e-2, help="target error for success rate / ERT")

    sp = sub.add_parser("run", help="run an experiment")
    common(sp)
    sp.add_argument("--mode", choices=list(MODES), default="quick")
    sp.add_argument("--funcs", nargs="+", default=func_choices, choices=func_choices)
    sp.add_argument("--dims", nargs="+", type=int)
    sp.add_argument("--runs", type=int)
    sp.add_argument("--budget-per-dim", type=int)
    sp.add_argument("--workers", type=int, default=1,
                    help="parallel processes (keep 1 if you want to compare runtimes exactly)")
    sp.add_argument("--out")
    sp.add_argument("--no-analyze", action="store_true")
    sp.add_argument("--shift", action="store_true",
                    help="move the optimum of every function to a fixed random point (CEC-style); "
                         "use a separate --out folder")
    sp.add_argument("--resume", action="store_true",
                    help="continue an interrupted run of the same experiment in --out")
    sp.set_defaults(handler=cmd_run)

    sp = sub.add_parser("analyze", help="statistics + charts for a results folder")
    sp.add_argument("resdir")
    sp.add_argument("--target", type=float, default=1e-2)
    sp.set_defaults(handler=cmd_analyze)

    sp = sub.add_parser("demo", help="quick run + analysis for the live demo")
    common(sp)
    sp.set_defaults(handler=cmd_demo)

    sp = sub.add_parser("verify", help="re-run a few stored runs and check that they reproduce")
    sp.add_argument("resdir")
    sp.add_argument("--runs", type=int, default=2, help="run indices 0..RUNS-1 of each algorithm and function")
    sp.add_argument("--dim", type=int, help="dimension to check (default: the smallest one)")
    sp.set_defaults(handler=cmd_verify)

    sp = sub.add_parser("single", help="re-run one specific run and compare with stored result")
    sp.add_argument("--algo", required=True, choices=algo_choices)
    sp.add_argument("--func", required=True, choices=func_choices)
    sp.add_argument("--dim", type=int, default=10)
    sp.add_argument("--run", type=int, default=0)
    sp.add_argument("--mode", choices=list(MODES), default="full")
    sp.add_argument("--budget-per-dim", type=int)
    sp.add_argument("--seed", type=int, default=2026)
    sp.add_argument("--shift", action="store_true", help="shifted-optimum version of the function")
    sp.set_defaults(handler=cmd_single)

    sp = sub.add_parser("sensitivity", help="parameter-sensitivity experiment")
    sp.add_argument("--algos", nargs="+", default=DEFAULT_ALGOS, choices=algo_choices)
    sp.add_argument("--funcs", nargs="+", default=["sphere", "rastrigin"], choices=func_choices)
    sp.add_argument("--dim", type=int, default=10)
    sp.add_argument("--runs", type=int)
    sp.add_argument("--budget-per-dim", type=int)
    sp.add_argument("--quick", action="store_true", help="5 runs, 1000*D budget")
    sp.add_argument("--seed", type=int, default=2026)
    sp.add_argument("--out")
    sp.set_defaults(handler=cmd_sensitivity)

    args = p.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
