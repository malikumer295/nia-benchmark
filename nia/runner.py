"""Runs the experiments and writes raw results to CSV."""
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .algorithms import ALGORITHMS, Evaluator
from .functions import FUNCTIONS, shifted
from .table import write_csv

TARGETS = [1e2, 1e1, 1e0, 1e-1, 1e-2, 1e-4, 1e-6, 1e-8]

MODES = {
    # quick: for the live demo - finishes in well under a minute
    "quick": dict(dims=[10], budget_per_dim=1000, runs=5),
    # full: for poster/paper - CEC-style budget of 10 000 x D evaluations, 30 runs
    "full": dict(dims=[10, 30], budget_per_dim=10000, runs=30),
}


def run_one(algo, func, dim, seed, budget, params=None, callback=None, shift=False):
    """One independent run. Same (func, dim, run) -> same seed for every algorithm.
    With shift=True the optimum of the function is moved (see functions.shifted)."""
    a, fdef = ALGORITHMS[algo], FUNCTIONS[func]
    p = dict(a["params"])
    if params:
        p.update(params)
    rng = np.random.default_rng(seed)
    f = shifted(func, dim) if shift else fdef["f"]
    ev = Evaluator(f, budget, TARGETS, callback=callback)
    t0 = time.perf_counter()
    a["fn"](ev, dim, fdef["lb"], fdef["ub"], rng, **p)
    elapsed = time.perf_counter() - t0
    row = dict(algo=algo, func=func, dim=dim, seed=seed, budget=budget,
               evals_used=ev.n, final_error=ev.best, time_s=elapsed)
    for t, h in zip(ev.targets, ev.hit):
        row[f"evals_to_{t:g}"] = h
    return row, ev.curve


def _task(args):
    algo, func, dim, run, seed, budget, params, shift = args
    row, curve = run_one(algo, func, dim, seed, budget, params, shift=shift)
    row["run"] = run
    return row, curve


def code_sha256():
    """Short hash of the nia/*.py files as they are on disk, stored in config.json so a
    result can be tied to the exact code that produced it."""
    h = hashlib.sha256()
    pkg = os.path.dirname(os.path.abspath(__file__))
    for fn in sorted(os.listdir(pkg)):
        if fn.endswith(".py"):
            h.update(fn.encode())
            with open(os.path.join(pkg, fn), "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()[:16]


def seed_for(base_seed, func, dim, run):
    """Common random numbers: the seed depends on the problem and run index,
    not on the algorithm, so every algorithm faces the same seeds."""
    fidx = list(FUNCTIONS).index(func)
    return base_seed + 100000 * fidx + 1000 * dim + run


def environment_info():
    import scipy
    import matplotlib
    return dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                matplotlib=matplotlib.__version__,
                platform=platform.platform(), processor=platform.processor() or platform.machine(),
                cpu_count=os.cpu_count())


def _key(t):
    algo, func, dim, run = t[:4]
    return f"{algo}|{func}|{dim}|{run}"


def run_experiment(outdir, algos, funcs, dims, runs, budget_per_dim, base_seed=2026, workers=1,
                   params_by_algo=None, verbose=True, shift=False, resume=False):
    """Run every (function, dimension, run, algorithm) combination and write runs.csv,
    curves.csv and config.json to outdir.

    Every finished run is also appended to partial.jsonl. With resume=True a run that was
    interrupted (crash, closed laptop) continues from there: finished runs are not repeated.
    Note that runtimes from a resumed experiment come from different sessions, so repeat the
    experiment in one piece if the runtimes matter."""
    os.makedirs(outdir, exist_ok=True)
    params_by_algo = params_by_algo or {}
    tasks = []
    for func in funcs:
        for dim in dims:
            for run in range(runs):
                seed = seed_for(base_seed, func, dim, run)
                for algo in algos:
                    tasks.append((algo, func, dim, run, seed, budget_per_dim * dim,
                                  params_by_algo.get(algo), shift))

    # what a partial file must match to be continued
    signature = dict(algos=list(algos), funcs=list(funcs), dims=list(dims), runs=runs,
                     budget_per_dim=budget_per_dim, base_seed=base_seed, shift=shift,
                     params=params_by_algo, code=code_sha256())
    partial = os.path.join(outdir, "partial.jsonl")
    done = {}
    if resume and os.path.exists(partial):
        with open(partial) as fh:
            lines = fh.read().splitlines()
        try:
            same = bool(lines) and json.loads(lines[0]) == json.loads(json.dumps(signature))
        except ValueError:
            same = False
        if same:
            for line in lines[1:]:
                try:
                    rec = json.loads(line)
                except ValueError:       # last line was cut off when the run was interrupted
                    continue
                done[rec["key"]] = (rec["row"], [tuple(c) for c in rec["curve"]])
            if verbose:
                print(f"resuming: {len(done)} of {len(tasks)} runs already finished")
        elif verbose:
            print("partial.jsonl belongs to a different experiment or code version - starting from scratch")
    pf = open(partial, "a" if done else "w")
    if not done:
        pf.write(json.dumps(signature) + "\n")
        pf.flush()

    todo = [t for t in tasks if _key(t) not in done]
    finished = {}
    t0 = time.perf_counter()

    def record(i, t, row, curve):
        finished[_key(t)] = (row, curve)
        pf.write(json.dumps(dict(key=_key(t), row=row, curve=curve), default=float) + "\n")
        pf.flush()
        if verbose:
            _progress(len(done) + i, len(tasks), row)

    try:
        if workers > 1 and todo:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for i, (t, (row, curve)) in enumerate(zip(todo, ex.map(_task, todo, chunksize=1)), 1):
                    record(i, t, row, curve)
        else:
            for i, t in enumerate(todo, 1):
                row, curve = _task(t)
                record(i, t, row, curve)
    finally:
        pf.close()          # finished runs stay in partial.jsonl if the experiment is interrupted

    rows, curves = [], []
    for t in tasks:                      # always in task order, whatever ran when
        row, curve = done.get(_key(t)) or finished[_key(t)]
        rows.append(row)
        curves.append((row, curve))

    cols = ["algo", "func", "dim", "run", "seed", "budget", "evals_used", "final_error", "time_s"]
    cols += [c for c in rows[0] if c not in cols]
    write_csv(os.path.join(outdir, "runs.csv"), rows, cols)

    crows = [dict(algo=r["algo"], func=r["func"], dim=r["dim"], run=r["run"], evals=e, best_error=b)
             for r, c in curves for e, b in c]
    write_csv(os.path.join(outdir, "curves.csv"), crows,
              ["algo", "func", "dim", "run", "evals", "best_error"])

    config = dict(algos={a: dict(label=ALGORITHMS[a]["label"],
                                 params={**ALGORITHMS[a]["params"], **(params_by_algo.get(a) or {})})
                         for a in algos},
                  functions={f: dict(lb=FUNCTIONS[f]["lb"], ub=FUNCTIONS[f]["ub"], desc=FUNCTIONS[f]["desc"])
                             for f in funcs},
                  dims=dims, runs=runs, budget_per_dim=budget_per_dim, base_seed=base_seed,
                  targets=TARGETS, workers=workers, shifted=bool(shift),
                  resumed_runs=len(done), code_sha256=code_sha256(),
                  total_wallclock_s=round(time.perf_counter() - t0, 2),
                  environment=environment_info(),
                  date=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(outdir, "config.json"), "w") as fh:
        json.dump(config, fh, indent=2)
    os.remove(partial)
    if verbose:
        print(f"\nDone: {len(tasks)} runs ({len(done)} taken from an earlier session) in "
              f"{config['total_wallclock_s']} s -> {outdir}")
    return rows


def _progress(i, n, row):
    label = ALGORITHMS[row["algo"]]["label"]
    print(f"[{i:4d}/{n}] {label:<14} {row['func']:<10} D={row['dim']:<3} run {row['run']:>2}  "
          f"error={row['final_error']:.3e}  time={row['time_s']:.2f}s", flush=True)
