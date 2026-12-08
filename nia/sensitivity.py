"""Parameter-sensitivity experiment: vary one key parameter per algorithm,
keep everything else fixed, and measure how much the final error changes."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .algorithms import ALGORITHMS, SENSITIVITY
from .analysis import ERROR_FLOOR, FUNC_COLORS, TEXT, _save, label
from .runner import run_one, seed_for
from .table import select, write_csv


def run_sensitivity(outdir, algos, funcs, dim, runs, budget_per_dim, base_seed=2026, verbose=True):
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for algo in algos:
        pname, values = SENSITIVITY[algo]
        for v in values:
            for func in funcs:
                for run in range(runs):
                    seed = seed_for(base_seed, func, dim, run)
                    row, _ = run_one(algo, func, dim, seed, budget_per_dim * dim, {pname: v})
                    row.update(param=pname, value=v, run=run)
                    rows.append(row)
                if verbose:
                    med = np.median([r["final_error"] for r in rows[-runs:]])
                    print(f"{label(algo):<14} {pname}={v:<8g} {func:<10} median error={med:.3e}", flush=True)
    for r in rows:
        r["err"] = max(r["final_error"], ERROR_FLOOR)
    cols = ["algo", "param", "value", "func", "dim", "run", "seed", "budget", "evals_used",
            "final_error", "err", "time_s"]
    write_csv(os.path.join(outdir, "sensitivity_runs.csv"), rows, cols)
    df = {c: np.array([r[c] for r in rows], dtype=object if c in ("algo", "param", "func") else float)
          for c in cols}

    # sensitivity index: how many orders of magnitude the median error spans across the tested values
    idx = []
    for algo in algos:
        pname, values = SENSITIVITY[algo]
        for func in funcs:
            meds = [np.median(df["err"][select(df, algo=algo, func=func, value=v)]) for v in values]
            idx.append(dict(algo=algo, param=pname, func=func,
                            orders_of_magnitude=float(np.log10(max(meds)) - np.log10(min(meds)))))
    write_csv(os.path.join(outdir, "sensitivity_index.csv"), idx)

    plot_sensitivity(df, algos, funcs, outdir)
    if verbose:
        print("\nSensitivity index (orders of magnitude spanned by the median error):")
        for r in idx:
            print(f"  {label(r['algo']):<14} {r['param']:<6} {r['func']:<10} {r['orders_of_magnitude']:.2f}")
        print(f"\nWritten to {outdir}")
    return df


def plot_sensitivity(df, algos, funcs, outdir):
    fig, axes = plt.subplots(1, len(algos), figsize=(3.3 * len(algos), 2.9), squeeze=False)
    for k, algo in enumerate(algos):
        ax = axes[0, k]
        pname, values = SENSITIVITY[algo]
        default = ALGORITHMS[algo]["params"][pname]
        for func in funcs:
            m = select(df, algo=algo, func=func)
            vals, errs = df["value"][m], df["err"][m]
            xs = np.unique(vals)
            qs = np.array([np.percentile(errs[vals == x], [25, 50, 75]) for x in xs])
            ax.fill_between(xs, qs[:, 0], qs[:, 2], color=FUNC_COLORS[func], alpha=0.15, linewidth=0)
            ax.plot(xs, qs[:, 1], color=FUNC_COLORS[func], lw=2, marker="o", markersize=5,
                    label=func.capitalize())
        ax.axvline(default, color=TEXT, lw=1, ls="--")
        if pname == "q":
            ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"{pname}   (dashed = default {default:g})")
        if k == 0:
            ax.set_ylabel("median final error (IQR band)")
        ax.set_title(label(algo), color=TEXT)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.32 / fig.get_figheight()))
    fig.legend(h, l, loc="upper center", ncol=len(funcs), bbox_to_anchor=(0.5, 1.0))
    _save(fig, outdir, "sensitivity")
