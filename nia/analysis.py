"""Statistics, tables and charts from runs.csv / curves.csv."""
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from .algorithms import ALGORITHMS
from .functions import FUNCTIONS
from .table import read_csv, select, write_csv

ERROR_FLOOR = 1e-8   # CEC convention: errors below 1e-8 count as 0 (solved)

# categorical colour per algorithm (fixed, follows the entity in every chart)
COLORS = {"pso": "#257de0", "bat": "#f47230", "acor": "#00b894", "ga": "#f2a600"}
FUNC_COLORS = {"sphere": "#6a4ce2", "rosenbrock": "#ee7fac", "ackley": "#ec4647", "rastrigin": "#008a17"}
MARKERS = {"pso": "o", "bat": "s", "acor": "^", "ga": "D"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def label(a):
    return ALGORITHMS[a]["label"]


def _save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, name + ".png"))
    fig.savefig(os.path.join(outdir, name + ".pdf"))
    plt.close(fig)


def load(resdir):
    runs = read_csv(os.path.join(resdir, "runs.csv"))
    curves_path = os.path.join(resdir, "curves.csv")
    curves = read_csv(curves_path) if os.path.exists(curves_path) else None   # only needed for the convergence plot
    with open(os.path.join(resdir, "config.json")) as fh:
        cfg = json.load(fh)
    runs["err"] = np.maximum(runs["final_error"], ERROR_FLOOR)
    if curves is not None:
        curves["err"] = np.maximum(curves["best_error"], ERROR_FLOOR)
    return runs, curves, cfg


def ert(hit, budget):
    """Expected running time (Hansen et al., COCO): evaluations spent over all runs
    until the target is reached (full budget for failed runs) / number of successes."""
    ok = ~np.isnan(hit)
    ns = ok.sum()
    if ns == 0:
        return np.inf
    return float(np.where(ok, hit, budget).sum() / ns)


def q(x, p):
    return float(np.percentile(x, p))


def a12(x, y):
    """Vargha-Delaney A12 = P(X < Y) + 0.5 P(X = Y). For errors, A12 > 0.5 means X is better."""
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] < y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return (gt + 0.5 * eq) / (len(x) * len(y))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, min(1.0, (len(p) - i) * p[idx]))
        adj[idx] = running
    return adj


def problems(runs, funcs, dims):
    """(func, dim) pairs present in the results, in a fixed order."""
    return [(f, d) for f in funcs for d in dims if select(runs, func=f, dim=d).any()]


def summary_table(runs, target, algos, funcs, dims):
    rows = []
    for func, dim in problems(runs, funcs, dims):
        for algo in algos:
            m = select(runs, func=func, dim=dim, algo=algo)
            if not m.any():
                continue
            e, t = runs["err"][m], runs["time_s"][m]
            hit, budget = runs[f"evals_to_{target:g}"][m], runs["budget"][m]
            rows.append(dict(
                func=func, dim=int(dim), algo=algo, runs=int(m.sum()),
                median=float(np.median(e)), mean=float(e.mean()), std=float(e.std(ddof=1)),
                best=float(e.min()), worst=float(e.max()), iqr=q(e, 75) - q(e, 25),
                success_rate=float((~np.isnan(hit)).mean()), ert=ert(hit, budget),
                time_mean_s=float(t.mean()), time_std_s=float(t.std(ddof=1)),
                time_per_1k_evals_ms=float(1e6 * t.mean() / budget[0]),
            ))
    return rows


def pick(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def pairwise_tests(runs, algos, funcs, dims):
    """Per problem: Kruskal-Wallis omnibus + pairwise two-sided Mann-Whitney U
    (= Wilcoxon rank-sum; runs are independent samples) with Holm correction and A12."""
    rows, omni = [], []
    for func, dim in problems(runs, funcs, dims):
        dim = int(dim)
        samples = {a: runs["err"][select(runs, func=func, dim=dim, algo=a)] for a in algos}
        try:
            h, p = stats.kruskal(*samples.values())
        except ValueError:   # all values identical
            h, p = 0.0, 1.0
        omni.append(dict(func=func, dim=dim, kruskal_H=float(h), p_value=float(p)))
        pr = []
        for a, b in itertools.combinations(algos, 2):
            x, y = samples[a], samples[b]
            if np.all(x == x[0]) and np.all(y == y[0]) and x[0] == y[0]:
                u, p = np.nan, 1.0
            else:
                u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
            pr.append(dict(func=func, dim=dim, a=a, b=b, U=float(u), p_raw=float(p), A12=float(a12(x, y)),
                           median_a=float(np.median(x)), median_b=float(np.median(y))))
        adj = holm([r["p_raw"] for r in pr])
        for r, pa in zip(pr, adj):
            r["p_holm"] = float(pa)
            r["significant_0.05"] = bool(pa < 0.05)
            r["better"] = (r["a"] if r["A12"] > 0.5 else r["b"]) if pa < 0.05 else "no sig. difference"
        rows += pr
    return omni, rows


def friedman(summary, algos):
    """Across problems (function x dimension = blocks): Friedman test on median errors,
    average ranks (Demsar 2006). Rank 1 = best."""
    blocks = []
    for r in summary:
        if (r["func"], r["dim"]) not in blocks:
            blocks.append((r["func"], r["dim"]))
    M = np.array([[pick(summary, func=f, dim=d, algo=a)[0]["median"] for a in algos] for f, d in blocks])
    R = np.vstack([stats.rankdata(row, method="average") for row in M])
    mean_r = R.mean(axis=0)
    avg = {algos[i]: float(mean_r[i]) for i in np.argsort(mean_r, kind="stable")}
    if len(blocks) >= 2 and len(algos) >= 3:
        chi2, p = stats.friedmanchisquare(*[M[:, i] for i in range(len(algos))])
        chi2, p = float(chi2), float(p)
    else:
        chi2, p = float("nan"), float("nan")
    ranks = [dict(func=f, dim=d, **{a: float(R[k, i]) for i, a in enumerate(algos)})
             for k, (f, d) in enumerate(blocks)]
    return avg, chi2, p, ranks


def nemenyi_cd(k, n_blocks, alpha=0.05):
    """Nemenyi critical difference for the average ranks of k algorithms over n_blocks
    problems (Demsar 2006): CD = q_alpha * sqrt(k (k + 1) / (6 N)), where q_alpha is the
    upper alpha point of the studentized range (k groups, infinite degrees of freedom)
    divided by sqrt(2). Two algorithms differ significantly if their average ranks differ
    by more than CD."""
    q_alpha = stats.studentized_range.ppf(1.0 - alpha, k, np.inf) / np.sqrt(2.0)
    return float(q_alpha * np.sqrt(k * (k + 1) / (6.0 * n_blocks)))


def nemenyi_pairs(avg, cd):
    return [dict(a=a, b=b, rank_diff=abs(avg[a] - avg[b]), significant=bool(abs(avg[a] - avg[b]) > cd))
            for a, b in itertools.combinations(avg, 2)]


# ----------------------------------------------------------------- charts
def plot_convergence(curves, algos, funcs, dims, outdir):
    fig, axes = plt.subplots(len(dims), len(funcs), figsize=(3.2 * len(funcs), 2.7 * len(dims)),
                             squeeze=False)
    for i, dim in enumerate(dims):
        for j, func in enumerate(funcs):
            ax = axes[i, j]
            for a in algos:
                m = select(curves, algo=a, func=func, dim=dim)
                if not m.any():
                    continue
                ev, er = curves["evals"][m], curves["err"][m]
                xs = np.unique(ev)
                qs = np.array([np.percentile(er[ev == x], [25, 50, 75]) for x in xs])
                ax.fill_between(xs, qs[:, 0], qs[:, 2], color=COLORS[a], alpha=0.15, linewidth=0)
                ax.plot(xs, qs[:, 1], color=COLORS[a], lw=2, label=label(a))
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{func.capitalize()}  (D={dim})", color=TEXT)
            if i == len(dims) - 1:
                ax.set_xlabel("function evaluations")
            if j == 0:
                ax.set_ylabel("best error (median, IQR band)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.32 / fig.get_figheight()))
    fig.legend(h, l, loc="upper center", ncol=len(algos), bbox_to_anchor=(0.5, 1.0))
    _save(fig, outdir, "convergence")


def plot_boxplots(runs, algos, funcs, dims, outdir):
    fig, axes = plt.subplots(len(dims), len(funcs), figsize=(3.2 * len(funcs), 2.7 * len(dims)),
                             squeeze=False)
    for i, dim in enumerate(dims):
        for j, func in enumerate(funcs):
            ax = axes[i, j]
            data = [runs["err"][select(runs, algo=a, func=func, dim=dim)] for a in algos]
            bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops=dict(color=TEXT, lw=1.5),
                            whiskerprops=dict(color=TEXT2), capprops=dict(color=TEXT2),
                            flierprops=dict(marker="o", markersize=3, markerfacecolor=TEXT2,
                                            markeredgecolor="none", alpha=0.6))
            for patch, a in zip(bp["boxes"], algos):
                patch.set_facecolor(COLORS[a])
                patch.set_alpha(0.55)
                patch.set_edgecolor(COLORS[a])
            ax.set_xticks(range(1, len(algos) + 1), [label(a).replace(" (baseline)", "") for a in algos])
            ax.set_yscale("log")
            ax.set_title(f"{func.capitalize()}  (D={dim})", color=TEXT)
            if j == 0:
                ax.set_ylabel("final error (log)")
    fig.tight_layout()
    _save(fig, outdir, "final_error_boxplots")


def plot_runtime(summary, algos, funcs, dims, outdir):
    fig, axes = plt.subplots(1, len(dims), figsize=(4.8 * len(dims), 3.0), squeeze=False)
    width = 0.8 / len(algos)
    for k, dim in enumerate(dims):
        ax = axes[0, k]
        x = np.arange(len(funcs))
        for i, a in enumerate(algos):
            v = [pick(summary, func=f, dim=dim, algo=a)[0]["time_mean_s"] for f in funcs]
            e = [pick(summary, func=f, dim=dim, algo=a)[0]["time_std_s"] for f in funcs]
            ax.bar(x + (i - (len(algos) - 1) / 2) * width, v, width * 0.9, yerr=e, color=COLORS[a],
                   label=label(a), error_kw=dict(ecolor=TEXT2, lw=1, capsize=2))
        ax.set_xticks(x, [f.capitalize() for f in funcs])
        ax.set_ylabel("wall-clock time per run [s]")
        ax.set_title(f"Runtime per run (D={dim}, mean ± sd)", color=TEXT)
        ax.grid(axis="x", visible=False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.32 / fig.get_figheight()))
    fig.legend(h, l, loc="upper center", ncol=len(algos), bbox_to_anchor=(0.5, 1.0))
    _save(fig, outdir, "runtime")


def plot_ecdf(runs, algos, dims, targets, outdir):
    """COCO-style runtime ECDF: fraction of (function, target, run) triples solved
    after a given number of evaluations / D."""
    fig, axes = plt.subplots(1, len(dims), figsize=(4.8 * len(dims), 3.0), squeeze=False)
    for k, dim in enumerate(dims):
        ax = axes[0, k]
        md = select(runs, dim=dim)
        budget = runs["budget"][md].max()
        grid = np.logspace(0, np.log10(budget), 200)
        ends = []
        for a in algos:
            ma = md & (runs["algo"] == a)
            hits = np.concatenate([runs[f"evals_to_{t:g}"][ma] for t in targets])
            total = len(hits)
            hits = np.sort(hits[~np.isnan(hits)])
            frac = np.searchsorted(hits, grid, side="right") / total
            ax.step(grid / dim, frac, where="post", color=COLORS[a], lw=2, label=label(a))
            ends.append([frac[-1], label(a).replace(" (baseline)", "")])
        # direct labels at the line ends, pushed apart so they never overlap
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.07)
        for y, txt in ends:
            ax.annotate(txt, (grid[-1] / dim, y), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_xlabel("function evaluations / D")
        ax.set_ylabel("fraction of (f, target, run) triples")
        ax.set_title(f"Runtime ECDF over {len(targets)} targets (D={dim})", color=TEXT)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.32 / fig.get_figheight()))
    fig.legend(h, l, loc="upper center", ncol=len(algos), bbox_to_anchor=(0.5, 1.0))
    _save(fig, outdir, "ecdf")


def plot_ranks(avg, chi2, p, outdir):
    fig, ax = plt.subplots(figsize=(4.8, 0.55 * len(avg) + 0.9))
    names = list(avg)[::-1]
    vals = [avg[a] for a in names]
    ax.barh([label(a) for a in names], vals, color=[COLORS[a] for a in names], height=0.6)
    for y, v in enumerate(vals):
        ax.text(v + 0.03, y, f"{v:.2f}", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, len(avg) + 0.4)
    ax.set_xlabel("average Friedman rank (1 = best)")
    ttl = "Overall ranking across all problems"
    if not np.isnan(p):
        ttl += f"\nFriedman χ² = {chi2:.2f}, p = {p:.3g}"
    ax.set_title(ttl, color=TEXT, fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, outdir, "friedman_ranks")


# ----------------------------------------------------------------- tables
def fmt(x):
    if x == np.inf:
        return "inf"
    if isinstance(x, float) and (abs(x) >= 1e4 or (0 < abs(x) < 1e-2)):
        return f"{x:.2e}"
    return f"{x:.3g}" if isinstance(x, float) else str(x)


def write_latex(summary, algos, outdir, target):
    lines = [r"\begin{table}", r"\centering",
             rf"\caption{{Final error (median / IQR), success rate and ERT to target $10^{{{int(np.log10(target))}}}$, mean runtime. Errors below $10^{{-8}}$ reported as $10^{{-8}}$.}}",
             r"\label{tab:results}", r"\scriptsize",
             r"\begin{tabular}{llrrrrr}", r"\hline",
             r"Problem & Alg. & Median & IQR & Succ. & ERT & Time [s] \\", r"\hline"]
    blocks = []
    for r in summary:
        if (r["func"], r["dim"]) not in blocks:
            blocks.append((r["func"], r["dim"]))
    for func, dim in blocks:
        g = [pick(summary, func=func, dim=dim, algo=a)[0] for a in algos]
        best_med = min(r["median"] for r in g)
        for k, r in enumerate(g):
            med = fmt(r["median"])
            if r["median"] == best_med:
                med = "\\underline{" + med + "}"
            prob = f"{func.capitalize()} D={dim}" if k == 0 else ""
            name = label(r["algo"]).replace("_", "\\_")
            succ = f"{r['success_rate']:.0%}".replace("%", "\\%")
            lines.append(f"{prob} & {name} & {med} & {fmt(r['iqr'])} & {succ} & "
                         f"{fmt(r['ert'])} & {r['time_mean_s']:.2f} " + "\\\\")
        lines.append(r"\hline")
    lines += [r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(outdir, "results_table.tex"), "w") as fh:
        fh.write("\n".join(lines))


def analyze(resdir, target=1e-2, verbose=True):
    runs, curves, cfg = load(resdir)
    algos = list(cfg["algos"])
    funcs = list(cfg["functions"])
    dims = cfg["dims"]
    outdir = os.path.join(resdir, "analysis")
    os.makedirs(outdir, exist_ok=True)

    summary = summary_table(runs, target, algos, funcs, dims)
    write_csv(os.path.join(outdir, "summary.csv"), summary)
    omni, pairs = pairwise_tests(runs, algos, funcs, dims)
    write_csv(os.path.join(outdir, "stats_kruskal.csv"), omni)
    write_csv(os.path.join(outdir, "stats_pairwise.csv"), pairs)
    avg, chi2, p, ranks = friedman(summary, algos)
    write_csv(os.path.join(outdir, "friedman_ranks_per_problem.csv"), ranks)
    cd, npairs = None, []
    if len(algos) >= 2 and len(ranks) >= 2:
        cd = nemenyi_cd(len(algos), len(ranks))
        npairs = nemenyi_pairs(avg, cd)
    with open(os.path.join(outdir, "friedman.json"), "w") as fh:
        json.dump(dict(average_ranks=avg, chi2=chi2, p_value=p,
                       blocks=len(ranks), note="blocks = function x dimension, values = median final error",
                       nemenyi_alpha=0.05, nemenyi_cd=cd, nemenyi_pairs=npairs),
                  fh, indent=2)
    write_latex(summary, algos, outdir, target)

    if curves is not None:
        plot_convergence(curves, algos, funcs, dims, outdir)
    elif verbose:
        print("note: curves.csv not found - skipping the convergence plot")
    plot_boxplots(runs, algos, funcs, dims, outdir)
    plot_runtime(summary, algos, funcs, dims, outdir)
    plot_ecdf(runs, algos, dims, cfg["targets"], outdir)
    plot_ranks(avg, chi2, p, outdir)

    if verbose:
        print_summary(summary, pairs, avg, chi2, p, algos, target, cd, npairs)
        print(f"\nTables and charts written to {outdir}")
    return summary, pairs, avg


def print_summary(summary, pairs, avg, chi2, p, algos, target, cd=None, npairs=()):
    print("\n=== Summary (final error after full budget) ===")
    head = f"{'func':>10} {'dim':>4}  {'algo':<14} {'median':>9} {'iqr':>9} {'succ@' + format(target, 'g'):>10} " \
           f"{'ERT@' + format(target, 'g'):>10} {'time[s]':>8}"
    print(head)
    for r in summary:
        print(f"{r['func']:>10} {r['dim']:>4}  {label(r['algo']):<14} {fmt(r['median']):>9} {fmt(r['iqr']):>9} "
              f"{r['success_rate']:>10.0%} {fmt(r['ert']):>10} {r['time_mean_s']:>8.2f}")
    print("\n=== Pairwise Mann-Whitney U, Holm-corrected (alpha = 0.05) ===")
    for r in pairs:
        verdict = f"{label(r['better'])} better" if r["significant_0.05"] else "no significant difference"
        print(f"{r['func']:<10} D={r['dim']:<3} {label(r['a']):<14} vs {label(r['b']):<14} "
              f"p_holm={r['p_holm']:.3g}  A12={r['A12']:.2f}  -> {verdict}")
    print("\n=== Friedman across problems (rank 1 = best) ===")
    for a, v in avg.items():
        print(f"  {label(a):<14} {v:.2f}")
    if not np.isnan(p):
        print(f"  chi2 = {chi2:.3f}, p = {p:.3g}")
    if cd is not None:
        print(f"\n=== Nemenyi post-hoc test (alpha = 0.05, critical difference CD = {cd:.3f}) ===")
        for r in npairs:
            verdict = "significant" if r["significant"] else "not significant"
            print(f"  {label(r['a']):<14} vs {label(r['b']):<14} rank difference {r['rank_diff']:.3f}  -> {verdict}")
