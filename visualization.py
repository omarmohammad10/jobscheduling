"""
Charts: Gantt chart, makespan / time / gap comparisons, and convergence.
Every function takes save_path (save as PNG) and show (open a window).
"""

import os

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ALGO_COLORS = {"Backtracking": "#4C72B0", "Genetic": "#DD8452", "Memetic": "#55A868"}
FALLBACK_COLORS = ["#8172B3", "#C44E52", "#937860", "#DA8BC3", "#8C8C8C"]


def _algo_color(name, i=0):
    return ALGO_COLORS.get(name, FALLBACK_COLORS[i % len(FALLBACK_COLORS)])


def _finish(fig, save_path, show):
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def _op_end(op):
    return op.end if hasattr(op, "end") else op.start + op.duration


def plot_gantt(schedule, title=None, save_path=None, show=False):
    problem = schedule.problem
    n_jobs, n_machines = problem.num_jobs, problem.num_machines
    cmap = plt.get_cmap("tab20" if n_jobs > 10 else "tab10")

    fig, ax = plt.subplots(figsize=(max(10, schedule.makespan / 8 if schedule.makespan < 200 else 14),
                                    1 + 0.6 * n_machines))
    for op in schedule.operations:
        end = _op_end(op)
        ax.barh(op.machine, end - op.start, left=op.start, height=0.6,
                color=cmap(op.job % cmap.N), edgecolor="black", linewidth=0.6)
        # Label only bars wide enough to fit text
        if end - op.start >= schedule.makespan * 0.03:
            ax.text(op.start + (end - op.start) / 2, op.machine, f"J{op.job}.{op.index}",
                    ha="center", va="center", fontsize=8)

    ax.axvline(schedule.makespan, color="red", linestyle="--", linewidth=1.2)
    ax.text(schedule.makespan, -0.45, f" Makespan = {schedule.makespan}",
            color="red", va="bottom", fontsize=9)

    ax.set_yticks(range(n_machines))
    ax.set_yticklabels([f"Machine {m}" for m in range(n_machines)])
    ax.invert_yaxis()
    ax.set_xlabel("Time")
    ax.set_xlim(0, schedule.makespan * 1.08)
    ax.set_title(title or f"Gantt Chart - {problem.name}")
    ax.grid(axis="x", alpha=0.3)

    legend = [Patch(facecolor=cmap(j % cmap.N), edgecolor="black", label=f"Job {j}")
              for j in range(n_jobs)]
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    _finish(fig, save_path, show)


def _grid(summary):
    instances = list(dict.fromkeys(r["instance"] for r in summary))
    algorithms = list(dict.fromkeys(r["algorithm"] for r in summary))
    lookup = {(r["instance"], r["algorithm"]): r for r in summary}
    return instances, algorithms, lookup


def _grouped_bars(ax, summary, key, label_fmt="{:g}"):
    instances, algorithms, lookup = _grid(summary)
    width = 0.8 / max(1, len(algorithms))
    for i, algo in enumerate(algorithms):
        xs, ys = [], []
        for k, inst in enumerate(instances):
            row = lookup.get((inst, algo))
            if row and row[key] is not None:
                xs.append(k + (i - (len(algorithms) - 1) / 2) * width)
                ys.append(row[key])
        bars = ax.bar(xs, ys, width, label=algo, color=_algo_color(algo, i), edgecolor="black")
        for b, y in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), label_fmt.format(y),
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(instances)))
    ax.set_xticklabels(instances)
    ax.set_xlabel("Instance")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return instances, lookup


def plot_makespan_comparison(summary, save_path=None, show=False, use="best"):
    """use = 'best' or 'avg'. Dashed line = best known makespan."""
    fig, ax = plt.subplots(figsize=(10, 5))
    instances, lookup = _grouped_bars(ax, summary, use)
    for k, inst in enumerate(instances):
        known = next((r["best_known"] for (i, _), r in lookup.items() if i == inst), None)
        if known:
            ax.hlines(known, k - 0.45, k + 0.45, colors="black", linestyles="--", linewidth=1.5,
                      label="Best known" if k == 0 else None)
    ax.legend()
    ax.set_ylabel(f"Makespan ({use})  - lower is better")
    ax.set_title(f"Makespan Comparison ({use})")
    _finish(fig, save_path, show)


def plot_time_comparison(summary, save_path=None, show=False):
    fig, ax = plt.subplots(figsize=(10, 5))
    _grouped_bars(ax, summary, "avg_time_sec", label_fmt="{:.3g}s")
    # Log scale because times can differ by orders of magnitude
    ax.set_yscale("log")
    ax.set_ylabel("Average time (seconds, log scale)")
    ax.set_title("Execution Time Comparison")
    _finish(fig, save_path, show)


def plot_gap(summary, save_path=None, show=False):
    rows = [r for r in summary if r["gap_percent"] is not None]
    if not rows:
        print("No gap data (no known optimum) - skipping gap chart")
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    _grouped_bars(ax, rows, "gap_percent", label_fmt="{:.1f}%")
    ax.set_ylabel("Gap from best known (%) - lower is better")
    ax.set_title("Solution Quality (Gap %)")
    _finish(fig, save_path, show)


def plot_convergence(results, instance, save_path=None, show=False):
    """Best makespan per generation, using the best run of each algorithm."""
    by_algo = {}
    for r in results:
        if r.instance == instance and r.history and r.valid:
            if r.algorithm not in by_algo or r.makespan < by_algo[r.algorithm].makespan:
                by_algo[r.algorithm] = r
    if not by_algo:
        print(f"No convergence history for {instance} - skipping")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (algo, r) in enumerate(by_algo.items()):
        ax.plot(range(1, len(r.history) + 1), r.history, label=algo,
                color=_algo_color(algo, i), linewidth=2)
    known = next(iter(by_algo.values())).best_known
    if known:
        ax.axhline(known, color="black", linestyle="--", linewidth=1, label=f"Best known ({known})")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best makespan so far")
    ax.set_title(f"Convergence - {instance}")
    ax.legend()
    ax.grid(alpha=0.3)
    _finish(fig, save_path, show)


def save_all_charts(results, summary, folder="results/charts"):
    os.makedirs(folder, exist_ok=True)
    plot_makespan_comparison(summary, os.path.join(folder, "makespan_best.png"), use="best")
    plot_makespan_comparison(summary, os.path.join(folder, "makespan_avg.png"), use="avg")
    plot_time_comparison(summary, os.path.join(folder, "time.png"))
    plot_gap(summary, os.path.join(folder, "gap.png"))

    instances = list(dict.fromkeys(r.instance for r in results))
    algorithms = list(dict.fromkeys(r.algorithm for r in results))
    for inst in instances:
        if any(r.history for r in results if r.instance == inst):
            plot_convergence(results, inst, os.path.join(folder, f"convergence_{inst}.png"))
        for algo in algorithms:
            runs = [r for r in results if r.instance == inst and r.algorithm == algo
                    and r.valid and r.schedule is not None]
            if runs:
                best = min(runs, key=lambda r: r.makespan)
                plot_gantt(best.schedule, title=f"{algo} on {inst} (makespan {best.makespan})",
                           save_path=os.path.join(folder, f"gantt_{inst}_{algo}.png"))
