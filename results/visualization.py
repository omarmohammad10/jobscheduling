from pathlib import Path
from typing import Any, Dict, List, Optional

from matplotlib.figure import Figure
import matplotlib.patches as mpatches
from matplotlib import colormaps
from matplotlib.colors import to_rgba


_BASE_JOB_PALETTE = [
    "#2b7bba", "#e67e22", "#27ae60", "#c0392b", "#8e44ad",
    "#16a085", "#d35400", "#2c3e50", "#f39c12", "#7f8c8d",
]


def _job_colors(num_jobs: int) -> Dict[int, Any]:
    """One distinct color per job: the fixed palette up to 10 jobs, a colormap beyond that."""
    if num_jobs <= len(_BASE_JOB_PALETTE):
        return {j: _BASE_JOB_PALETTE[j] for j in range(num_jobs)}
    if num_jobs <= 20:
        cmap = colormaps["tab20"]
        return {j: cmap(j) for j in range(num_jobs)}
    cmap = colormaps["turbo"]
    return {j: cmap(0.05 + 0.9 * j / (num_jobs - 1)) for j in range(num_jobs)}


def _text_color_for(color: Any) -> str:
    """Black text on light bars, white text on dark bars."""
    r, g, b, _ = to_rgba(color)
    return "black" if (0.299 * r + 0.587 * g + 0.114 * b) > 0.6 else "white"


def create_gantt_figure(
    result: Dict[str, Any],
    num_machines: int,
    num_jobs: int,
    optimal_makespan: Optional[int] = None,
    save_path: Optional[Path] = None,
    optimal_label: str = "Benchmark Optimal",
) -> Figure:
    """Create a Matplotlib Gantt chart showing operations distributed across machines."""
    fig = Figure(figsize=(9.5, 4.8), dpi=100)
    ax = fig.add_subplot(111)

    schedule = result.get("schedule") or []
    makespan = result.get("makespan")
    alg_name = result.get("algorithm", "Algorithm")
    inst_name = result.get("instance_name", "")

    if not schedule:
        ax.text(
            0.5,
            0.5,
            f"No valid schedule to display ({result.get('status', 'No Solution')})",
            ha="center",
            va="center",
            fontsize=11,
            transform=ax.transAxes,
        )
        ax.set_title(f"Gantt Chart - {alg_name} ({inst_name})")
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=120)
        return fig

    job_colors = _job_colors(num_jobs)

    for op in schedule:
        j = op["job"]
        k = op["operation"]
        m = op["machine"]
        start = op["start"]
        duration = op["end"] - op["start"]
        color = job_colors.get(j, "#2b7bba")

        ax.barh(
            y=m,
            width=duration,
            left=start,
            height=0.62,
            color=color,
            edgecolor="black",
            linewidth=0.7,
            alpha=0.9,
        )
        if duration > 0:
            ax.text(
                start + duration / 2.0,
                m,
                f"J{j}-O{k}",
                ha="center",
                va="center",
                color=_text_color_for(color),
                fontsize=7.5,
                fontweight="bold",
            )

    if makespan is not None:
        ax.axvline(
            makespan,
            color="#c0392b",
            linestyle="--",
            linewidth=1.4,
            label=f"Makespan = {makespan}",
        )
    if optimal_makespan is not None:
        ax.axvline(
            optimal_makespan,
            color="#27ae60",
            linestyle=":",
            linewidth=1.4,
            label=f"{optimal_label} = {optimal_makespan}",
        )

    ax.set_yticks(range(num_machines))
    ax.set_yticklabels([f"Machine {m}" for m in range(num_machines)])
    ax.invert_yaxis()
    ax.set_xlabel("Time")
    ax.set_ylabel("Machines")
    ax.set_title(
        f"Gantt Chart - {alg_name} | {inst_name} | Makespan: {makespan} | "
        f"Avg Util: {result.get('average_utilization', 0.0):.2f}%"
    )
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    legend_handles = [
        mpatches.Patch(color=job_colors[j], label=f"Job {j}")
        for j in range(num_jobs)
    ]
    extra_handles, _ = ax.get_legend_handles_labels()
    ax.legend(
        handles=legend_handles + extra_handles,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=7.5 if num_jobs <= 16 else 6.5,
        ncol=1 + (num_jobs - 1) // 16,
        borderaxespad=0.0,
    )

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig


def _result_display_label(res: Dict[str, Any]) -> str:
    details = res.get("details") or {}
    h = details.get("heuristic")
    sel = details.get("selection_method")
    if h and sel:
        short_alg = "GA" if "Genetic" in res["algorithm"] else "MA"
        return f"{short_alg} [{h}, {sel}]"
    return res.get("algorithm", "Algorithm")


def create_evolution_figure(
    results: List[Dict[str, Any]],
    title: Optional[str] = None,
    save_path: Optional[Path] = None,
) -> Figure:
    """
    Create an evolution plot showing both population average makespan and best makespan
    across generations for Genetic and/or Memetic algorithms.
    """
    fig = Figure(figsize=(8.8, 4.6), dpi=100)
    ax = fig.add_subplot(111)

    plotted = False
    palette = ["#2b7bba", "#e67e22", "#27ae60", "#8e44ad", "#c0392b", "#16a085"]

    for idx, res in enumerate(results):
        history = res.get("evolution_history")
        if not history:
            continue
        gens = [point["generation"] for point in history]
        best_ms = [point["best_makespan"] for point in history]
        label = _result_display_label(res)
        color = palette[idx % len(palette)]

        if all("avg_makespan" in point for point in history):
            avg_ms = [point["avg_makespan"] for point in history]
            ax.plot(
                gens,
                avg_ms,
                color=color,
                linewidth=1.2,
                linestyle="--",
                alpha=0.7,
                label=f"{label} (Pop Avg)",
            )
        ax.plot(
            gens,
            best_ms,
            label=f"{label} (Best: {best_ms[-1]})",
            color=color,
            linewidth=2.0,
        )
        plotted = True

    if not plotted:
        ax.text(
            0.5,
            0.5,
            "Evolution plot is only available for Genetic and Memetic algorithms.",
            ha="center",
            va="center",
            fontsize=11,
            transform=ax.transAxes,
        )
    else:
        ax.set_xlabel("Generation")
        ax.set_ylabel("Makespan (Lower is Better)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8)

    inst_name = results[0].get("instance_name", "") if results else ""
    ax.set_title(title or f"Evolution Plot ({inst_name})")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig


def _draw_metric_bars(
    ax: Any,
    labels: List[str],
    values: List[float],
    value_texts: List[str],
    colors: List[str],
    title: str,
    ylabel: str,
    ylim: Optional[tuple] = None,
    ref_line: Optional[tuple] = None,
) -> None:
    """Render a labeled bar chart on a Matplotlib axis."""
    bar_colors = [colors[i % len(colors)] for i in range(len(labels))]
    bars = ax.bar(labels, values, color=bar_colors, width=0.55)
    for bar, txt in zip(bars, value_texts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            txt,
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    if ref_line is not None:
        ref_val, ref_label = ref_line
        ax.axhline(
            ref_val,
            color="#c0392b",
            linestyle="--",
            linewidth=1.2,
            label=ref_label,
        )
        ax.legend(fontsize=8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if len(labels) > 3:
        ax.tick_params(axis="x", labelsize=7.5, rotation=15)
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        max_val = max(values) if values else 0
        if ref_line is not None:
            max_val = max(max_val, ref_line[0])
        if max_val > 0:
            ax.set_ylim(0, max_val * 1.16)
    ax.grid(axis="y", linestyle="--", alpha=0.4)


def _short_alg_labels(results: List[Dict[str, Any]]) -> List[str]:
    has_dup = len(results) > 3 or len({r["algorithm"] for r in results}) < len(results)
    labels = []
    for r in results:
        name = r["algorithm"]
        short = "BT" if "Backtracking" in name else ("GA" if "Genetic" in name else "MA")
        if has_dup:
            h = (r.get("details") or {}).get("heuristic", "")
            short = f"{short}\n({h})" if h else short
        elif short == "BT":
            short = "Backtracking"
        labels.append(short)
    return labels


def create_makespan_comparison_figure(
    evaluation: Dict[str, Any],
    save_path: Optional[Path] = None,
) -> Figure:
    """Create a standalone bar chart comparing Makespan across runs."""
    results = evaluation["results"]
    summary = evaluation["summary"]
    optimal_makespan = summary.get("documented_optimal")

    fig = Figure(figsize=(6.4, 4.2), dpi=100)
    ax = fig.add_subplot(111)
    labels = _short_alg_labels(results)
    colors = ["#2b7bba", "#27ae60", "#e67e22", "#8e44ad"]
    values = [
        r["makespan"] if (r["valid_schedule"] and r["makespan"] is not None) else 0
        for r in results
    ]
    texts = [
        str(r["makespan"]) if (r["valid_schedule"] and r["makespan"] is not None) else "N/A"
        for r in results
    ]
    ref = (
        (optimal_makespan, f"Optimal ({optimal_makespan})")
        if optimal_makespan is not None
        else None
    )
    _draw_metric_bars(
        ax,
        labels,
        values,
        texts,
        colors,
        f"Makespan Comparison - {summary['instance_name']}",
        "Makespan (Lower is Better)",
        ref_line=ref,
    )
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig


def create_execution_time_comparison_figure(
    evaluation: Dict[str, Any],
    save_path: Optional[Path] = None,
) -> Figure:
    """Create a standalone bar chart comparing Execution Time across runs."""
    results = evaluation["results"]
    summary = evaluation["summary"]

    fig = Figure(figsize=(6.4, 4.2), dpi=100)
    ax = fig.add_subplot(111)
    labels = _short_alg_labels(results)
    colors = ["#2b7bba", "#27ae60", "#e67e22", "#8e44ad"]
    values = [r["execution_time"] for r in results]
    texts = [f"{t:.3f}s" for t in values]
    _draw_metric_bars(
        ax,
        labels,
        values,
        texts,
        colors,
        f"Execution Time Comparison - {summary['instance_name']}",
        "Seconds (Lower is Better)",
    )
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig


def create_utilization_comparison_figure(
    evaluation: Dict[str, Any],
    save_path: Optional[Path] = None,
) -> Figure:
    """Create a standalone bar chart comparing Average Machine Utilization."""
    results = evaluation["results"]
    summary = evaluation["summary"]

    fig = Figure(figsize=(6.4, 4.2), dpi=100)
    ax = fig.add_subplot(111)
    labels = _short_alg_labels(results)
    colors = ["#2b7bba", "#27ae60", "#e67e22", "#8e44ad"]
    values = [r["average_utilization"] if r["valid_schedule"] else 0.0 for r in results]
    texts = [f"{u:.1f}%" if r["valid_schedule"] else "N/A" for u, r in zip(values, results)]
    _draw_metric_bars(
        ax,
        labels,
        values,
        texts,
        colors,
        f"Average Machine Utilization - {summary['instance_name']}",
        "Utilization % (Higher is Better)",
        ylim=(0, 105),
    )
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig


def create_comparison_figure(
    evaluation: Dict[str, Any],
    save_path: Optional[Path] = None,
) -> Figure:
    """
    Create a 3-panel comparison plot for Makespan, Execution Time, and
    Average Machine Utilization.
    """
    results = evaluation["results"]
    summary = evaluation["summary"]
    optimal_makespan = summary.get("documented_optimal")

    fig = Figure(figsize=(11.8, 4.4), dpi=100)
    axes = fig.subplots(1, 3)

    labels = _short_alg_labels(results)
    bar_colors = ["#2b7bba", "#27ae60", "#e67e22", "#8e44ad"]

    makespans = [
        r["makespan"] if (r["valid_schedule"] and r["makespan"] is not None) else 0
        for r in results
    ]
    ms_texts = [
        str(r["makespan"]) if (r["valid_schedule"] and r["makespan"] is not None) else "N/A"
        for r in results
    ]
    ref = (
        (optimal_makespan, f"Optimal ({optimal_makespan})")
        if optimal_makespan is not None
        else None
    )
    _draw_metric_bars(
        axes[0],
        labels,
        makespans,
        ms_texts,
        bar_colors,
        "Makespan Comparison",
        "Makespan (Lower is Better)",
        ref_line=ref,
    )

    times = [r["execution_time"] for r in results]
    _draw_metric_bars(
        axes[1],
        labels,
        times,
        [f"{t:.3f}s" for t in times],
        bar_colors,
        "Execution Time Comparison",
        "Seconds (Lower is Better)",
    )

    utils = [r["average_utilization"] if r["valid_schedule"] else 0.0 for r in results]
    util_texts = [f"{u:.1f}%" if r["valid_schedule"] else "N/A" for u, r in zip(utils, results)]
    _draw_metric_bars(
        axes[2],
        labels,
        utils,
        util_texts,
        bar_colors,
        "Average Machine Utilization",
        "Utilization % (Higher is Better)",
        ylim=(0, 105),
    )

    fig.suptitle(
        f"Algorithm Comparison - {summary['instance_name']} "
        f"({summary['num_jobs']}x{summary['num_machines']})",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig
