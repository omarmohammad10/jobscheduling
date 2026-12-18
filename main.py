import argparse
from pathlib import Path
import statistics

from algorithms.genetic import SELECTION_METHODS
from core.problem import DEFAULT_DATA_FILE, get_instance_by_name, get_instance_names
from core.scheduler import HEURISTIC_FUNCTIONS
from results.evaluation import (
    compare_algorithms,
    compare_heuristics,
    format_comparison_table,
    run_genetic,
    run_memetic,
)


def run_cli(
    instance_name: str,
    node_limit: int,
    time_limit: float | None,
    generations: int,
    pop_size: int,
    selection: str,
    heuristic: str,
    runs: int = 1,
    do_compare_heuristics: bool = False,
) -> None:
    """Run solvers from the command line and print comparison tables."""
    problem = get_instance_by_name(instance_name, DEFAULT_DATA_FILE)

    ga_cfg = {
        "population_size": pop_size,
        "generations": generations,
        "selection_method": selection,
        "heuristic": heuristic,
    }
    ma_cfg = {
        "population_size": pop_size,
        "generations": generations,
        "local_search_iterations": 20,
        "selection_method": selection,
        "heuristic": heuristic,
    }

    if do_compare_heuristics:
        evaluation = compare_heuristics(problem, ga_params=ga_cfg, ma_params=ma_cfg)
    else:
        evaluation = compare_algorithms(
            problem,
            bt_params={"node_limit": node_limit, "time_limit": time_limit},
            ga_params=ga_cfg,
            ma_params=ma_cfg,
        )
    print(format_comparison_table(evaluation))

    if runs > 1:
        print(f"\nGA/MA statistics over {runs} runs (seeds 0..{runs - 1}):")
        for label, fn, base in (
            ("Genetic Algorithm", run_genetic, ga_cfg),
            ("Memetic Algorithm", run_memetic, ma_cfg),
        ):
            spans, times = [], []
            for seed in range(runs):
                res = fn(problem, {**base, "seed": seed})
                spans.append(res["makespan"])
                times.append(res["execution_time"])
            print(
                f"{label:<18} best={min(spans)} mean={statistics.mean(spans):.1f} "
                f"std={statistics.pstdev(spans):.1f} worst={max(spans)} "
                f"avg_time={statistics.mean(times):.2f}s"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Job Shop Scheduling Problem Solver Using AI Algorithms"
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run a command-line comparison instead of launching the Tkinter GUI.",
    )
    parser.add_argument(
        "--instance",
        type=str,
        default="ft06",
        help="Benchmark instance name for CLI mode (default: ft06).",
    )
    parser.add_argument(
        "--node-limit",
        type=int,
        default=50000,
        help="Primary Backtracking node limit for CLI mode (default: 50000).",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=None,
        help="Optional Backtracking time limit in seconds for CLI mode (default: None).",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=100,
        help="Generations for GA and MA in CLI mode (default: 100).",
    )
    parser.add_argument(
        "--pop-size",
        type=int,
        default=40,
        help="Population size for GA and MA in CLI mode (default: 40).",
    )
    parser.add_argument(
        "--selection",
        type=str,
        default="tournament",
        choices=list(SELECTION_METHODS.keys()),
        help="Selection method for GA and MA (default: tournament).",
    )
    parser.add_argument(
        "--heuristic",
        type=str,
        default="makespan",
        choices=list(HEURISTIC_FUNCTIONS.keys()),
        help="Heuristic (fitness) function for GA and MA (default: makespan).",
    )
    parser.add_argument(
        "--compare-heuristics",
        action="store_true",
        help="Compare both heuristic functions across GA and MA in CLI mode.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of seeds for GA/MA statistics in CLI mode (default: 1).",
    )
    parser.add_argument(
        "--list-instances",
        action="store_true",
        help="Print available benchmark instances and exit.",
    )

    args = parser.parse_args()

    if args.list_instances:
        print("Available instances:", ", ".join(get_instance_names(DEFAULT_DATA_FILE)))
        return

    if args.cli:
        run_cli(
            args.instance,
            args.node_limit,
            args.time_limit,
            args.generations,
            args.pop_size,
            args.selection,
            args.heuristic,
            args.runs,
            args.compare_heuristics,
        )
    else:
        from GUI.gui import launch_gui

        launch_gui(Path(DEFAULT_DATA_FILE))


if __name__ == "__main__":
    main()
