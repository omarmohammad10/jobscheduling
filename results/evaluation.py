import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from algorithms.backtracking import solve_backtracking
from algorithms.genetic import solve_genetic
from algorithms.memetic import solve_memetic
from core.problem import JobShopProblem
from core.scheduler import HEURISTIC_FUNCTIONS


# Post-solve published OR-Library optimal makespans (never passed to solvers)
DOCUMENTED_OPTIMAL_MAKESPAN: Dict[str, int] = {
    "ft06": 55,
    "la01": 666,
    "la02": 655,
    "la05": 593,
    "la16": 945,
    "ft10": 930,
    "abz5": 1234,
}


# Fingerprint (hash of the job/machine/duration DATA) of each benchmark instance.
# The published optimum is used ONLY when a problem's data is identical to the benchmark's data,
# so a custom instance that merely reuses a benchmark NAME (e.g. "ft06") is never compared with it.
_BENCHMARK_FINGERPRINTS: Dict[str, str] = {
    "ft06": "da9495160759a9ee",
    "la01": "0575a942c7e52671",
    "la02": "f882ff016a6052ea",
    "la05": "4d8e23cbf6054176",
    "la16": "974fdf4da6594ff3",
    "ft10": "9def6d88f062efff",
    "abz5": "ee030f2a3188eae9",
}


def instance_fingerprint(problem: JobShopProblem) -> str:
    """Short hash of the problem data (names are ignored)."""
    text = json.dumps([[list(op) for op in job] for job in problem.jobs])
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def get_documented_optimal(problem: JobShopProblem) -> Optional[int]:
    """Published optimal makespan if (and only if) the problem DATA equals a known benchmark."""
    fingerprint = instance_fingerprint(problem)
    for name, known in _BENCHMARK_FINGERPRINTS.items():
        if fingerprint == known:
            return DOCUMENTED_OPTIMAL_MAKESPAN[name]
    return None


def get_reference_optimal(
    problem: JobShopProblem,
    results: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Optional[int], str]:
    """
    Reference makespan for Gap % and plot lines, with a label saying where it comes from:
    the published benchmark optimum (matched by data), else an optimum PROVEN by Backtracking
    in these results, else (None, ...) so no gap is shown. It is never given to the solvers.
    """
    documented = get_documented_optimal(problem)
    if documented is not None:
        return documented, "Benchmark Optimal"
    for r in results or []:
        if r.get("is_optimal_proven") and r.get("valid_schedule") and r.get("makespan") is not None:
            return r["makespan"], "Proven Optimal (Backtracking)"
    return None, "Optimal"


def run_backtracking(
    problem: JobShopProblem,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run Backtracking with Branch and Bound using node_limit as primary bound."""
    cfg = params or {}
    return solve_backtracking(
        problem,
        node_limit=cfg.get("node_limit", 50000),
        time_limit=cfg.get("time_limit", None),
    )


def run_genetic(
    problem: JobShopProblem,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run Genetic Algorithm using optional parameters."""
    cfg = params or {}
    return solve_genetic(
        problem,
        population_size=cfg.get("population_size", 40),
        generations=cfg.get("generations", 100),
        mutation_rate=cfg.get("mutation_rate", 0.15),
        crossover_rate=cfg.get("crossover_rate", 0.85),
        elitism_count=cfg.get("elitism_count", 2),
        tournament_size=cfg.get("tournament_size", 3),
        selection_method=cfg.get("selection_method", "tournament"),
        crossover_method=cfg.get("crossover_method", "order"),
        mutation_method=cfg.get("mutation_method", "swap"),
        survivor_method=cfg.get("survivor_method", "elitist"),
        heuristic=cfg.get("heuristic", "makespan"),
        seed=cfg.get("seed", None),
    )


def run_memetic(
    problem: JobShopProblem,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run Memetic Algorithm using optional parameters."""
    cfg = params or {}
    return solve_memetic(
        problem,
        population_size=cfg.get("population_size", 40),
        generations=cfg.get("generations", 100),
        mutation_rate=cfg.get("mutation_rate", 0.15),
        crossover_rate=cfg.get("crossover_rate", 0.85),
        local_search_iterations=cfg.get("local_search_iterations", 20),
        local_search_rate=cfg.get("local_search_rate", 0.3),
        elitism_count=cfg.get("elitism_count", 2),
        tournament_size=cfg.get("tournament_size", 3),
        selection_method=cfg.get("selection_method", "tournament"),
        crossover_method=cfg.get("crossover_method", "order"),
        mutation_method=cfg.get("mutation_method", "swap"),
        survivor_method=cfg.get("survivor_method", "elitist"),
        heuristic=cfg.get("heuristic", "makespan"),
        seed=cfg.get("seed", None),
    )


def _result_label(res: Dict[str, Any]) -> str:
    """Build a label that distinguishes heuristic algorithm configurations."""
    details = res.get("details") or {}
    if res.get("algorithm") == "Backtracking":
        return res["algorithm"]

    fields = (
        ("heuristic", "heuristic"),
        ("selection_method", "selection"),
        ("crossover_method", "crossover"),
        ("mutation_method", "mutation"),
        ("survivor_method", "survivor"),
        ("elitism_count", "elite"),
    )
    parts = [f"{label}={details[key]}" for key, label in fields if details.get(key) is not None]
    if parts:
        return f"{res['algorithm']} [{', '.join(parts)}]"
    return res["algorithm"]


def summarize_comparison(
    problem: JobShopProblem,
    results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Build a fair comparison summary across valid results only.
    Invalid or empty schedules are excluded from winner selection.
    """
    valid_results = [
        r for r in results
        if r.get("valid_schedule") and r.get("makespan") is not None
    ]
    invalid_algorithms = [
        _result_label(r) for r in results
        if not r.get("valid_schedule") or r.get("makespan") is None
    ]

    best_makespan_alg = None
    fastest_alg = None
    best_util_alg = None

    if valid_results:
        best_makespan_res = min(valid_results, key=lambda r: r["makespan"])
        fastest_res = min(valid_results, key=lambda r: r["execution_time"])
        best_util_res = max(valid_results, key=lambda r: r["average_utilization"])

        best_makespan_alg = {
            "algorithm": _result_label(best_makespan_res),
            "makespan": best_makespan_res["makespan"],
        }
        fastest_alg = {
            "algorithm": _result_label(fastest_res),
            "execution_time": fastest_res["execution_time"],
        }
        best_util_alg = {
            "algorithm": _result_label(best_util_res),
            "average_utilization": best_util_res["average_utilization"],
        }

    documented_optimal = get_documented_optimal(problem)
    if documented_optimal is None:
        proven = [
            r for r in results
            if r.get("is_optimal_proven") and r.get("valid_schedule") and r.get("makespan") is not None
        ]
        if proven:
            documented_optimal = proven[0]["makespan"]

    rows = []
    for r in results:
        details = r.get("details") or {}
        ms = r.get("makespan")
        gap_pct = None
        if documented_optimal and ms is not None and r.get("valid_schedule"):
            gap_pct = round(((ms - documented_optimal) / documented_optimal) * 100.0, 2)

        rows.append({
            "algorithm": _result_label(r),
            "status": r["status"],
            "valid_schedule": r["valid_schedule"],
            "is_optimal_proven": r["is_optimal_proven"],
            "makespan": ms,
            "optimal_gap_pct": gap_pct,
            "execution_time": round(r["execution_time"], 4),
            "average_utilization": r["average_utilization"],
            "heuristic": details.get("heuristic", "N/A"),
            "selection": details.get("selection_method", "N/A"),
        })

    return {
        "instance_name": problem.name,
        "num_jobs": problem.num_jobs,
        "num_machines": problem.num_machines,
        "documented_optimal": documented_optimal,
        "rows": rows,
        "best_makespan": best_makespan_alg,
        "fastest_valid": fastest_alg,
        "highest_utilization": best_util_alg,
        "excluded_invalid_or_empty": invalid_algorithms,
    }


def compare_algorithms(
    problem: JobShopProblem,
    bt_params: Optional[Dict[str, Any]] = None,
    ga_params: Optional[Dict[str, Any]] = None,
    ma_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run all three algorithms independently on the same instance and compare."""
    bt_res = run_backtracking(problem, bt_params)
    ga_res = run_genetic(problem, ga_params)
    ma_res = run_memetic(problem, ma_params)

    results = [bt_res, ga_res, ma_res]
    summary = summarize_comparison(problem, results)
    return {
        "problem": problem,
        "results": results,
        "summary": summary,
    }


def compare_heuristics(
    problem: JobShopProblem,
    ga_params: Optional[Dict[str, Any]] = None,
    ma_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Solve the problem separately with both heuristic (fitness) functions for GA and MA,
    then compare their impact on solution quality and runtime.
    """
    results: List[Dict[str, Any]] = []
    base_ga = dict(ga_params or {})
    base_ma = dict(ma_params or {})

    for h_key in HEURISTIC_FUNCTIONS:
        ga_cfg = {**base_ga, "heuristic": h_key}
        ma_cfg = {**base_ma, "heuristic": h_key}
        results.append(run_genetic(problem, ga_cfg))
        results.append(run_memetic(problem, ma_cfg))

    summary = summarize_comparison(problem, results)
    return {
        "problem": problem,
        "results": results,
        "summary": summary,
    }


def format_comparison_table(evaluation: Dict[str, Any]) -> str:
    """Format comparison metrics into a readable table with flexible label width."""
    summary = evaluation["summary"]
    opt_val = summary.get("documented_optimal")
    opt_str = str(opt_val) if opt_val is not None else "N/A"
    algorithm_width = max(
        [len("Algorithm")] + [len(str(row["algorithm"])) for row in summary["rows"]]
    )
    status_width = max([len("Status")] + [len(str(row["status"])) for row in summary["rows"]])
    separator = "-" * (algorithm_width + status_width + 72)
    lines = [
        f"Instance: {summary['instance_name']} "
        f"({summary['num_jobs']}x{summary['num_machines']}, Benchmark Optimal: {opt_str})",
        separator,
        f"{'Algorithm':<{algorithm_width}} | {'Status':<{status_width}} | {'Valid':<5} | {'Opt?':<5} | "
        f"{'Makespan':<8} | {'Gap%':<7} | {'Time(s)':<8} | {'Avg Util%'}",
        separator,
    ]
    for row in summary["rows"]:
        ms_txt = str(row["makespan"]) if row["makespan"] is not None else "N/A"
        gap_txt = f"{row['optimal_gap_pct']}%" if row["optimal_gap_pct"] is not None else "N/A"
        lines.append(
            f"{row['algorithm']:<{algorithm_width}} | {row['status']:<{status_width}} | "
            f"{str(row['valid_schedule']):<5} | {str(row['is_optimal_proven']):<5} | "
            f"{ms_txt:<8} | {gap_txt:<7} | {row['execution_time']:<8.4f} | "
            f"{row['average_utilization']:.2f}%"
        )
    lines.append(separator)

    if summary["best_makespan"]:
        lines.append(
            f"Best Makespan (Valid Only): {summary['best_makespan']['algorithm']} "
            f"({summary['best_makespan']['makespan']})"
        )
    if summary["fastest_valid"]:
        lines.append(
            f"Fastest Valid Solver      : {summary['fastest_valid']['algorithm']} "
            f"({summary['fastest_valid']['execution_time']:.4f}s)"
        )
    if summary["highest_utilization"]:
        lines.append(
            f"Highest Avg Utilization   : {summary['highest_utilization']['algorithm']} "
            f"({summary['highest_utilization']['average_utilization']:.2f}%)"
        )
    if summary["excluded_invalid_or_empty"]:
        lines.append(
            "Excluded from ranking (invalid/no schedule): "
            + ", ".join(summary["excluded_invalid_or_empty"])
        )
    return "\n".join(lines)


def save_evaluation_results(
    evaluation: Dict[str, Any],
    json_path: Optional[Path] = None,
    csv_path: Optional[Path] = None,
) -> None:
    """Save evaluation summary and detailed results to JSON and/or CSV."""
    if json_path is not None:
        path = Path(json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": evaluation["summary"],
            "results": evaluation["results"],
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    if csv_path is not None:
        path = Path(csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = evaluation["summary"]["rows"]
        if rows:
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
