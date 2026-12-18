"""
Repeatable GA / MA experiments for the Discussion & Analysis section.

Default mode is "one factor at a time": every factor is varied on its own while all the
other settings stay at the baseline, so each table shows the effect of that one factor:

    selection   : tournament, roulette          (parents' selection)
    crossover   : order, job_based              (crossover approach)
    mutation    : swap, insertion               (mutation approach)
    survivor    : elitist, generational         (survivors' selection)
    population  : 20, 40, 80                    (population size)
    elitism     : 0, 2, 5                       (elitism count, elitist survivor selection)
    local_search: 0, 10, 20, 40                 (MA local search iterations; 0 = no local search)

Use --full-factorial to run every combination instead (much slower).
Identical configurations are run only once and reused across factors.
"""

import argparse
import csv
import itertools
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from algorithms.genetic import (
    CROSSOVER_METHODS,
    MUTATION_METHODS,
    SELECTION_METHODS,
    SURVIVOR_METHODS,
)
from core.problem import DEFAULT_DATA_FILE, get_instance_by_name, get_instance_names
from core.scheduler import HEURISTIC_FUNCTIONS
from results.evaluation import get_documented_optimal, run_genetic, run_memetic

CONFIG_KEYS = (
    "selection",
    "crossover",
    "mutation",
    "survivor",
    "population_size",
    "elitism_count",
    "local_search_iterations",
)

# Factor name -> config key it changes
FACTORS = {
    "selection": "selection",
    "crossover": "crossover",
    "mutation": "mutation",
    "survivor": "survivor",
    "population": "population_size",
    "elitism": "elitism_count",
    "local_search": "local_search_iterations",
}


def build_configs(args: argparse.Namespace) -> List[Tuple[str, str, Dict]]:
    """Return (factor, algorithm, config) triples to run."""
    baseline = {
        "selection": args.base_selection,
        "crossover": args.base_crossover,
        "mutation": args.base_mutation,
        "survivor": args.base_survivor,
        "population_size": args.base_population,
        "elitism_count": args.base_elitism,
        "local_search_iterations": args.base_local_search,
    }
    values = {
        "selection": args.selections,
        "crossover": args.crossovers,
        "mutation": args.mutations,
        "survivor": args.survivors,
        "population_size": args.population_sizes,
        "elitism_count": args.elitism_counts,
        "local_search_iterations": args.local_search_iterations,
    }

    configs: List[Tuple[str, str, Dict]] = []
    if args.full_factorial:
        keys = list(values.keys())
        for combo in itertools.product(*(values[k] for k in keys)):
            cfg = dict(zip(keys, combo))
            configs.append(("full_factorial", "GA", cfg))
            configs.append(("full_factorial", "MA", cfg))
        return configs

    for factor in args.factors:
        key = FACTORS[factor]
        for value in values[key]:
            cfg = {**baseline, key: value}
            # Local search only exists in the MA; GA is the "no local search" reference
            algorithms = ("MA",) if factor == "local_search" else ("GA", "MA")
            for alg in algorithms:
                configs.append((factor, alg, cfg))
    return configs


def is_valid_config(cfg: Dict) -> Tuple[bool, str]:
    if cfg["elitism_count"] >= cfg["population_size"]:
        return False, "elitism must be smaller than population"
    if cfg["survivor"] == "generational" and cfg["elitism_count"] != 0:
        # Generational replacement ignores elitism; record it as 0 so the table is honest
        cfg["elitism_count"] = 0
    return True, ""


def run_experiments(args: argparse.Namespace) -> Tuple[Path, Path]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "experiment_results.csv"
    summary_path = output_dir / "experiment_summary.csv"

    configs = build_configs(args)
    cache: Dict[Tuple, Dict] = {}
    raw_rows: List[Dict] = []
    grouped: Dict[Tuple, List[Dict]] = defaultdict(list)

    for instance_name in args.instances:
        problem = get_instance_by_name(instance_name, DEFAULT_DATA_FILE)
        optimal = get_documented_optimal(problem)
        for factor, alg, base_cfg in configs:
            cfg = dict(base_cfg)
            ok, reason = is_valid_config(cfg)
            if not ok:
                print(f"Skipping {instance_name} {alg} {cfg}: {reason}")
                continue

            for seed in args.seeds:
                cache_key = (instance_name, alg, seed) + tuple(
                    cfg[k] if (alg == "MA" or k != "local_search_iterations") else None
                    for k in CONFIG_KEYS
                )
                if cache_key not in cache:
                    params = {
                        "population_size": cfg["population_size"],
                        "generations": args.generations,
                        "elitism_count": cfg["elitism_count"],
                        "selection_method": cfg["selection"],
                        "crossover_method": cfg["crossover"],
                        "mutation_method": cfg["mutation"],
                        "survivor_method": cfg["survivor"],
                        "heuristic": args.heuristic,
                        "seed": seed,
                    }
                    if alg == "MA":
                        params["local_search_iterations"] = cfg["local_search_iterations"]
                        params["local_search_rate"] = args.local_search_rate
                        result = run_memetic(problem, params)
                    else:
                        result = run_genetic(problem, params)
                    cache[cache_key] = result
                    print(
                        f"{instance_name} | {alg} | {factor} | "
                        + " ".join(f"{k}={cfg[k]}" for k in CONFIG_KEYS)
                        + f" | seed={seed} | makespan={result['makespan']}"
                    )
                result = cache[cache_key]

                row = {
                    "factor": factor,
                    "instance": instance_name,
                    "algorithm": alg,
                    **{k: cfg[k] for k in CONFIG_KEYS},
                    "generations": args.generations,
                    "heuristic": args.heuristic,
                    "seed": seed,
                    "makespan": result.get("makespan"),
                    "optimal": optimal if optimal is not None else "",
                    "execution_time_sec": round(result.get("execution_time", 0.0), 4),
                    "valid_schedule": result.get("valid_schedule", False),
                }
                if alg == "GA":
                    row["local_search_iterations"] = 0
                raw_rows.append(row)
                if row["valid_schedule"] and row["makespan"] is not None:
                    key = (factor, instance_name, alg) + tuple(row[k] for k in CONFIG_KEYS)
                    grouped[key].append(row)

    if raw_rows:
        with raw_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
            writer.writeheader()
            writer.writerows(raw_rows)

    summary_rows = []
    for key, rows in grouped.items():
        makespans = [r["makespan"] for r in rows]
        times = [r["execution_time_sec"] for r in rows]
        optimal = rows[0]["optimal"]
        mean_ms = statistics.mean(makespans)
        summary_rows.append({
            "factor": key[0],
            "instance": key[1],
            "algorithm": key[2],
            **dict(zip(CONFIG_KEYS, key[3:])),
            "valid_runs": len(rows),
            "best_makespan": min(makespans),
            "mean_makespan": round(mean_ms, 2),
            "std_makespan": round(statistics.pstdev(makespans), 2),
            "worst_makespan": max(makespans),
            "optimal": optimal,
            "mean_gap_pct": round((mean_ms - optimal) / optimal * 100, 2) if optimal else "",
            "mean_execution_time_sec": round(statistics.mean(times), 4),
        })

    if summary_rows:
        with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    return raw_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run repeatable GA/MA experiments (one factor at a time) and export CSV results."
    )
    parser.add_argument("--instances", nargs="+", default=["ft06", "la01", "la16"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--heuristic", default="makespan", choices=list(HEURISTIC_FUNCTIONS))
    parser.add_argument("--local-search-rate", type=float, default=0.3)
    parser.add_argument("--factors", nargs="+", default=list(FACTORS), choices=list(FACTORS),
                        help="Which factors to vary (default: all).")
    parser.add_argument("--full-factorial", action="store_true",
                        help="Run every combination of the value lists (slow).")

    # Values tried for each factor
    parser.add_argument("--selections", nargs="+", default=list(SELECTION_METHODS),
                        choices=list(SELECTION_METHODS))
    parser.add_argument("--crossovers", nargs="+", default=list(CROSSOVER_METHODS),
                        choices=list(CROSSOVER_METHODS))
    parser.add_argument("--mutations", nargs="+", default=list(MUTATION_METHODS),
                        choices=list(MUTATION_METHODS))
    parser.add_argument("--survivors", nargs="+", default=list(SURVIVOR_METHODS),
                        choices=list(SURVIVOR_METHODS))
    parser.add_argument("--population-sizes", nargs="+", type=int, default=[20, 40, 80])
    parser.add_argument("--elitism-counts", nargs="+", type=int, default=[0, 2, 5])
    parser.add_argument("--local-search-iterations", nargs="+", type=int, default=[0, 10, 20, 40])

    # Baseline (the value every other factor is held at)
    parser.add_argument("--base-selection", default="tournament", choices=list(SELECTION_METHODS))
    parser.add_argument("--base-crossover", default="order", choices=list(CROSSOVER_METHODS))
    parser.add_argument("--base-mutation", default="swap", choices=list(MUTATION_METHODS))
    parser.add_argument("--base-survivor", default="elitist", choices=list(SURVIVOR_METHODS))
    parser.add_argument("--base-population", type=int, default=40)
    parser.add_argument("--base-elitism", type=int, default=2)
    parser.add_argument("--base-local-search", type=int, default=20)

    parser.add_argument("--output-dir", default="experiment_results")
    args = parser.parse_args()

    available = set(get_instance_names(DEFAULT_DATA_FILE))
    unknown = [n for n in args.instances if n not in available]
    if unknown:
        parser.error("Unknown instance(s): " + ", ".join(unknown))
    if any(s < 2 for s in args.population_sizes) or args.base_population < 2:
        parser.error("Population sizes must be at least 2.")
    if any(c < 0 for c in args.elitism_counts) or args.base_elitism < 0:
        parser.error("Elitism counts cannot be negative.")
    if any(i < 0 for i in args.local_search_iterations) or args.base_local_search < 0:
        parser.error("Local search iterations cannot be negative.")
    if args.generations < 1:
        parser.error("Generations must be at least 1.")

    raw_path, summary_path = run_experiments(args)
    print("\nExperiments completed.")
    print(f"Detailed results: {raw_path}")
    print(f"Summary results : {summary_path}")


if __name__ == "__main__":
    main()
