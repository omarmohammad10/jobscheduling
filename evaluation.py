"""
Runs the algorithms on the problem instances and compares them by makespan,
execution time, gap from the best known answer, and schedule validity.

Each algorithm provides solve(problem), which may return:
    - a sequence (list of job numbers)
    - a Schedule object
    - (sequence_or_schedule, history)
    - {"sequence" or "schedule": ..., "history": [...]}
history = best makespan per generation (used for the convergence chart).
"""

import csv
import json
import os
import random
import statistics
import time
from dataclasses import dataclass, field

from core.scheduler import Schedule, build_schedule


@dataclass
class RunResult:
    algorithm: str
    instance: str
    run: int
    makespan: float
    time_sec: float
    valid: bool
    errors: list = field(default_factory=list)
    best_known: float = None
    history: list = None
    schedule: Schedule = None

    @property
    def gap_percent(self):
        if not self.best_known or not self.valid:
            return None
        return 100.0 * (self.makespan - self.best_known) / self.best_known

    def to_dict(self):
        return {
            "algorithm": self.algorithm,
            "instance": self.instance,
            "run": self.run,
            "makespan": self.makespan,
            "time_sec": round(self.time_sec, 6),
            "valid": self.valid,
            "best_known": self.best_known,
            "gap_percent": None if self.gap_percent is None else round(self.gap_percent, 2),
            "errors": self.errors,
        }


def to_schedule(problem, answer):
    """Convert any supported algorithm output into (schedule, history)."""
    history = None

    if isinstance(answer, dict):
        history = answer.get("history")
        answer = answer.get("schedule", answer.get("sequence"))
    elif isinstance(answer, tuple) and len(answer) == 2:
        answer, history = answer

    if isinstance(answer, Schedule):
        schedule = answer
    elif hasattr(answer, "operations") and hasattr(answer, "makespan"):
        schedule = answer
    elif isinstance(answer, (list, tuple)):
        schedule = build_schedule(problem, list(answer))
    else:
        raise TypeError(f"Unsupported algorithm output type: {type(answer)}")

    return schedule, (list(history) if history is not None else None)


def run_algorithm(name, solve, problem, runs=1, seed=0):
    results = []
    for r in range(runs):
        random.seed(seed + r)
        start = time.perf_counter()
        try:
            answer = solve(problem)
            elapsed = time.perf_counter() - start
            schedule, history = to_schedule(problem, answer)
            if isinstance(schedule, Schedule):
                valid, errors = schedule.is_valid()
            else:
                valid, errors = True, []
            makespan = schedule.makespan
        except Exception as e:
            elapsed = time.perf_counter() - start
            schedule, history, makespan = None, None, float("inf")
            valid, errors = False, [f"Crashed: {type(e).__name__}: {e}"]

        results.append(RunResult(
            algorithm=name, instance=problem.name, run=r + 1,
            makespan=makespan, time_sec=elapsed, valid=valid, errors=errors,
            best_known=problem.known_optimum, history=history, schedule=schedule,
        ))
        status = "OK" if valid else "INVALID"
        print(f"  {name:<14} {problem.name:<12} run {r + 1}: "
              f"makespan={makespan}  time={elapsed:.3f}s  {status}")
    return results


def compare(algorithms, instances, runs=5, seed=0, max_operations=None):
    """
    algorithms     : {"Genetic": solve_fn, ...}
    instances      : list of JobShopProblem
    max_operations : e.g. {"Backtracking": 12} to skip instances that are too large
    """
    max_operations = max_operations or {}
    all_results = []
    for problem in instances:
        print(f"\n=== {problem.name} ({problem.num_jobs}x{problem.num_machines}) ===")
        for name, solve in algorithms.items():
            limit = max_operations.get(name)
            if limit is not None and problem.total_operations > limit:
                print(f"  {name:<14} skipped ({problem.total_operations} operations > limit {limit})")
                continue
            # Backtracking is deterministic, one run is enough
            n_runs = 1 if "backtrack" in name.lower() else runs
            all_results += run_algorithm(name, solve, problem, n_runs, seed)
    return all_results


def summarize(results):
    groups = {}
    for r in results:
        groups.setdefault((r.instance, r.algorithm), []).append(r)

    rows = []
    for (instance, algorithm), runs in groups.items():
        ok = [r for r in runs if r.valid]
        spans = [r.makespan for r in ok]
        times = [r.time_sec for r in runs]
        best_known = runs[0].best_known
        best = min(spans) if spans else None
        rows.append({
            "instance": instance,
            "algorithm": algorithm,
            "runs": len(runs),
            "valid_runs": len(ok),
            "best": best,
            "avg": round(statistics.mean(spans), 2) if spans else None,
            "worst": max(spans) if spans else None,
            "std": round(statistics.stdev(spans), 2) if len(spans) > 1 else 0.0,
            "avg_time_sec": round(statistics.mean(times), 4),
            "best_known": best_known,
            "gap_percent": (round(100.0 * (best - best_known) / best_known, 2)
                            if best is not None and best_known else None),
        })
    return rows


def best_run(results, algorithm, instance):
    runs = [r for r in results if r.algorithm == algorithm and r.instance == instance and r.valid]
    return min(runs, key=lambda r: r.makespan) if runs else None


def print_table(summary):
    cols = ["instance", "algorithm", "best", "avg", "worst", "std",
            "avg_time_sec", "best_known", "gap_percent", "valid_runs", "runs"]
    headers = ["Instance", "Algorithm", "Best", "Avg", "Worst", "Std",
               "Time(s)", "Known", "Gap%", "Valid", "Runs"]
    table = [[("-" if row[c] is None else str(row[c])) for c in cols] for row in summary]
    widths = [max(len(h), *(len(t[i]) for t in table)) if table else len(h)
              for i, h in enumerate(headers)]
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    print("\n" + line)
    print("-" * len(line))
    for t in table:
        print("  ".join(v.ljust(w) for v, w in zip(t, widths)))


def save_csv(rows, path):
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def save_json(results, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([r.to_dict() for r in results], f, indent=2)
    print(f"Saved {path}")
