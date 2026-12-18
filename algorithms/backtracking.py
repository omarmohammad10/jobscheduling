import sys
import time
from typing import Any, Dict, List, Optional

from core.problem import JobShopProblem
from core.scheduler import build_algorithm_result, decode_schedule


class _SearchStopped(Exception):
    """Internal signal raised when a node or time limit is reached."""


def solve_backtracking(
    problem: JobShopProblem,
    node_limit: Optional[int] = 50000,
    time_limit: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Solve a Classic JSSP instance using Backtracking Search with Branch and Bound.
    Uses node_limit as the primary hardware-independent bound, with optional time_limit.
    """
    start_time = time.perf_counter()
    num_jobs = problem.num_jobs
    num_machines = problem.num_machines
    total_ops = problem.total_operations
    sys.setrecursionlimit(max(sys.getrecursionlimit(), total_ops * 2 + 1000))

    # Precompute remaining work for each job starting from operation index k
    remaining_job_work: List[List[int]] = []
    machine_load = [0] * num_machines
    for job in problem.jobs:
        rem = [0] * (len(job) + 1)
        acc = 0
        for k in range(len(job) - 1, -1, -1):
            acc += job[k][1]
            rem[k] = acc
            machine_load[job[k][0]] += job[k][1]
        remaining_job_work.append(rem)

    next_op = [0] * num_jobs
    job_ready = [0] * num_jobs
    machine_ready = [0] * num_machines
    current_sequence: List[int] = []

    best_makespan = float("inf")
    best_sequence: Optional[List[int]] = None
    nodes_explored = 0
    pruned_nodes = 0
    stop_reason = "completed"

    def compute_lower_bound(cur_makespan: int) -> int:
        lb = cur_makespan
        for j in range(num_jobs):
            k = next_op[j]
            if k < len(problem.jobs[j]):
                lb = max(lb, job_ready[j] + remaining_job_work[j][k])
        for m in range(num_machines):
            lb = max(lb, machine_ready[m] + machine_load[m])
        return lb

    def backtrack(scheduled_count: int, cur_makespan: int) -> None:
        nonlocal best_makespan, best_sequence, nodes_explored, pruned_nodes, stop_reason
        nodes_explored += 1

        if node_limit is not None and nodes_explored > node_limit:
            stop_reason = "node_limit"
            raise _SearchStopped()
        if (
            time_limit is not None
            and (nodes_explored & 0x3FF) == 0
            and (time.perf_counter() - start_time) >= time_limit
        ):
            stop_reason = "time_limit"
            raise _SearchStopped()

        if scheduled_count == total_ops:
            if cur_makespan < best_makespan:
                best_makespan = cur_makespan
                best_sequence = current_sequence.copy()
            return

        # Branch and Bound pruning
        if compute_lower_bound(cur_makespan) >= best_makespan:
            pruned_nodes += 1
            return

        # Giffler-Thompson active schedule conflict set
        candidates = []
        min_ect = None
        conflict_machine = None
        for j in range(num_jobs):
            k = next_op[j]
            if k >= len(problem.jobs[j]):
                continue
            m, dur = problem.jobs[j][k]
            est = max(job_ready[j], machine_ready[m])
            ect = est + dur
            if min_ect is None or ect < min_ect:
                min_ect = ect
                conflict_machine = m
            candidates.append((est, dur, j, m))

        conflict_set = [
            (est, dur, j)
            for est, dur, j, m in candidates
            if m == conflict_machine and est < min_ect
        ]
        conflict_set.sort()

        for est, dur, j in conflict_set:
            k = next_op[j]
            m = problem.jobs[j][k][0]
            end = est + dur

            prev_job_ready = job_ready[j]
            prev_machine_ready = machine_ready[m]

            current_sequence.append(j)
            job_ready[j] = end
            machine_ready[m] = end
            machine_load[m] -= dur
            next_op[j] += 1

            backtrack(scheduled_count + 1, max(cur_makespan, end))

            next_op[j] -= 1
            machine_load[m] += dur
            machine_ready[m] = prev_machine_ready
            job_ready[j] = prev_job_ready
            current_sequence.pop()

    try:
        backtrack(0, 0)
    except _SearchStopped:
        pass

    elapsed = time.perf_counter() - start_time
    schedule = decode_schedule(best_sequence, problem) if best_sequence is not None else []

    if best_sequence is None:
        status = "No Solution Found"
        is_optimal = False
    elif stop_reason == "completed":
        status = "Optimal Proven"
        is_optimal = True
    elif stop_reason == "node_limit":
        status = "Node Limit Reached"
        is_optimal = False
    else:
        status = "Time Limit Reached"
        is_optimal = False

    return build_algorithm_result(
        algorithm="Backtracking",
        problem=problem,
        status=status,
        schedule=schedule,
        execution_time=elapsed,
        is_optimal_proven=is_optimal,
        fitness=None,
        evolution_history=None,
        details={
            "nodes_explored": nodes_explored,
            "pruned_nodes": pruned_nodes,
            "stop_reason": stop_reason,
            "node_limit": node_limit,
            "time_limit": time_limit,
        },
    )
