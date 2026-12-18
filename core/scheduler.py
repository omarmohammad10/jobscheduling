from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.problem import JobShopProblem


ScheduleOp = Dict[str, int]

HEURISTIC_FUNCTIONS = {
    "makespan": "H1: Makespan Minimization",
    "flow_time": "H2: Total Flow Time & Makespan",
}


def validate_sequence(sequence: Sequence[int], problem: JobShopProblem) -> bool:
    """Verify that an operation-based sequence has exact job counts."""
    if len(sequence) != problem.total_operations:
        return False

    counts = [0] * problem.num_jobs
    for job_id in sequence:
        if not isinstance(job_id, int) or job_id < 0 or job_id >= problem.num_jobs:
            return False
        counts[job_id] += 1

    return all(counts[j] == len(problem.jobs[j]) for j in range(problem.num_jobs))


def decode_schedule(sequence: Sequence[int], problem: JobShopProblem) -> List[ScheduleOp]:
    """
    Decode an operation-based sequence (job IDs with repetitions) into a
    valid semi-active schedule respecting job precedence and machine capacity.
    """
    if not validate_sequence(sequence, problem):
        raise ValueError("Invalid operation sequence for the given problem.")

    job_next_op = [0] * problem.num_jobs
    job_ready = [0] * problem.num_jobs
    machine_ready = [0] * problem.num_machines
    schedule: List[ScheduleOp] = []

    for job_id in sequence:
        op_idx = job_next_op[job_id]
        machine_id, duration = problem.jobs[job_id][op_idx]

        start = max(job_ready[job_id], machine_ready[machine_id])
        end = start + duration

        schedule.append({
            "job": job_id,
            "operation": op_idx,
            "machine": machine_id,
            "start": start,
            "end": end,
            "duration": duration,
        })

        job_ready[job_id] = end
        machine_ready[machine_id] = end
        job_next_op[job_id] += 1

    return schedule


def calculate_makespan(schedule: List[ScheduleOp]) -> int:
    """Return total completion time (makespan) of the schedule."""
    if not schedule:
        return 0
    return max(op["end"] for op in schedule)


def calculate_total_flow_time(schedule: List[ScheduleOp], problem: JobShopProblem) -> int:
    """Return sum of completion times across all jobs."""
    if not schedule:
        return 0
    job_completion = [0] * problem.num_jobs
    for op in schedule:
        j = op["job"]
        if op["end"] > job_completion[j]:
            job_completion[j] = op["end"]
    return sum(job_completion)


def evaluate_heuristic(
    schedule: List[ScheduleOp],
    problem: JobShopProblem,
    heuristic_name: str = "makespan",
) -> Tuple[int, float, float]:
    """
    Evaluate a decoded schedule using the selected heuristic / fitness function.
    Returns (makespan, objective_cost, fitness).
    - makespan: minimizes C_max, fitness = 1 / (1 + C_max)
    - flow_time: minimizes weighted (0.5 * C_max + 0.5 * avg_job_completion),
                 fitness = 1 / (1 + objective_cost)
    """
    makespan = calculate_makespan(schedule)
    if heuristic_name == "makespan":
        cost = float(makespan)
    elif heuristic_name == "flow_time":
        total_flow = calculate_total_flow_time(schedule, problem)
        avg_flow = total_flow / problem.num_jobs
        cost = 0.5 * makespan + 0.5 * avg_flow
    else:
        raise ValueError(f"Unknown heuristic function: '{heuristic_name}'.")

    fitness = 1.0 / (1.0 + cost)
    return makespan, cost, fitness


def calculate_machine_utilization(
    schedule: List[ScheduleOp],
    problem: JobShopProblem,
    makespan: Optional[int] = None,
) -> Tuple[Dict[int, float], float]:
    """
    Calculate per-machine utilization (%) and average utilization (%).
    Utilization_m = (busy_time_m / makespan) * 100.
    """
    if not schedule:
        empty_util = {m: 0.0 for m in range(problem.num_machines)}
        return empty_util, 0.0

    if makespan is None:
        makespan = calculate_makespan(schedule)
    if makespan <= 0:
        empty_util = {m: 0.0 for m in range(problem.num_machines)}
        return empty_util, 0.0

    busy_time = {m: 0 for m in range(problem.num_machines)}
    for op in schedule:
        m = op["machine"]
        busy_time[m] = busy_time.get(m, 0) + (op["end"] - op["start"])

    utilization = {
        m: round((busy_time[m] / makespan) * 100.0, 2)
        for m in range(problem.num_machines)
    }
    avg_utilization = round(sum(utilization.values()) / problem.num_machines, 2)
    return utilization, avg_utilization


def check_schedule(schedule: List[ScheduleOp], problem: JobShopProblem) -> Tuple[bool, str]:
    """
    Validate a schedule against all Classic JSSP constraints.
    Returns (is_valid, reason).
    """
    if len(schedule) != problem.total_operations:
        return (
            False,
            f"Expected {problem.total_operations} operations, got {len(schedule)}.",
        )

    by_key: Dict[Tuple[int, int], ScheduleOp] = {}
    for op in schedule:
        key = (op["job"], op["operation"])
        if key in by_key:
            return False, f"Duplicate operation {key} found."
        by_key[key] = op

    for job_id, job in enumerate(problem.jobs):
        for op_idx, (expected_machine, expected_duration) in enumerate(job):
            op = by_key.get((job_id, op_idx))
            if op is None:
                return False, f"Missing operation (job={job_id}, op={op_idx})."
            if op["machine"] != expected_machine:
                return (
                    False,
                    f"Operation (job={job_id}, op={op_idx}) assigned to machine "
                    f"{op['machine']}, expected {expected_machine}.",
                )
            if op["start"] < 0:
                return False, f"Negative start time in operation (job={job_id}, op={op_idx})."
            if op["end"] - op["start"] != expected_duration:
                return (
                    False,
                    f"Invalid duration in operation (job={job_id}, op={op_idx}).",
                )
            if op_idx > 0:
                prev_op = by_key[(job_id, op_idx - 1)]
                if op["start"] < prev_op["end"]:
                    return (
                        False,
                        f"Job precedence violated in job {job_id}: "
                        f"op {op_idx} starts at {op['start']} before op {op_idx - 1} ends at {prev_op['end']}.",
                    )

    per_machine: Dict[int, List[Tuple[int, int, int, int]]] = {}
    for op in schedule:
        per_machine.setdefault(op["machine"], []).append(
            (op["start"], op["end"], op["job"], op["operation"])
        )

    for machine_id, intervals in per_machine.items():
        intervals.sort()
        for idx in range(len(intervals) - 1):
            curr = intervals[idx]
            nxt = intervals[idx + 1]
            if nxt[0] < curr[1]:
                return (
                    False,
                    f"Machine {machine_id} overlap: (J{curr[2]}-O{curr[3]} ends {curr[1]}) "
                    f"and (J{nxt[2]}-O{nxt[3]} starts {nxt[0]}).",
                )

    return True, "Valid schedule"


def validate_schedule(schedule: List[ScheduleOp], problem: JobShopProblem) -> bool:
    """Return True if the schedule satisfies all Classic JSSP constraints."""
    is_valid, _ = check_schedule(schedule, problem)
    return is_valid


def build_algorithm_result(
    algorithm: str,
    problem: JobShopProblem,
    status: str,
    schedule: List[ScheduleOp],
    execution_time: float,
    is_optimal_proven: bool = False,
    fitness: Optional[float] = None,
    evolution_history: Optional[List[Dict[str, Any]]] = None,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a unified result dictionary for any JSSP solver."""
    has_schedule = bool(schedule)
    valid = validate_schedule(schedule, problem) if has_schedule else False
    makespan = calculate_makespan(schedule) if has_schedule else None
    utilization, avg_utilization = (
        calculate_machine_utilization(schedule, problem, makespan)
        if has_schedule
        else ({m: 0.0 for m in range(problem.num_machines)}, 0.0)
    )

    return {
        "algorithm": algorithm,
        "instance_name": problem.name,
        "status": status,
        "schedule": schedule,
        "makespan": makespan,
        "execution_time": execution_time,
        "machine_utilization": utilization,
        "average_utilization": avg_utilization,
        "valid_schedule": valid,
        "fitness": fitness,
        "evolution_history": evolution_history,
        "is_optimal_proven": bool(is_optimal_proven and valid),
        "details": details or {},
    }
