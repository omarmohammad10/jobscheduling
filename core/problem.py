from dataclasses import dataclass
import json
import re
from pathlib import Path
from typing import List, Optional, Tuple


DEFAULT_DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "instances.json"

# "source" values that mark instances created by the user (these may be re-saved/replaced)
USER_SOURCES = ("Custom", "User Custom Input")


@dataclass
class JobShopProblem:
    """Represents a Classic Job Shop Scheduling Problem instance."""

    name: str
    num_jobs: int
    num_machines: int
    jobs: List[List[Tuple[int, int]]]
    source: str = "Custom"
    description: str = ""

    @property
    def total_operations(self) -> int:
        return sum(len(job) for job in self.jobs)

    @property
    def total_processing_time(self) -> int:
        return sum(duration for job in self.jobs for _, duration in job)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "source": self.source,
            "num_jobs": self.num_jobs,
            "num_machines": self.num_machines,
            "jobs": [[[m, d] for m, d in job] for job in self.jobs],
        }


def validate_problem(problem: JobShopProblem) -> bool:
    """Validate problem structure, machine IDs, and processing times."""
    if not isinstance(problem, JobShopProblem):
        raise ValueError("Problem must be a JobShopProblem instance.")
    if not problem.name or not str(problem.name).strip():
        raise ValueError("Instance name cannot be empty.")
    if problem.num_machines <= 0:
        raise ValueError("Number of machines must be positive.")
    if problem.num_jobs <= 0 or not problem.jobs:
        raise ValueError("Number of jobs must be positive.")
    if len(problem.jobs) != problem.num_jobs:
        raise ValueError(
            f"num_jobs ({problem.num_jobs}) does not match jobs length ({len(problem.jobs)})."
        )

    for job_id, job in enumerate(problem.jobs):
        if not job:
            raise ValueError(f"Job {job_id} must contain at least one operation.")
        for op_idx, operation in enumerate(job):
            if len(operation) != 2:
                raise ValueError(
                    f"Job {job_id}, operation {op_idx} must be a (machine, duration) pair."
                )
            machine_id, duration = operation
            if not isinstance(machine_id, int) or isinstance(machine_id, bool):
                raise ValueError(f"Machine ID in job {job_id} must be an integer.")
            if not isinstance(duration, int) or isinstance(duration, bool):
                raise ValueError(f"Processing time in job {job_id} must be an integer.")
            if machine_id < 0 or machine_id >= problem.num_machines:
                raise ValueError(
                    f"Invalid machine ID {machine_id} in job {job_id}; "
                    f"must be in [0, {problem.num_machines - 1}]."
                )
            if duration <= 0:
                raise ValueError(
                    f"Processing time in job {job_id}, operation {op_idx} must be > 0."
                )

    return True


def unused_machines(problem: JobShopProblem) -> List[int]:
    """Machine IDs in [0, num_machines) that no operation uses (e.g. machine 0 when input is 1-based)."""
    used = {m for job in problem.jobs for m, _ in job}
    return [m for m in range(problem.num_machines) if m not in used]


def _problem_from_dict(raw: dict) -> JobShopProblem:
    jobs = [
        [(int(op[0]), int(op[1])) for op in job]
        for job in raw["jobs"]
    ]
    num_jobs = int(raw.get("num_jobs", len(jobs)))
    num_machines = int(raw["num_machines"])
    problem = JobShopProblem(
        name=str(raw["name"]),
        num_jobs=num_jobs,
        num_machines=num_machines,
        jobs=jobs,
        source=str(raw.get("source", "Unknown")),
        description=str(raw.get("description", "")),
    )
    validate_problem(problem)
    return problem


def load_instances(filepath: Path = DEFAULT_DATA_FILE) -> List[JobShopProblem]:
    """Load and validate all problem instances from the JSON dataset file."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    raw_instances = data.get("instances", [])
    if not raw_instances:
        raise ValueError("No instances found in dataset file.")

    return [_problem_from_dict(item) for item in raw_instances]


def get_instance_names(filepath: Path = DEFAULT_DATA_FILE) -> List[str]:
    """Return the list of available instance names."""
    return [inst.name for inst in load_instances(filepath)]


def get_instance_by_name(name: str, filepath: Path = DEFAULT_DATA_FILE) -> JobShopProblem:
    """Load a single problem instance by name."""
    for inst in load_instances(filepath):
        if inst.name == name:
            return inst
    raise KeyError(f"Instance '{name}' not found in {filepath}.")


def save_instance(problem: JobShopProblem, filepath: Path = DEFAULT_DATA_FILE) -> None:
    """Validate and save a new or updated problem instance to the JSON dataset."""
    validate_problem(problem)
    path = Path(filepath)
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"dataset_source": "Custom & Benchmark Instances", "instances": []}

    instances = data.get("instances", [])
    updated = False
    for idx, item in enumerate(instances):
        if item.get("name") == problem.name:
            # Protect benchmark instances: only instances created by the user may be replaced.
            if item.get("source", "Custom") not in USER_SOURCES:
                raise ValueError(
                    f"'{problem.name}' is an existing benchmark/dataset instance and cannot be "
                    f"overwritten. Please choose another name."
                )
            instances[idx] = problem.to_dict()
            updated = True
            break
    if not updated:
        instances.append(problem.to_dict())

    data["instances"] = instances
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def parse_jobs_text(
    text: str,
    num_machines: Optional[int] = None,
) -> Tuple[List[List[Tuple[int, int]]], int]:
    """
    Parse job definitions from text lines.
    Supported line formats per job:
      - OR-Library format: '0 3 1 2 2 2'
      - Pair format: '0:3, 1:2, 2:2'
    """
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        raise ValueError("Job specification text cannot be empty.")

    # OR-Library files start with a header line "n_jobs n_machines" (e.g. "6 6").
    # It is skipped only when the rest of the text clearly matches it: exactly n_jobs lines,
    # each holding n_machines (machine, duration) pairs. Otherwise the first line is a normal job.
    header_machines: Optional[int] = None
    first = lines[0].replace(",", " ").split()
    if len(lines) > 1 and ":" not in lines[0] and len(first) == 2 and all(t.isdigit() for t in first):
        header_jobs, header_m = int(first[0]), int(first[1])
        rest = lines[1:]
        if header_jobs == len(rest) and all(
            ":" not in ln and len(ln.replace(",", " ").split()) == 2 * header_m for ln in rest
        ):
            lines = rest
            header_machines = header_m

    jobs: List[List[Tuple[int, int]]] = []
    max_machine_id = -1

    for line_idx, line in enumerate(lines):
        if ":" in line:
            # accept "0:3, 1:2", "0:3 1:2" and "0 : 3 ; 1 : 2" (commas, semicolons or spaces between pairs)
            normalized = re.sub(r"\s*:\s*", ":", line)
            tokens = [part for part in re.split(r"[,;\s]+", normalized) if part]
            ops: List[Tuple[int, int]] = []
            for tok in tokens:
                parts = tok.split(":")
                if len(parts) != 2:
                    raise ValueError(f"Invalid operation '{tok}' on line {line_idx + 1}.")
                m, d = int(parts[0].strip()), int(parts[1].strip())
                ops.append((m, d))
                max_machine_id = max(max_machine_id, m)
        else:
            nums = [int(x) for x in line.replace(",", " ").split()]
            if len(nums) % 2 != 0 or not nums:
                raise ValueError(
                    f"Line {line_idx + 1} must contain pairs of (machine duration)."
                )
            ops = [(nums[i], nums[i + 1]) for i in range(0, len(nums), 2)]
            for m, _ in ops:
                max_machine_id = max(max_machine_id, m)
        jobs.append(ops)

    inferred_machines = max_machine_id + 1
    if num_machines is None:
        num_machines = header_machines if header_machines is not None else inferred_machines
    return jobs, num_machines
