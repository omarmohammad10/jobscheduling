import random
import time


def normalize_jobs(problem):
    jobs = problem["jobs"]
    if isinstance(jobs, dict):
        jobs = [jobs[k] for k in sorted(jobs.keys())]
    return [[(int(op[0]), int(op[1])) for op in job] for job in jobs]


def count_machines(jobs):
    return 1 + max(m for job in jobs for m, _ in job)


def decode_schedule(chromosome, jobs, num_machines):
    job_next_op = [0] * len(jobs)
    job_free = [0] * len(jobs)
    machine_free = [0] * num_machines
    schedule = []

    for job_id in chromosome:
        machine, duration = jobs[job_id][job_next_op[job_id]]
        start = max(job_free[job_id], machine_free[machine])
        end = start + duration
        schedule.append({
            "job": job_id,
            "op": job_next_op[job_id],
            "machine": machine,
            "start": start,
            "end": end,
        })
        job_free[job_id] = machine_free[machine] = end
        job_next_op[job_id] += 1

    makespan = max(job_free) if schedule else float("inf")
    return schedule, makespan


def validate_schedule(schedule, jobs):
    expected = sum(len(j) for j in jobs)
    if len(schedule) != expected:
        return False

    by_job = {}
    by_machine = {}
    for item in schedule:
        by_job.setdefault(item["job"], []).append(item)
        by_machine.setdefault(item["machine"], []).append(item)

    for job_id, ops in by_job.items():
        ops.sort(key=lambda x: x["op"])
        if len(ops) != len(jobs[job_id]):
            return False
        prev_end = 0
        for k, item in enumerate(ops):
            machine, duration = jobs[job_id][k]
            if item["machine"] != machine or item["end"] - item["start"] != duration:
                return False
            if item["start"] < prev_end:
                return False
            prev_end = item["end"]

    for ops in by_machine.values():
        ops.sort(key=lambda x: x["start"])
        for a, b in zip(ops, ops[1:]):
            if b["start"] < a["end"]:
                return False
    return True


class Evaluator:

    def __init__(self, jobs, num_machines):
        self.jobs = jobs
        self.num_machines = num_machines
        self.cache = {}
        self.evaluations = 0

    def makespan(self, chromosome):
        key = tuple(chromosome)
        if key not in self.cache:
            self.evaluations += 1
            self.cache[key] = decode_schedule(chromosome, self.jobs, self.num_machines)[1]
        return self.cache[key]


def initialize_population(jobs, population_size):
    base = [job_id for job_id, ops in enumerate(jobs) for _ in ops]
    population = []
    for _ in range(population_size):
        chrom = base.copy()
        random.shuffle(chrom)
        population.append(chrom)
    return population


def tournament_selection(population, makespans, k=3):
    idxs = random.sample(range(len(population)), min(k, len(population)))
    winner = min(idxs, key=lambda i: makespans[i])
    return population[winner]


def pox_crossover(parent1, parent2, num_jobs):
    if num_jobs < 2:
        return parent1.copy()
    subset_size = random.randint(1, num_jobs - 1)
    subset = set(random.sample(range(num_jobs), subset_size))

    child = [g if g in subset else None for g in parent1]
    rest = iter(g for g in parent2 if g not in subset)
    for i, g in enumerate(child):
        if g is None:
            child[i] = next(rest)
    return child


def mutation(chromosome, mutation_rate):
    chrom = chromosome.copy()
    if random.random() < mutation_rate:
        i, j = random.sample(range(len(chrom)), 2)
        gene = chrom.pop(i)
        chrom.insert(j, gene)
    return chrom


def local_search(chromosome, evaluator, iterations=20):
    best = chromosome.copy()
    best_ms = evaluator.makespan(best)
    n = len(best)
    if n < 2:
        return best

    for _ in range(iterations):
        cand = best.copy()
        if random.random() < 0.5:
            i, j = random.sample(range(n), 2)
            if cand[i] == cand[j]:
                continue
            gene = cand.pop(i)
            cand.insert(j, gene)
        else:
            i = random.randrange(n - 1)
            if cand[i] == cand[i + 1]:
                continue
            cand[i], cand[i + 1] = cand[i + 1], cand[i]

        ms = evaluator.makespan(cand)
        if ms <= best_ms:
            best, best_ms = cand, ms
    return best


def solve_memetic(
    problem,
    population_size=40,
    generations=100,
    mutation_rate=0.2,
    ls_rate=0.25,
    ls_iterations=20,
    seed=None,
):
    if seed is not None:
        random.seed(seed)

    start_time = time.perf_counter()

    jobs = normalize_jobs(problem)
    num_jobs = len(jobs)
    evaluator = Evaluator(jobs, count_machines(jobs))

    population = initialize_population(jobs, population_size)
    makespans = [evaluator.makespan(c) for c in population]

    best_idx = min(range(len(population)), key=lambda i: makespans[i])
    best_chrom = population[best_idx].copy()
    best_makespan = makespans[best_idx]
    history = []

    for _ in range(generations):
        new_population = [best_chrom.copy()]

        while len(new_population) < population_size:
            p1 = tournament_selection(population, makespans)
            p2 = tournament_selection(population, makespans)
            child = pox_crossover(p1, p2, num_jobs)
            child = mutation(child, mutation_rate)
            if random.random() < ls_rate:
                child = local_search(child, evaluator, ls_iterations)
            new_population.append(child)

        population = new_population
        makespans = [evaluator.makespan(c) for c in population]

        gen_best = min(range(len(population)), key=lambda i: makespans[i])
        if makespans[gen_best] < best_makespan:
            best_makespan = makespans[gen_best]
            best_chrom = population[gen_best].copy()
        history.append(best_makespan)

    runtime = time.perf_counter() - start_time
    schedule, makespan = decode_schedule(best_chrom, jobs, evaluator.num_machines)

    return {
        "schedule": schedule,
        "makespan": makespan,
        "runtime": runtime,
        "valid": validate_schedule(schedule, jobs),
        "history": history,
        "evaluations": evaluator.evaluations,
    }


FT06 = {
    "name": "ft06",
    "jobs": [
        [(2, 1), (0, 3), (1, 6), (3, 7), (5, 3), (4, 6)],
        [(1, 8), (2, 5), (4, 10), (5, 10), (0, 10), (3, 4)],
        [(2, 5), (3, 4), (5, 8), (0, 9), (1, 1), (4, 7)],
        [(1, 5), (0, 5), (2, 5), (3, 3), (4, 8), (5, 9)],
        [(2, 9), (1, 3), (4, 5), (5, 4), (0, 3), (3, 1)],
        [(1, 3), (3, 3), (5, 9), (0, 10), (4, 4), (2, 1)],
    ],
}

if __name__ == "__main__":
    results = []
    for seed in range(5):
        r = solve_memetic(FT06, population_size=40, generations=100, seed=seed)
        results.append(r)
        print(f"seed={seed}  makespan={r['makespan']}  valid={r['valid']}  "
              f"evals={r['evaluations']}  time={r['runtime']:.3f}s")
    best = min(r["makespan"] for r in results)
    avg = sum(r["makespan"] for r in results) / len(results)
    print(f"best={best}  avg={avg:.1f}  (optimum = 55)")