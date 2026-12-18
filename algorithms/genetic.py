import random
import time
from typing import Any, Dict, List, Optional, Tuple

from core.problem import JobShopProblem
from core.scheduler import (
    HEURISTIC_FUNCTIONS,
    build_algorithm_result,
    decode_schedule,
    evaluate_heuristic,
)

SELECTION_METHODS = {
    "tournament": "Tournament Selection",
    "roulette": "Roulette Wheel Selection",
}
CROSSOVER_METHODS = {
    "order": "Order-Based Crossover",
    "job_based": "Job-Based Crossover",
}
MUTATION_METHODS = {
    "swap": "Swap Mutation",
    "insertion": "Insertion Mutation",
}
SURVIVOR_METHODS = {
    "elitist": "Elitist Replacement",
    "generational": "Generational Replacement",
}


def create_base_chromosome(problem: JobShopProblem) -> List[int]:
    """Create a valid operation-based chromosome template for JSSP."""
    chromosome: List[int] = []
    for job_id, job in enumerate(problem.jobs):
        chromosome.extend([job_id] * len(job))
    return chromosome


def initialize_population(
    problem: JobShopProblem,
    population_size: int,
    rng: random.Random,
) -> List[List[int]]:
    """Generate an initial random population of valid chromosomes."""
    base = create_base_chromosome(problem)
    population: List[List[int]] = []
    for _ in range(population_size):
        individual = base.copy()
        rng.shuffle(individual)
        population.append(individual)
    return population


def evaluate_chromosome(
    chromosome: List[int],
    problem: JobShopProblem,
    heuristic: str = "makespan",
) -> Tuple[int, float, float]:
    """Decode chromosome and return (makespan, objective_cost, fitness)."""
    schedule = decode_schedule(chromosome, problem)
    return evaluate_heuristic(schedule, problem, heuristic_name=heuristic)


def tournament_selection(
    population: List[List[int]],
    fitness_values: List[float],
    rng: random.Random,
    tournament_size: int = 3,
) -> List[int]:
    """Select one parent chromosome using tournament selection (highest fitness wins)."""
    k = min(tournament_size, len(population))
    indices = rng.sample(range(len(population)), k)
    best_idx = max(indices, key=lambda idx: fitness_values[idx])
    return population[best_idx]


def roulette_wheel_selection(
    population: List[List[int]],
    fitness_values: List[float],
    rng: random.Random,
) -> List[int]:
    """Select one parent chromosome using scaled fitness-proportionate roulette wheel selection."""
    min_fit = min(fitness_values)
    max_fit = max(fitness_values)
    spread = max_fit - min_fit
    # Linear fitness scaling preserves selection pressure when raw 1/(1+cost) values are close
    weights = [(fit - min_fit) + 0.1 * spread + 1e-12 for fit in fitness_values]
    total_weight = sum(weights)
    if total_weight <= 0:
        return rng.choice(population)

    pick = rng.uniform(0.0, total_weight)
    cumulative = 0.0
    for idx, weight in enumerate(weights):
        cumulative += weight
        if cumulative >= pick:
            return population[idx]
    return population[-1]


def select_parent(
    population: List[List[int]],
    fitness_values: List[float],
    rng: random.Random,
    selection_method: str = "tournament",
    tournament_size: int = 3,
) -> List[int]:
    """Dispatch parent selection to Tournament or Roulette Wheel selection."""
    if selection_method == "tournament":
        return tournament_selection(population, fitness_values, rng, tournament_size)
    if selection_method == "roulette":
        return roulette_wheel_selection(population, fitness_values, rng)
    raise ValueError(f"Unknown selection method: '{selection_method}'.")


def order_crossover(
    parent1: List[int],
    parent2: List[int],
    rng: random.Random,
) -> List[int]:
    """
    Two-point crossover tailored for operation-based JSSP chromosomes.
    Preserves exact job repetition counts so offspring stay valid.
    """
    size = len(parent1)
    if size < 2:
        return parent1.copy()

    start, end = sorted(rng.sample(range(size), 2))
    child: List[Optional[int]] = [None] * size
    child[start : end + 1] = parent1[start : end + 1]

    remaining_counts: Dict[int, int] = {}
    for job_id in parent1:
        remaining_counts[job_id] = remaining_counts.get(job_id, 0) + 1
    for job_id in child[start : end + 1]:
        if job_id is not None:
            remaining_counts[job_id] -= 1

    p2_idx = 0
    for idx in range(size):
        if child[idx] is None:
            while p2_idx < size:
                candidate_job = parent2[p2_idx]
                p2_idx += 1
                if remaining_counts[candidate_job] > 0:
                    child[idx] = candidate_job
                    remaining_counts[candidate_job] -= 1
                    break

    return [int(gene) for gene in child]


def swap_mutation(
    chromosome: List[int],
    mutation_rate: float,
    rng: random.Random,
) -> List[int]:
    """Swap two positions in the chromosome with probability mutation_rate."""
    mutated = chromosome.copy()
    if len(mutated) >= 2 and rng.random() < mutation_rate:
        i, j = rng.sample(range(len(mutated)), 2)
        mutated[i], mutated[j] = mutated[j], mutated[i]
    return mutated



def job_based_crossover(
    parent1: List[int], parent2: List[int], rng: random.Random
) -> List[int]:
    """Copy selected job positions from parent1 and fill remaining slots from parent2."""
    if len(parent1) < 2:
        return parent1.copy()
    jobs = list(set(parent1))
    selected_jobs = set(rng.sample(jobs, max(1, len(jobs) // 2)))
    child: List[Optional[int]] = [
        gene if gene in selected_jobs else None for gene in parent1
    ]
    remaining: Dict[int, int] = {}
    for gene in parent1:
        remaining[gene] = remaining.get(gene, 0) + 1
    for gene in child:
        if gene is not None:
            remaining[gene] -= 1
    p2_index = 0
    for index, gene in enumerate(child):
        if gene is None:
            while p2_index < len(parent2) and remaining[parent2[p2_index]] <= 0:
                p2_index += 1
            if p2_index < len(parent2):
                chosen = parent2[p2_index]
                child[index] = chosen
                remaining[chosen] -= 1
                p2_index += 1
    return [int(gene) for gene in child]


def apply_crossover(parent1: List[int], parent2: List[int], rng: random.Random, method: str) -> List[int]:
    if method == "order":
        return order_crossover(parent1, parent2, rng)
    if method == "job_based":
        return job_based_crossover(parent1, parent2, rng)
    raise ValueError(f"Unknown crossover method: '{method}'.")


def insertion_mutation(chromosome: List[int], mutation_rate: float, rng: random.Random) -> List[int]:
    """Remove one gene and insert it at another position with given probability."""
    mutated = chromosome.copy()
    if len(mutated) >= 2 and rng.random() < mutation_rate:
        source, target = rng.sample(range(len(mutated)), 2)
        gene = mutated.pop(source)
        mutated.insert(target, gene)
    return mutated


def apply_mutation(chromosome: List[int], mutation_rate: float, rng: random.Random, method: str) -> List[int]:
    if method == "swap":
        return swap_mutation(chromosome, mutation_rate, rng)
    if method == "insertion":
        return insertion_mutation(chromosome, mutation_rate, rng)
    raise ValueError(f"Unknown mutation method: '{method}'.")

def solve_genetic(
    problem: JobShopProblem,
    population_size: int = 40,
    generations: int = 100,
    mutation_rate: float = 0.15,
    crossover_rate: float = 0.85,
    elitism_count: int = 2,
    tournament_size: int = 3,
    selection_method: str = "tournament",
    crossover_method: str = "order",
    mutation_method: str = "swap",
    survivor_method: str = "elitist",
    heuristic: str = "makespan",
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Solve a Classic JSSP instance using a Genetic Algorithm."""
    if population_size < 2:
        raise ValueError("population_size must be at least 2.")
    if generations < 1:
        raise ValueError("generations must be at least 1.")
    if selection_method not in SELECTION_METHODS:
        raise ValueError(f"Unsupported selection_method '{selection_method}'.")
    if crossover_method not in CROSSOVER_METHODS:
        raise ValueError(f"Unsupported crossover_method '{crossover_method}'.")
    if mutation_method not in MUTATION_METHODS:
        raise ValueError(f"Unsupported mutation_method '{mutation_method}'.")
    if survivor_method not in SURVIVOR_METHODS:
        raise ValueError(f"Unsupported survivor_method '{survivor_method}'.")
    if elitism_count < 0 or elitism_count >= population_size:
        raise ValueError("elitism_count must be between 0 and population_size - 1.")
    if tournament_size < 1 or tournament_size > population_size:
        raise ValueError("tournament_size must be between 1 and population_size.")
    if heuristic not in HEURISTIC_FUNCTIONS:
        raise ValueError(f"Unsupported heuristic '{heuristic}'.")

    start_time = time.perf_counter()
    rng = random.Random(seed)

    population = initialize_population(problem, population_size, rng)
    evals = [evaluate_chromosome(ind, problem, heuristic) for ind in population]
    makespans = [e[0] for e in evals]
    costs = [e[1] for e in evals]
    fitness_values = [e[2] for e in evals]

    best_idx = max(range(len(population)), key=lambda idx: fitness_values[idx])
    best_chromosome = population[best_idx].copy()
    best_makespan = makespans[best_idx]
    best_cost = costs[best_idx]
    best_fitness = fitness_values[best_idx]

    evolution_history: List[Dict[str, Any]] = [
        {
            "generation": 0,
            "avg_makespan": sum(makespans) / len(makespans),
            "avg_fitness": sum(fitness_values) / len(fitness_values),
            "best_makespan": best_makespan,
            "best_cost": best_cost,
            "best_fitness": best_fitness,
        }
    ]

    elite_k = min(elitism_count, population_size - 1) if survivor_method == "elitist" else 0

    for gen in range(1, generations + 1):
        ranked_indices = sorted(
            range(len(population)), key=lambda idx: fitness_values[idx], reverse=True
        )
        new_population = [population[idx].copy() for idx in ranked_indices[:elite_k]]

        while len(new_population) < population_size:
            parent1 = select_parent(population, fitness_values, rng, selection_method, tournament_size)
            parent2 = select_parent(population, fitness_values, rng, selection_method, tournament_size)

            if rng.random() < crossover_rate:
                child = apply_crossover(parent1, parent2, rng, crossover_method)
            else:
                child = parent1.copy()

            child = apply_mutation(child, mutation_rate, rng, mutation_method)
            new_population.append(child)

        population = new_population
        evals = [evaluate_chromosome(ind, problem, heuristic) for ind in population]
        makespans = [e[0] for e in evals]
        costs = [e[1] for e in evals]
        fitness_values = [e[2] for e in evals]

        gen_best_idx = max(range(len(population)), key=lambda idx: fitness_values[idx])
        if fitness_values[gen_best_idx] > best_fitness:
            best_fitness = fitness_values[gen_best_idx]
            best_cost = costs[gen_best_idx]
            best_makespan = makespans[gen_best_idx]
            best_chromosome = population[gen_best_idx].copy()

        evolution_history.append({
            "generation": gen,
            "avg_makespan": sum(makespans) / len(makespans),
            "avg_fitness": sum(fitness_values) / len(fitness_values),
            "best_makespan": best_makespan,
            "best_cost": best_cost,
            "best_fitness": best_fitness,
        })

    elapsed = time.perf_counter() - start_time
    best_schedule = decode_schedule(best_chromosome, problem)

    return build_algorithm_result(
        algorithm="Genetic Algorithm",
        problem=problem,
        status="Feasible Solution Found",
        schedule=best_schedule,
        execution_time=elapsed,
        is_optimal_proven=False,
        fitness=best_fitness,
        evolution_history=evolution_history,
        details={
            "population_size": population_size,
            "generations": generations,
            "mutation_rate": mutation_rate,
            "crossover_rate": crossover_rate,
            "elitism_count": elite_k,
            "tournament_size": tournament_size,
            "selection_method": selection_method,
            "crossover_method": crossover_method,
            "mutation_method": mutation_method,
            "survivor_method": survivor_method,
            "heuristic": heuristic,
            "objective_cost": round(best_cost, 3),
            "seed": seed,
        },
    )
