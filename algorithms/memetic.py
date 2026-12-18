import random
import time
from typing import Any, Dict, List, Optional, Tuple

from algorithms.genetic import (
    SELECTION_METHODS,
    evaluate_chromosome,
    initialize_population,
    order_crossover,
    select_parent,
    swap_mutation,
    apply_crossover,
    apply_mutation,
    CROSSOVER_METHODS,
    MUTATION_METHODS,
    SURVIVOR_METHODS,
)
from core.problem import JobShopProblem
from core.scheduler import HEURISTIC_FUNCTIONS, build_algorithm_result, decode_schedule


def local_search(
    chromosome: List[int],
    problem: JobShopProblem,
    iterations: int,
    rng: random.Random,
    heuristic: str = "makespan",
) -> Tuple[List[int], int, float, float]:
    """
    Hill-climbing local search over swap neighbors of distinct job IDs.
    Accepts any neighbor move that strictly improves the selected heuristic fitness.
    """
    current = chromosome.copy()
    cur_ms, cur_cost, cur_fit = evaluate_chromosome(current, problem, heuristic)
    n = len(current)
    if n < 2 or iterations <= 0:
        return current, cur_ms, cur_cost, cur_fit

    for _ in range(iterations):
        i, j = rng.sample(range(n), 2)
        if current[i] == current[j]:
            continue

        candidate = current.copy()
        candidate[i], candidate[j] = candidate[j], candidate[i]
        cand_ms, cand_cost, cand_fit = evaluate_chromosome(candidate, problem, heuristic)

        if cand_fit > cur_fit:
            current = candidate
            cur_ms, cur_cost, cur_fit = cand_ms, cand_cost, cand_fit

    return current, cur_ms, cur_cost, cur_fit


def solve_memetic(
    problem: JobShopProblem,
    population_size: int = 40,
    generations: int = 100,
    mutation_rate: float = 0.15,
    crossover_rate: float = 0.85,
    local_search_iterations: int = 20,
    local_search_rate: float = 0.3,
    elitism_count: int = 2,
    tournament_size: int = 3,
    selection_method: str = "tournament",
    crossover_method: str = "order",
    mutation_method: str = "swap",
    survivor_method: str = "elitist",
    heuristic: str = "makespan",
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Solve a Classic JSSP instance using a Memetic Algorithm.
    Combines Genetic Algorithm global search with hill-climbing local search.
    """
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

    # Record raw generation 0 before applying local search so evolution starts cleanly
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

            # Local Search step (Memetic refinement): improve selected offspring before insertion
            if rng.random() < local_search_rate:
                child, _, _, _ = local_search(
                    child, problem, local_search_iterations, rng, heuristic
                )

            new_population.append(child)

        population = new_population
        evals = [evaluate_chromosome(ind, problem, heuristic) for ind in population]
        makespans = [e[0] for e in evals]
        costs = [e[1] for e in evals]
        fitness_values = [e[2] for e in evals]

        # Refine the generation's best individual with local search
        gen_best_idx = max(range(len(population)), key=lambda idx: fitness_values[idx])
        ref_chrom, ref_ms, ref_cost, ref_fit = local_search(
            population[gen_best_idx], problem, local_search_iterations, rng, heuristic
        )
        if ref_fit > fitness_values[gen_best_idx]:
            population[gen_best_idx] = ref_chrom
            makespans[gen_best_idx] = ref_ms
            costs[gen_best_idx] = ref_cost
            fitness_values[gen_best_idx] = ref_fit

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
        algorithm="Memetic Algorithm",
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
            "local_search_iterations": local_search_iterations,
            "local_search_rate": local_search_rate,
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
