import random
import time
from scheduler import decode_schedule, calculate_makespan

def initialize_population(problem, population_size):
    jobs = problem["jobs"]
    base_chromosome = []
    for job_id, operations in jobs.items():
        for _ in operations:
            base_chromosome.append(job_id)
    population = []
    for _ in range(population_size):
        chromosome = base_chromosome.copy()
        random.shuffle(chromosome)
        population.append(chromosome)
    return population

def fitness(chromosome, problem):
    schedule = decode_schedule(chromosome, problem)
    makespan = calculate_makespan(schedule)
    return 1 / (1 + makespan)

def selection(population, problem):
    candidates = random.sample(population, 3)
    winner = max(
        candidates,
        key=lambda chromosome: fitness(chromosome, problem)
    )
    return winner

def crossover(parent1, parent2):
    size = len(parent1)
    start, end = sorted(
        random.sample(range(size), 2)
    )
    child = [None] * size
    child[start:end + 1] = parent1[start:end + 1]
    remaining = {}
    for job in parent1:
        remaining[job] = remaining.get(job, 0) + 1
    for job in child:
        if job is not None:
            remaining[job] -= 1
    for job in parent2:
        if remaining[job] > 0:
            index = child.index(None)
            child[index] = job
            remaining[job] -= 1
    return child

def mutation(chromosome, mutation_rate=0.15):
    chromosome = chromosome.copy()
    if random.random() < mutation_rate:
        i, j = random.sample(
            range(len(chromosome)), 2
        )
        chromosome[i], chromosome[j] = (
            chromosome[j],
            chromosome[i]
        )
    return chromosome

def get_best(population, problem):
    return min(
        population,
        key=lambda chromosome: calculate_makespan(
            decode_schedule(chromosome, problem)
        )
    )


def solve_genetic(
    problem,
    population_size=30,
    generations=100,
    mutation_rate=0.15
):

    start_time = time.perf_counter()
    population = initialize_population(
        problem,
        population_size
    )
    best_chromosome = get_best(population, problem)
    best_schedule = decode_schedule(
        best_chromosome,
        problem
    )

    best_makespan = calculate_makespan(best_schedule)
    history = []
    for generation in range(generations):
        new_population = []
        new_population.append(best_chromosome.copy())
      
        while len(new_population) < population_size:
            parent1 = selection(population, problem)
            parent2 = selection(population, problem)

            child = crossover(parent1, parent2)
            child = mutation(child, mutation_rate)

            new_population.append(child)

        population = new_population

        current_best = get_best(population, problem)

        current_schedule = decode_schedule(
            current_best,
            problem
        )

        current_makespan = calculate_makespan(
            current_schedule
        )

        if current_makespan < best_makespan:
            best_chromosome = current_best.copy()
            best_schedule = current_schedule
            best_makespan = current_makespan
        history.append(best_makespan)
    runtime = time.perf_counter() - start_time

    return {
        "schedule": best_schedule,
        "makespan": best_makespan,
        "runtime": runtime,
        "valid": True,
        "history": history
    }
  
