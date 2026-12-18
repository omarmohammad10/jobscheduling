# Job Shop Scheduling Problem Solver Using AI Algorithms

University Artificial Intelligence course project (**AI310 / CS361**) solving the **Classic Job Shop Scheduling Problem (JSSP)** using three AI algorithms:

1. **Backtracking Search with Branch and Bound** (Giffler-Thompson active-schedule branching + job/machine lower bounds). It stops at a **node limit** (default 50,000, hardware-independent); a time limit is optional. Status is `Optimal Proven` only when the whole search finished; otherwise `Node Limit Reached` / `Time Limit Reached` (valid but not proven) or `No Solution Found` (no schedule is returned).
2. **Genetic Algorithm (GA)** (operation-based representation, **tournament or roulette-wheel selection**, two-point order crossover, swap mutation, elitism)
3. **Memetic Algorithm (MA)** (GA + hill-climbing swap Local Search; same two selection methods)

**Heuristic (fitness) functions** for GA/MA, each usable separately and comparable with `Compare Heuristics`:
- `makespan` (H1): minimise the makespan.
- `flow_time` (H2): minimise `0.5 * makespan + 0.5 * average job completion time`.

**Primary Objective:** Minimize **Makespan**  
**Secondary Metric:** **Machine Utilization (%)** and **Average Utilization (%)**

## Project Structure

```text
Job Scheduling Project/
├── main.py
├── run_experiments.py
├── requirements.txt
├── README.md
├── core/
│   ├── problem.py
│   └── scheduler.py
├── algorithms/
│   ├── backtracking.py
│   ├── genetic.py
│   └── memetic.py
├── data/
│   └── instances.json
├── results/
│   ├── evaluation.py
│   └── visualization.py
└── GUI/
    ├── __init__.py
    └── gui.py
```

## Benchmark Dataset

Instances in `data/instances.json` are sourced directly from **OR-Library (`jobshop1.txt`)**:
- `ft06` (6x6, documented optimal = 55) — Fisher & Thompson (1963)
- `la01` (10x5, documented optimal = 666) — Lawrence (1984)
- `la02` (10x5, documented optimal = 655) — Lawrence (1984)
- `la05` (10x5, documented optimal = 593) — Lawrence (1984)
- `la16` (10x10, documented optimal = 945) — Lawrence (1984)
- `ft10` (10x10, documented optimal = 930) — Fisher & Thompson (1963)
- `abz5` (10x10, documented optimal = 1234) — Adams, Balas & Zawack (1988)

You can also add custom instances directly from the GUI (**Add Custom Instance**).
- Accepted formats per job line: `0 3 1 2 2 2` (machine duration pairs) or `0:3, 1:2, 2:2`. An OR-Library header line such as `6 6` is detected and skipped.
- A custom instance can **not** overwrite a benchmark instance (choose another name).

**Comparison with the optimal makespan:** the published optimum is used only for reporting (Gap %, reference line in plots) and is never given to the solvers. It is applied only when the instance *data* is identical to a benchmark (matched by a data fingerprint, not by name). For other instances the reference is the optimum proven by Backtracking, or `N/A` if nothing was proven.

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Launch the Tkinter GUI:
   ```bash
   python main.py
   ```

3. Optional CLI comparison mode:
   ```bash
   python main.py --list-instances
   python main.py --cli --instance ft06
   python main.py --cli --instance la16 --node-limit 20000
   python main.py --cli --instance la02 --selection roulette --heuristic flow_time
   python main.py --cli --instance la02 --compare-heuristics
   python main.py --cli --instance la02 --runs 5          # several seeds for GA/MA
   ```
   Options: `--node-limit`, `--time-limit`, `--generations`, `--pop-size`, `--selection {tournament,roulette}`, `--heuristic {makespan,flow_time}`, `--compare-heuristics`, `--runs`.


4. Run automated GA/MA experiments and export CSV files:
   ```bash
   python run_experiments.py
   ```
   By default this varies **one factor at a time** while the others stay at the baseline
   (tournament, order crossover, swap mutation, elitist survivors, population 40, elitism 2, local search 20):
   - `selection`: tournament, roulette
   - `crossover`: order, job_based
   - `mutation`: swap, insertion
   - `survivor`: elitist, generational
   - `population`: 20, 40, 80
   - `elitism`: 0, 2, 5
   - `local_search`: 0, 10, 20, 40 iterations (MA only; 0 = no local search)

   It runs GA and MA on `ft06 la01 la16` with seeds `0..4` and 100 generations (about 3 minutes),
   and writes `experiment_results/experiment_results.csv` (one row per run) and
   `experiment_results/experiment_summary.csv` (best, mean, std, worst makespan, mean gap % and mean runtime,
   with every setting in its own column). Identical configurations are run only once.

   Useful options:
   ```bash
   python run_experiments.py --factors crossover mutation        # only some factors
   python run_experiments.py --instances ft06 --seeds 0 1 --generations 10   # quick test
   python run_experiments.py --full-factorial --instances ft06    # every combination (slow)
   ```
   `experiment_results/RESULTS.md` holds the tables from the run included with the project.
