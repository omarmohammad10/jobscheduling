from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from algorithms.genetic import (
    SELECTION_METHODS, CROSSOVER_METHODS, MUTATION_METHODS, SURVIVOR_METHODS
)
from core.problem import (
    DEFAULT_DATA_FILE,
    USER_SOURCES,
    JobShopProblem,
    get_instance_by_name,
    get_instance_names,
    parse_jobs_text,
    save_instance,
    unused_machines,
    validate_problem,
)
from core.scheduler import HEURISTIC_FUNCTIONS
from results.evaluation import (
    get_reference_optimal,
    compare_algorithms,
    compare_heuristics,
    format_comparison_table,
    run_backtracking,
    run_genetic,
    run_memetic,
    save_evaluation_results,
)
from results.visualization import (
    create_comparison_figure,
    create_evolution_figure,
    create_gantt_figure,
)


class JSSPSolverApp:
    """Tkinter GUI for the Classic Job Shop Scheduling Problem Solver."""

    ALGORITHMS = [
        "Backtracking",
        "Genetic Algorithm",
        "Memetic Algorithm",
        "Compare All",
        "Compare Heuristics (GA & MA)",
    ]

    def __init__(self, root: tk.Tk, data_file: Path = DEFAULT_DATA_FILE) -> None:
        self.root = root
        self.data_file = Path(data_file)
        self.root.title("Job Shop Scheduling Problem Solver (AI310 / CS361)")
        self.root.geometry("1240x800")
        self.root.minsize(1040, 680)

        self.current_problem: Optional[JobShopProblem] = None
        self.last_results: List[Dict[str, Any]] = []
        self.last_evaluation: Optional[Dict[str, Any]] = None
        self.is_running = False
        self._result_queue: queue.Queue = queue.Queue()

        self._init_variables()
        self._build_layout()
        self._refresh_instance_list()
        self._on_algorithm_change()

    def _init_variables(self) -> None:
        self.instance_var = tk.StringVar()
        self.instance_info_var = tk.StringVar(value="No instance loaded")
        self.algorithm_var = tk.StringVar(value="Compare All")
        self.status_var = tk.StringVar(value="Ready")

        # Backtracking parameters (node_limit primary, time_limit optional)
        self.bt_nodes_var = tk.StringVar(value="50000")
        self.bt_time_var = tk.StringVar(value="")

        # Genetic Algorithm parameters
        self.ga_pop_var = tk.StringVar(value="40")
        self.ga_gen_var = tk.StringVar(value="100")
        self.ga_mut_var = tk.StringVar(value="0.15")
        self.ga_cross_var = tk.StringVar(value="0.85")
        self.ga_sel_var = tk.StringVar(value="tournament")
        self.ga_tour_var = tk.StringVar(value="3")
        self.ga_cross_method_var = tk.StringVar(value="order")
        self.ga_mut_method_var = tk.StringVar(value="swap")
        self.ga_survivor_var = tk.StringVar(value="elitist")
        self.ga_elite_var = tk.StringVar(value="2")
        self.ga_heur_var = tk.StringVar(value="makespan")
        self.ga_seed_var = tk.StringVar(value="")

        # Memetic Algorithm parameters
        self.ma_pop_var = tk.StringVar(value="40")
        self.ma_gen_var = tk.StringVar(value="100")
        self.ma_mut_var = tk.StringVar(value="0.15")
        self.ma_cross_var = tk.StringVar(value="0.85")
        self.ma_ls_iter_var = tk.StringVar(value="20")
        self.ma_ls_rate_var = tk.StringVar(value="0.3")
        self.ma_sel_var = tk.StringVar(value="tournament")
        self.ma_tour_var = tk.StringVar(value="3")
        self.ma_cross_method_var = tk.StringVar(value="order")
        self.ma_mut_method_var = tk.StringVar(value="swap")
        self.ma_survivor_var = tk.StringVar(value="elitist")
        self.ma_elite_var = tk.StringVar(value="2")
        self.ma_heur_var = tk.StringVar(value="makespan")
        self.ma_seed_var = tk.StringVar(value="")

        # Gantt selector when multiple schedules are returned
        self.gantt_alg_var = tk.StringVar(value="")

    def _build_layout(self) -> None:
        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        left_frame = ttk.Frame(main_pane, width=360)
        left_frame.pack_propagate(False)
        main_pane.add(left_frame, weight=0)

        self._build_controls_panel(left_frame)

        right_frame = ttk.Frame(main_pane)
        main_pane.add(right_frame, weight=1)

        self._build_display_panel(right_frame)

    def _build_controls_panel(self, parent: ttk.Frame) -> None:
        # 1. Dataset Instance section
        inst_box = ttk.LabelFrame(parent, text="1. Problem Instance", padding=8)
        inst_box.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(inst_box, text="Select Instance:").pack(anchor=tk.W)
        self.instance_combo = ttk.Combobox(
            inst_box,
            textvariable=self.instance_var,
            state="readonly",
        )
        self.instance_combo.pack(fill=tk.X, pady=4)
        self.instance_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_instance_select())

        ttk.Label(
            inst_box,
            textvariable=self.instance_info_var,
            wraplength=320,
            foreground="#333333",
        ).pack(anchor=tk.W, pady=(2, 6))

        btn_row = ttk.Frame(inst_box)
        btn_row.pack(fill=tk.X)
        ttk.Button(
            btn_row,
            text="Add Custom Instance",
            command=self._open_add_instance_dialog,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # 2. Algorithm selection section
        alg_box = ttk.LabelFrame(parent, text="2. Algorithm / Mode Selection", padding=8)
        alg_box.pack(fill=tk.X, pady=(0, 8))

        for alg in self.ALGORITHMS:
            ttk.Radiobutton(
                alg_box,
                text=alg,
                value=alg,
                variable=self.algorithm_var,
                command=self._on_algorithm_change,
            ).pack(anchor=tk.W, pady=1)

        # 3. Parameters section (scrollable frame)
        params_outer = ttk.LabelFrame(parent, text="3. Parameters", padding=6)
        params_outer.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        canvas = tk.Canvas(params_outer, highlightthickness=0)
        scrollbar = ttk.Scrollbar(params_outer, orient=tk.VERTICAL, command=canvas.yview)
        self.params_frame = ttk.Frame(canvas)
        params_window = canvas.create_window(
            (0, 0), window=self.params_frame, anchor=tk.NW
        )

        def update_params_scrollregion(_event=None):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def resize_params_frame(event):
            canvas.itemconfigure(params_window, width=event.width)

        self.params_frame.bind("<Configure>", update_params_scrollregion)
        canvas.bind("<Configure>", resize_params_frame)
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        def scroll_params(event):
            if getattr(event, "delta", 0):
                canvas.yview_scroll(int(-event.delta / 120), "units")
            elif getattr(event, "num", None) == 4:
                canvas.yview_scroll(-1, "units")
            elif getattr(event, "num", None) == 5:
                canvas.yview_scroll(1, "units")

        def scroll_params_when_over_panel(event):
            x1 = params_outer.winfo_rootx()
            y1 = params_outer.winfo_rooty()
            x2 = x1 + params_outer.winfo_width()
            y2 = y1 + params_outer.winfo_height()
            if x1 <= event.x_root <= x2 and y1 <= event.y_root <= y2:
                scroll_params(event)

        canvas.bind_all("<MouseWheel>", scroll_params_when_over_panel)
        canvas.bind_all("<Button-4>", scroll_params_when_over_panel)
        canvas.bind_all("<Button-5>", scroll_params_when_over_panel)

        self.bt_frame = self._create_param_group(
            self.params_frame,
            "Backtracking (Branch & Bound)",
            [
                ("Node Limit (primary):", self.bt_nodes_var, None),
                ("Time Limit (sec, opt):", self.bt_time_var, None),
            ],
        )
        self.ga_frame = self._create_param_group(
            self.params_frame,
            "Genetic Algorithm",
            [
                ("Population Size:", self.ga_pop_var, None),
                ("Generations:", self.ga_gen_var, None),
                ("Mutation Rate (0-1):", self.ga_mut_var, None),
                ("Crossover Rate (0-1):", self.ga_cross_var, None),
                ("Selection Method:", self.ga_sel_var, list(SELECTION_METHODS.keys())),
                ("Tournament Size:", self.ga_tour_var, None),
                ("Crossover Method:", self.ga_cross_method_var, list(CROSSOVER_METHODS.keys())),
                ("Mutation Method:", self.ga_mut_method_var, list(MUTATION_METHODS.keys())),
                ("Survivor Selection:", self.ga_survivor_var, list(SURVIVOR_METHODS.keys())),
                ("Elitism Count:", self.ga_elite_var, None),
                ("Heuristic (Fitness):", self.ga_heur_var, list(HEURISTIC_FUNCTIONS.keys())),
                ("Random Seed (opt):", self.ga_seed_var, None),
            ],
        )
        self.ma_frame = self._create_param_group(
            self.params_frame,
            "Memetic Algorithm",
            [
                ("Population Size:", self.ma_pop_var, None),
                ("Generations:", self.ma_gen_var, None),
                ("Mutation Rate (0-1):", self.ma_mut_var, None),
                ("Crossover Rate (0-1):", self.ma_cross_var, None),
                ("Local Search Iters:", self.ma_ls_iter_var, None),
                ("Local Search Rate (0-1):", self.ma_ls_rate_var, None),
                ("Selection Method:", self.ma_sel_var, list(SELECTION_METHODS.keys())),
                ("Tournament Size:", self.ma_tour_var, None),
                ("Crossover Method:", self.ma_cross_method_var, list(CROSSOVER_METHODS.keys())),
                ("Mutation Method:", self.ma_mut_method_var, list(MUTATION_METHODS.keys())),
                ("Survivor Selection:", self.ma_survivor_var, list(SURVIVOR_METHODS.keys())),
                ("Elitism Count:", self.ma_elite_var, None),
                ("Heuristic (Fitness):", self.ma_heur_var, list(HEURISTIC_FUNCTIONS.keys())),
                ("Random Seed (opt):", self.ma_seed_var, None),
            ],
        )

        # 4. Run & Export controls
        action_frame = ttk.Frame(parent)
        action_frame.pack(fill=tk.X)

        self.run_button = ttk.Button(
            action_frame,
            text="Run Solver",
            command=self._on_run_clicked,
        )
        self.run_button.pack(fill=tk.X, pady=(0, 4))

        self.export_button = ttk.Button(
            action_frame,
            text="Save Comparison Results (JSON / CSV)",
            command=self._on_export_clicked,
            state=tk.DISABLED,
        )
        self.export_button.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(
            action_frame,
            textvariable=self.status_var,
            foreground="#0055aa",
            wraplength=330,
        ).pack(anchor=tk.W)

    def _create_param_group(
        self,
        parent: ttk.Frame,
        title: str,
        fields: List[tuple],
    ) -> ttk.LabelFrame:
        box = ttk.LabelFrame(parent, text=title, padding=6)
        box.pack(fill=tk.X, pady=(0, 6))
        for row_idx, (label_text, var, choices) in enumerate(fields):
            ttk.Label(box, text=label_text).grid(row=row_idx, column=0, sticky=tk.W, pady=2)
            if choices is not None:
                widget = ttk.Combobox(
                    box,
                    textvariable=var,
                    values=choices,
                    state="readonly",
                    width=13,
                )
            else:
                widget = ttk.Entry(box, textvariable=var, width=15)
            widget.grid(row=row_idx, column=1, sticky=tk.E, padx=(8, 0), pady=2)
        box.columnconfigure(0, weight=1)
        return box

    def _build_display_panel(self, parent: ttk.Frame) -> None:
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # Tab 1: Results summary
        self.summary_tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(self.summary_tab, text="Results Summary")

        self.summary_text = tk.Text(
            self.summary_tab,
            wrap=tk.WORD,
            font=("Consolas", 10),
            state=tk.DISABLED,
        )
        summary_scroll = ttk.Scrollbar(
            self.summary_tab, orient=tk.VERTICAL, command=self.summary_text.yview
        )
        self.summary_text.configure(yscrollcommand=summary_scroll.set)
        self.summary_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        summary_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Tab 2: Gantt Chart
        self.gantt_tab = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(self.gantt_tab, text="Gantt Chart")

        gantt_top = ttk.Frame(self.gantt_tab)
        gantt_top.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(gantt_top, text="Displayed Schedule:").pack(side=tk.LEFT)
        self.gantt_selector = ttk.Combobox(
            gantt_top,
            textvariable=self.gantt_alg_var,
            state="readonly",
            width=38,
        )
        self.gantt_selector.pack(side=tk.LEFT, padx=8)
        self.gantt_selector.bind("<<ComboboxSelected>>", lambda _e: self._render_selected_gantt())

        self.gantt_plot_frame = ttk.Frame(self.gantt_tab)
        self.gantt_plot_frame.pack(fill=tk.BOTH, expand=True)

        # Tab 3: Evolution Plots
        self.evolution_tab = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(self.evolution_tab, text="Evolution Plot")
        self.evolution_plot_frame = ttk.Frame(self.evolution_tab)
        self.evolution_plot_frame.pack(fill=tk.BOTH, expand=True)

        # Tab 4: Comparison Plots
        self.comparison_tab = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(self.comparison_tab, text="Comparison Plots")
        self.comparison_plot_frame = ttk.Frame(self.comparison_tab)
        self.comparison_plot_frame.pack(fill=tk.BOTH, expand=True)

    def _refresh_instance_list(self, select_name: Optional[str] = None) -> None:
        try:
            names = get_instance_names(self.data_file)
        except Exception as exc:
            messagebox.showerror("Dataset Error", str(exc))
            return

        self.instance_combo["values"] = names
        if select_name and select_name in names:
            self.instance_var.set(select_name)
        elif names:
            self.instance_var.set(names[0])
        self._on_instance_select()

    def _on_instance_select(self) -> None:
        name = self.instance_var.get()
        if not name:
            return
        try:
            problem = get_instance_by_name(name, self.data_file)
        except Exception as exc:
            messagebox.showerror("Instance Load Error", str(exc))
            return

        self.current_problem = problem
        unused = unused_machines(problem)
        warning = (
            f"\nWarning: machine(s) {unused} are never used (machine IDs must start at 0)."
            if unused else ""
        )
        self.instance_info_var.set(
            f"Jobs: {problem.num_jobs} | Machines: {problem.num_machines} | "
            f"Operations: {problem.total_operations}\n"
            f"Source: {problem.source}{warning}"
        )

    def _on_algorithm_change(self) -> None:
        choice = self.algorithm_var.get()
        self.bt_frame.pack_forget()
        self.ga_frame.pack_forget()
        self.ma_frame.pack_forget()

        if choice == "Backtracking":
            self.bt_frame.pack(fill=tk.X, pady=(0, 6))
        elif choice == "Genetic Algorithm":
            self.ga_frame.pack(fill=tk.X, pady=(0, 6))
        elif choice == "Memetic Algorithm":
            self.ma_frame.pack(fill=tk.X, pady=(0, 6))
        elif choice == "Compare Heuristics (GA & MA)":
            self.ga_frame.pack(fill=tk.X, pady=(0, 6))
            self.ma_frame.pack(fill=tk.X, pady=(0, 6))
        else:
            self.bt_frame.pack(fill=tk.X, pady=(0, 6))
            self.ga_frame.pack(fill=tk.X, pady=(0, 6))
            self.ma_frame.pack(fill=tk.X, pady=(0, 6))

    def _parse_optional_int(self, raw: str, name: str, minimum: int = 1) -> Optional[int]:
        text = raw.strip()
        if not text:
            return None
        val = int(text)
        if val < minimum:
            raise ValueError(f"{name} must be >= {minimum}.")
        return val

    def _parse_optional_float(self, raw: str, name: str, minimum: float = 0.0) -> Optional[float]:
        text = raw.strip()
        if not text:
            return None
        val = float(text)
        if val <= minimum:
            raise ValueError(f"{name} must be > {minimum}.")
        return val

    def _parse_rate(self, raw: str, name: str) -> float:
        val = float(raw.strip())
        if val < 0.0 or val > 1.0:
            raise ValueError(f"{name} must be between 0.0 and 1.0.")
        return val

    def _collect_parameters(self, choice: str) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        if choice in ("Backtracking", "Compare All"):
            node_limit = self._parse_optional_int(self.bt_nodes_var.get(), "Node Limit", 1)
            time_limit = self._parse_optional_float(self.bt_time_var.get(), "Time Limit", 0.0)
            if node_limit is None and time_limit is None:
                node_limit = 50000
            params["bt"] = {
                "node_limit": node_limit,
                "time_limit": time_limit,
            }
        if choice in ("Genetic Algorithm", "Compare All", "Compare Heuristics (GA & MA)"):
            pop = int(self.ga_pop_var.get().strip())
            gen = int(self.ga_gen_var.get().strip())
            if pop < 2 or gen < 1:
                raise ValueError("GA Population Size must be >= 2 and Generations >= 1.")
            ga_elite = int(self.ga_elite_var.get().strip())
            if ga_elite < 0 or ga_elite >= pop:
                raise ValueError("GA Elitism Count must be >= 0 and smaller than Population Size.")
            ga_tour = int(self.ga_tour_var.get().strip())
            if ga_tour < 1 or ga_tour > pop:
                raise ValueError("GA Tournament Size must be between 1 and Population Size.")
            params["ga"] = {
                "tournament_size": ga_tour,
                "population_size": pop,
                "generations": gen,
                "mutation_rate": self._parse_rate(self.ga_mut_var.get(), "GA Mutation Rate"),
                "crossover_rate": self._parse_rate(self.ga_cross_var.get(), "GA Crossover Rate"),
                "selection_method": self.ga_sel_var.get(),
                "crossover_method": self.ga_cross_method_var.get(),
                "mutation_method": self.ga_mut_method_var.get(),
                "survivor_method": self.ga_survivor_var.get(),
                "elitism_count": int(self.ga_elite_var.get().strip()),
                "heuristic": self.ga_heur_var.get(),
                "seed": self._parse_optional_int(self.ga_seed_var.get(), "GA Seed", 0),
            }
        if choice in ("Memetic Algorithm", "Compare All", "Compare Heuristics (GA & MA)"):
            pop = int(self.ma_pop_var.get().strip())
            gen = int(self.ma_gen_var.get().strip())
            ls_iter = int(self.ma_ls_iter_var.get().strip())
            if pop < 2 or gen < 1 or ls_iter < 0:
                raise ValueError("MA Population >= 2, Generations >= 1, Local Search Iterations >= 0.")
            ma_elite = int(self.ma_elite_var.get().strip())
            if ma_elite < 0 or ma_elite >= pop:
                raise ValueError("MA Elitism Count must be >= 0 and smaller than Population Size.")
            ma_tour = int(self.ma_tour_var.get().strip())
            if ma_tour < 1 or ma_tour > pop:
                raise ValueError("MA Tournament Size must be between 1 and Population Size.")
            params["ma"] = {
                "tournament_size": ma_tour,
                "population_size": pop,
                "generations": gen,
                "mutation_rate": self._parse_rate(self.ma_mut_var.get(), "MA Mutation Rate"),
                "crossover_rate": self._parse_rate(self.ma_cross_var.get(), "MA Crossover Rate"),
                "local_search_iterations": ls_iter,
                "local_search_rate": self._parse_rate(self.ma_ls_rate_var.get(), "Local Search Rate"),
                "selection_method": self.ma_sel_var.get(),
                "crossover_method": self.ma_cross_method_var.get(),
                "mutation_method": self.ma_mut_method_var.get(),
                "survivor_method": self.ma_survivor_var.get(),
                "elitism_count": int(self.ma_elite_var.get().strip()),
                "heuristic": self.ma_heur_var.get(),
                "seed": self._parse_optional_int(self.ma_seed_var.get(), "MA Seed", 0),
            }
        return params

    def _on_run_clicked(self) -> None:
        if self.is_running or self.current_problem is None:
            return

        choice = self.algorithm_var.get()
        try:
            params = self._collect_parameters(choice)
        except Exception as exc:
            messagebox.showerror("Invalid Parameters", str(exc))
            return

        problem = self.current_problem
        self.is_running = True
        self.run_button.configure(state=tk.DISABLED)
        self.export_button.configure(state=tk.DISABLED)
        self.status_var.set(f"Running {choice} on {problem.name}...")

        worker = threading.Thread(
            target=self._execute_solver,
            args=(problem, choice, params),
            daemon=True,
        )
        worker.start()
        self.root.after(50, self._poll_worker_queue)

    def _poll_worker_queue(self) -> None:
        try:
            results, evaluation, error = self._result_queue.get_nowait()
        except queue.Empty:
            if self.is_running:
                self.root.after(50, self._poll_worker_queue)
            return
        self._on_solver_complete(results, evaluation, error)

    def _execute_solver(
        self,
        problem: JobShopProblem,
        choice: str,
        params: Dict[str, Any],
    ) -> None:
        try:
            if choice == "Backtracking":
                res = run_backtracking(problem, params["bt"])
                results = [res]
                evaluation = None
            elif choice == "Genetic Algorithm":
                res = run_genetic(problem, params["ga"])
                results = [res]
                evaluation = None
            elif choice == "Memetic Algorithm":
                res = run_memetic(problem, params["ma"])
                results = [res]
                evaluation = None
            elif choice == "Compare Heuristics (GA & MA)":
                evaluation = compare_heuristics(
                    problem,
                    ga_params=params["ga"],
                    ma_params=params["ma"],
                )
                results = evaluation["results"]
            else:
                evaluation = compare_algorithms(
                    problem,
                    bt_params=params["bt"],
                    ga_params=params["ga"],
                    ma_params=params["ma"],
                )
                results = evaluation["results"]

            self._result_queue.put((results, evaluation, None))
        except Exception as exc:
            self._result_queue.put(([], None, str(exc)))

    def _on_solver_complete(
        self,
        results: List[Dict[str, Any]],
        evaluation: Optional[Dict[str, Any]],
        error: Optional[str],
    ) -> None:
        self.is_running = False
        self.run_button.configure(state=tk.NORMAL)

        if error:
            self.status_var.set("Execution failed.")
            messagebox.showerror("Execution Error", error)
            return

        self.last_results = results
        self.last_evaluation = evaluation
        self.export_button.configure(state=tk.NORMAL if evaluation else tk.DISABLED)
        self.status_var.set("Completed.")

        self._update_summary_tab(results, evaluation)
        self._update_gantt_selector(results)
        self._render_selected_gantt()
        self._render_evolution_plot(results)
        self._render_comparison_plot(evaluation)

    def _result_display_name(self, res: Dict[str, Any]) -> str:
        details = res.get("details") or {}
        h = details.get("heuristic")
        sel = details.get("selection_method")
        if h and sel:
            return f"{res['algorithm']} [{h}, {sel}]"
        return res["algorithm"]

    def _update_summary_tab(
        self,
        results: List[Dict[str, Any]],
        evaluation: Optional[Dict[str, Any]],
    ) -> None:
        lines: List[str] = []
        if evaluation is not None:
            lines.append(format_comparison_table(evaluation))
            lines.append("")

        opt_val, opt_label = get_reference_optimal(self.current_problem, results)
        for res in results:
            lines.append(f"=== {self._result_display_name(res)} ({res['instance_name']}) ===")
            lines.append(f"Status              : {res['status']}")
            lines.append(f"Valid Schedule      : {res['valid_schedule']}")
            lines.append(f"Optimality Proven   : {res['is_optimal_proven']}")
            lines.append(f"Makespan            : {res['makespan']}")
            if opt_val is not None and res.get("makespan") is not None and res.get("valid_schedule"):
                gap_pct = round(((res["makespan"] - opt_val) / opt_val) * 100.0, 2)
                lines.append(f"{'Reference Optimal':<20}: {opt_val} [{opt_label}] (Gap: {gap_pct}%)")
            lines.append(f"Execution Time (s)  : {res['execution_time']:.4f}")
            lines.append(f"Average Utilization : {res['average_utilization']:.2f}%")
            if res.get("fitness") is not None:
                lines.append(f"Best Fitness        : {res['fitness']:.6f}")
            util_str = ", ".join(
                f"M{m}: {u:.1f}%" for m, u in sorted(res["machine_utilization"].items())
            )
            lines.append(f"Machine Utilization : {util_str}")
            if res.get("details"):
                detail_str = ", ".join(f"{k}={v}" for k, v in res["details"].items())
                lines.append(f"Run Details         : {detail_str}")
            lines.append("")

        self.summary_text.configure(state=tk.NORMAL)
        self.summary_text.delete("1.0", tk.END)
        self.summary_text.insert(tk.END, "\n".join(lines))
        self.summary_text.configure(state=tk.DISABLED)

    def _embed_figure(self, container: ttk.Frame, fig: Any) -> None:
        for child in container.winfo_children():
            child.destroy()

        canvas = FigureCanvasTkAgg(fig, master=container)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, container)
        toolbar.update()
        toolbar.pack(side=tk.TOP, fill=tk.X)
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def _show_placeholder(self, container: ttk.Frame, message: str) -> None:
        for child in container.winfo_children():
            child.destroy()
        ttk.Label(container, text=message, font=("Segoe UI", 11)).pack(expand=True)

    def _update_gantt_selector(self, results: List[Dict[str, Any]]) -> None:
        names = [self._result_display_name(r) for r in results]
        self.gantt_selector["values"] = names
        if names:
            self.gantt_alg_var.set(names[0])

    def _render_selected_gantt(self) -> None:
        if not self.last_results or self.current_problem is None:
            return
        selected = self.gantt_alg_var.get()
        match = next(
            (r for r in self.last_results if self._result_display_name(r) == selected),
            self.last_results[0],
        )
        opt_val, opt_label = get_reference_optimal(self.current_problem, self.last_results)
        fig = create_gantt_figure(
            match,
            self.current_problem.num_machines,
            self.current_problem.num_jobs,
            optimal_makespan=opt_val,
            optimal_label=opt_label,
        )
        self._embed_figure(self.gantt_plot_frame, fig)

    def _render_evolution_plot(self, results: List[Dict[str, Any]]) -> None:
        evo_results = [r for r in results if r.get("evolution_history")]
        if not evo_results:
            self._show_placeholder(
                self.evolution_plot_frame,
                "Run Genetic Algorithm, Memetic Algorithm, or Compare modes to view Evolution Plots.",
            )
            return

        for child in self.evolution_plot_frame.winfo_children():
            child.destroy()

        # Give each algorithm its own full-size tab so neither chart is compressed.
        plot_notebook = ttk.Notebook(self.evolution_plot_frame)
        plot_notebook.pack(fill=tk.BOTH, expand=True)

        for algorithm_name in ("Genetic Algorithm", "Memetic Algorithm"):
            matching = [r for r in evo_results if r.get("algorithm") == algorithm_name]
            if not matching:
                continue

            plot_frame = ttk.Frame(plot_notebook, padding=4)
            plot_notebook.add(plot_frame, text=algorithm_name)
            fig = create_evolution_figure(
                matching,
                title=f"{algorithm_name} Evolution ({matching[0]['instance_name']})",
            )
            self._embed_figure(plot_frame, fig)

    def _render_comparison_plot(self, evaluation: Optional[Dict[str, Any]]) -> None:
        if evaluation is None:
            self._show_placeholder(
                self.comparison_plot_frame,
                "Select 'Compare All' or 'Compare Heuristics (GA & MA)' to view comparison charts.",
            )
            return
        fig = create_comparison_figure(evaluation)
        self._embed_figure(self.comparison_plot_frame, fig)

    def _on_export_clicked(self) -> None:
        if self.last_evaluation is None:
            return
        filepath = filedialog.asksaveasfilename(
            title="Save Comparison Results",
            defaultextension=".json",
            filetypes=[("JSON File", "*.json"), ("CSV Summary", "*.csv")],
        )
        if not filepath:
            return
        path = Path(filepath)
        if path.suffix.lower() == ".csv":
            save_evaluation_results(self.last_evaluation, csv_path=path)
        else:
            save_evaluation_results(self.last_evaluation, json_path=path)
        messagebox.showinfo("Saved", f"Results saved to {path}")

    def _open_add_instance_dialog(self) -> None:
        dialog = tk.Toplevel(self.root)
        dialog.title("Add Custom JSSP Instance")
        dialog.geometry("540x450")
        dialog.transient(self.root)
        dialog.grab_set()

        frame = ttk.Frame(dialog, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frame, text="Instance Name:").pack(anchor=tk.W)
        name_var = tk.StringVar(value="custom_5x5")
        ttk.Entry(frame, textvariable=name_var).pack(fill=tk.X, pady=(2, 6))

        ttk.Label(frame, text="Number of Machines (optional, auto-inferred if blank):").pack(anchor=tk.W)
        machines_var = tk.StringVar(value="")
        ttk.Entry(frame, textvariable=machines_var).pack(fill=tk.X, pady=(2, 6))

        ttk.Label(
            frame,
            text=(
                "Jobs (one job per line, pairs of machine duration or machine:duration):\n"
                "Example: 0 5 1 3 2 4 3 2 4 6   OR   0:5, 1:3, 2:4, 3:2, 4:6"
            ),
        ).pack(anchor=tk.W)

        jobs_text = tk.Text(frame, height=11, font=("Consolas", 10))
        jobs_text.pack(fill=tk.BOTH, expand=True, pady=(4, 8))
        jobs_text.insert(
            "1.0",
            "0 5 1 3 2 4 3 2 4 6\n"
            "1 4 2 6 3 3 4 5 0 2\n"
            "2 3 3 4 4 5 0 4 1 3\n"
            "3 6 4 2 0 5 1 4 2 3\n"
            "4 4 0 3 1 6 2 2 3 5\n",
        )

        def save_and_close() -> None:
            try:
                inst_name = name_var.get().strip()
                m_raw = machines_var.get().strip()
                num_m = int(m_raw) if m_raw else None
                jobs, resolved_m = parse_jobs_text(jobs_text.get("1.0", tk.END), num_m)
                prob = JobShopProblem(
                    name=inst_name,
                    num_jobs=len(jobs),
                    num_machines=resolved_m,
                    jobs=jobs,
                    source="User Custom Input",
                    description="Added via GUI",
                )
                validate_problem(prob)
                if inst_name in get_instance_names(self.data_file):
                    existing = get_instance_by_name(inst_name, self.data_file)
                    if existing.source in USER_SOURCES and not messagebox.askyesno(
                        "Replace instance?",
                        f"A custom instance named '{inst_name}' already exists.\nReplace it with the new data?",
                        parent=dialog,
                    ):
                        return
                save_instance(prob, self.data_file)
                self._refresh_instance_list(select_name=prob.name)
                dialog.destroy()
                unused = unused_machines(prob)
                if unused:
                    messagebox.showwarning(
                        "Unused machines",
                        f"Machine(s) {unused} are never used by any operation.\n"
                        "Machine IDs must start at 0. If your IDs start at 1, subtract 1 from "
                        "every machine ID; otherwise the utilization results are diluted.",
                    )
            except Exception as exc:
                messagebox.showerror("Invalid Instance", str(exc), parent=dialog)

        btn_row = ttk.Frame(frame)
        btn_row.pack(fill=tk.X)
        ttk.Button(btn_row, text="Save & Select", command=save_and_close).pack(
            side=tk.RIGHT, padx=(6, 0)
        )
        ttk.Button(btn_row, text="Cancel", command=dialog.destroy).pack(side=tk.RIGHT)


def launch_gui(data_file: Path = DEFAULT_DATA_FILE) -> None:
    """Create the root Tk window and run the JSSP Solver GUI."""
    root = tk.Tk()
    JSSPSolverApp(root, data_file=data_file)
    root.mainloop()
