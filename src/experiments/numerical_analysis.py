"""Sinh bảng và hình cho phần sai số và bất định của đồ án."""

from src.analysis.bootstrap import coverage_simulation, descriptive_summary, paired_intervals
from src.analysis.diagnostics import coordinate_diagnostics
from src.analysis.errors import compare_precision
from src.analysis.plots import plot_diagnostics, plot_epsilon, plot_intervals
from src.experiments.epsilon_sweep import sweep_epsilon


def precision_experiment(cases, references, optimizers, config, initial_point):
    config_main = dict(config, dtype=config["dtype_main"], record_history=True)
    config_compare = dict(config, dtype=config["dtype_compare"], record_history=True)
    base_seed = config["seed"] + 1000
    errors, diagnostics, streaks = [], [], []
    for case in cases:
        if case.get("is_stochastic_ce"):
            continue
        problem = case["problem"]
        ref_check = references[problem["name"]]
        for seed in range(base_seed, base_seed + config["num_seeds"]):
            x0 = initial_point(case["dim"], seed, case["init_scale"], case["rotate_Q"])
            for name, optimize in optimizers.items():
                main = optimize(problem, x0, config_main, seed)
                compare = optimize(problem, x0, config_compare, seed)
                info = {"config_id": case["config_id"], "phuong_an": name, "seed": seed}
                measures = {}
                histories = [main.get("history"), compare.get("history")]
                if all(history and "iter" in history and "x" in history for history in histories):
                    measures = compare_precision(histories[0], histories[1], problem["x_ref"])
                errors.append({
                    **info, "dtype_main": main["dtype"], "dtype_compare": compare["dtype"],
                    "status_main": main["status"], "status_compare": compare["status"],
                    "reference_residual_or_grad": ref_check["ref_residual_or_grad"],
                    "reference_error_or_bound": ref_check["ref_err_bound"],
                    **dict.fromkeys(("iteration", "optimization_error", "precision_drift",
                                     "max_precision_drift", "initial_precision_drift"), ""),
                    **measures,
                })
                if "small_idx" in problem and seed == base_seed and name == "rmsprop" and histories[0]:
                    eps = config["optimizers"][name]["eps"]
                    rows, stats = coordinate_diagnostics(
                        main["history"], problem, eps, config["problems"]["tiny_gradient"]["grad_threshold"]
                    )
                    diagnostics.extend({**info, "epsilon": eps, **row} for row in rows)
                    streaks.extend({**info, "epsilon": eps, **row} for row in stats)
    return errors, diagnostics, streaks


def run_analysis(cases, reference_rows, optimizers, config, rows, initial_point, tables_dir, figures_dir, write_csv, logs):
    def save(name, data):
        if data:
            write_csv(tables_dir / f"{name}.csv", list(data[0]), data)
            logs.append(f"[OK] {name}.csv ({len(data)} rows).")

    tiny_cases = [case for case in cases if "small_idx" in case["problem"]]
    budget = config["max_iter"]
    sweep = sweep_epsilon(tiny_cases, optimizers, config, initial_point)
    sweep_summary = descriptive_summary(sweep, budget)
    save("summary", descriptive_summary(rows, budget))
    save("epsilon_sweep", sweep)
    save("epsilon_summary", sweep_summary)

    references = {row["bai_toan"]: row for row in reference_rows}
    errors, diagnostics, streaks = precision_experiment(cases, references, optimizers, config, initial_point)
    save("precision_errors", errors)
    save("tiny_gradient_diagnostics", diagnostics)
    save("tiny_gradient_streaks", streaks)

    bootstrap = config["bootstrap"]
    comparisons = [
        ("adam", "sgd", "bootstrap_adam_sgd", "H8_bootstrap_adam_sgd"),
        ("rmsprop", "adagrad", "bootstrap_rmsprop_adagrad", "bootstrap_rmsprop_adagrad"),
    ]
    intervals = {}
    for first, second, table, figure in comparisons:
        if first not in optimizers or second not in optimizers:
            logs.append(f"[SKIP] {table}: requires {first} and {second}.")
            continue
        ci = paired_intervals(rows, first, second, budget, bootstrap["n_resamples"], bootstrap["confidence"], config["seed"])
        save(table, ci)
        intervals[figure] = ci
    if bootstrap.get("coverage_trials"):
        coverage = coverage_simulation(
            bootstrap["coverage_sample_sizes"], bootstrap["coverage_trials"],
            bootstrap["n_resamples"], bootstrap["confidence"], config["seed"],
        )
        save("bootstrap_coverage", coverage)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logs.append("[SKIP] Analysis figures: matplotlib is not installed.")
        return

    if sweep_summary:
        plot_epsilon(plt, sweep_summary, figures_dir)
    if diagnostics:
        plot_diagnostics(plt, diagnostics, figures_dir)
    for figure, ci in intervals.items():
        plot_intervals(plt, ci, figures_dir / f"{figure}.png")
