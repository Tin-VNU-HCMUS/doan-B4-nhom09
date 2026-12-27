"""Tong hop ket qua thi nghiem va phan tich sai so, do bat dinh.

Muc tieu:
- So sanh hai kieu so tai cung vong lap de lap bang sai so (B4).
- Khao sat do nhay voi epsilon (H5) va gradient nho theo toa do (H6).
- Uoc luong khoang tin cay cho trung binh chenh lech so buoc co chan
  giua Adam va SGD (H8), Adam va GD, RMSProp va AdaGrad.
"""

import numpy as np

from src.analysis.bootstrap import coverage_simulation, descriptive_summary, paired_intervals
from src.analysis.diagnostics import coordinate_diagnostics
from src.analysis.errors import compare_precision
from src.analysis.plots import plot_diagnostics, plot_epsilon, plot_intervals
from src.experiments.epsilon_sweep import sweep_epsilon


def case_config(case, config):
    """Chon buoc hoc GD theo do cong khi full_batch_lr la 'curvature'.

    Bai toan bac hai dung lr = 2 / (lambda_min + lambda_max).
    Hoi quy logistic dung lr = 1 / (||X||_2^2 / (4n) + l2_reg).
    Giu nguyen cau hinh goc neu dung SGD theo lo hoac khong chon 'curvature'.
    """
    params = config["optimizers"]
    sgd = params.get("sgd", {})
    if sgd.get("full_batch_lr") != "curvature" or case.get("is_stochastic_ce"):
        return config
    problem = case["problem"]
    if "X" in problem:
        # Can tren cua chuan Hessian cho ham logistic truoc khi cong l2_reg.
        bound = np.linalg.norm(problem["X"], ord=2) ** 2 / (4 * problem["n_samples"])
        lr = 1 / (bound + problem["l2_reg"])
    else:
        lr = 2 / (problem["lambda_min"] + problem["lambda_max"])
    return dict(config, optimizers={**params, "sgd": {**sgd, "lr": float(lr)}})


def precision_experiment(cases, references, optimizers, config, make_run):
    """Chay dtype_main va dtype_compare voi cung x0 va day chi so lo.

    Tra ve ba bang: sai so (B4), chan doan theo toa do va thong ke chuoi
    gradient nho. Hai bang sau chi dung quy dao dtype_main cua Adam va
    RMSProp o hat giong dau tien tren cac bai toan co small_idx.
    """
    base_seed = config["seed"] + 1000
    errors, diagnostics, streaks = [], [], []
    for case in cases:
        problem = case["problem"]
        ref_check = references[problem["name"]]
        settings = case_config(case, config)
        config_main = dict(settings, dtype=config["dtype_main"], record_history=True)
        config_compare = dict(settings, dtype=config["dtype_compare"], record_history=True)
        for seed in range(base_seed, base_seed + config["num_seeds"]):
            x0, batches = make_run(case, config, seed)
            for name, optimize in optimizers.items():
                main = optimize(problem, x0, config_main, seed, batch_indices=batches)
                compare = optimize(problem, x0, config_compare, seed, batch_indices=batches)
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
                if "small_idx" in problem and seed == base_seed and name in ("adam", "rmsprop") and histories[0]:
                    eps = config["optimizers"][name]["eps"]
                    rows, stats = coordinate_diagnostics(
                        main["history"], problem, eps, config["problems"]["tiny_gradient"]["grad_threshold"]
                    )
                    diagnostics.extend({**info, "epsilon": eps, **row} for row in rows)
                    streaks.extend({**info, "epsilon": eps, **row} for row in stats)
    return errors, diagnostics, streaks


def run_analysis(cases, reference_rows, optimizers, config, rows, initial_point, make_run, tables_dir, figures_dir, write_csv, logs):
    """Ghi cac bang CSV va ve H5, H6, H8 cung hinh so sanh RMSProp va AdaGrad.

    Tach cac dong gradient_mode = 'stochastic' de so sanh Adam voi SGD.
    Voi gradient day du, doi nhan 'sgd' thanh 'gd' khi so sanh voi Adam
    va ghi rieng ket qua vao bootstrap_adam_gd.csv.
    Ghi thong bao vao logs va bo qua buoc ve hinh neu thieu Matplotlib.
    """
    def save(name, data):
        """Ghi bang CSV va them so dong vao nhat ky neu bang co du lieu."""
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
    errors, diagnostics, streaks = precision_experiment(cases, references, optimizers, config, make_run)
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
        settings = (budget, bootstrap["n_resamples"], bootstrap["confidence"], config["seed"])
        comparison_rows = rows
        if second == "sgd":
            comparison_rows = [row for row in rows if row["gradient_mode"] == "stochastic"]
            full = [
                {**row, "phuong_an": "gd" if row["phuong_an"] == "sgd" else row["phuong_an"]}
                for row in rows if row["gradient_mode"] == "full"
            ]
            save("bootstrap_adam_gd", paired_intervals(full, first, "gd", *settings))
        ci = paired_intervals(comparison_rows, first, second, *settings)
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
