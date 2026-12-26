from copy import deepcopy
import argparse
import csv
import importlib
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.problems.quadratic import (
    tao_bai_toan_bac_hai,
    tao_bai_toan_nghich_sgd,
    tao_chuoi_chi_so_lo,
    tao_diem_khoi_tao_lech_thang,
)
from src.problems.logistic import tao_bai_toan_logistic
from src.problems.tiny_gradient import tao_bai_toan_gradient_nho
from src.experiments.epsilon_sweep import calibrate_rmsprop
from src.experiments.numerical_analysis import case_config, run_analysis
from src.experiments.adam_strength import chay_thi_nghiem_thuan, ve_quy_dao_2d_duong_cheo
from src.experiments.adam_weakness import (
    chay_thi_nghiem_hessian_xoay,
    ve_hinh_H2_quy_dao_xoay,
)
from src.experiments.benchmark import collect_error_vs_time_curves, plot_error_vs_time
from src.analysis.compare import tao_bang_quyet_dinh, tao_bang_uu_nhuoc_diem
from src.analysis.complexity import (
    build_default_problem_factory,
    plot_complexity_loglog,
    run_complexity_sweep,
    save_complexity_tables,
)

CSV_COLUMNS = [
    "phuong_an",
    "bai_toan",
    "kich_co",
    "sai_so",
    "thoi_gian_s",
    "bo_nho_byte",
    "ghi_chu",
    "seed",
    "so_vong_lap",
    "trang_thai",
    "nguoi_phu_trach",
    "config_id",
    "epsilon",
    "lr",
    "gradient_mode",
]

OPTIMIZER_ORDER = ["sgd", "adagrad", "rmsprop", "adam"]


def doc_cau_hinh(config_path):
    path = Path(config_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def duong_dan_tuong_doi(rel_path_str):
    p = Path(rel_path_str)
    if p.is_absolute():
        raise ValueError(f"Absolute paths are not allowed in config: {rel_path_str}")
    return REPO_ROOT / p


def nap_thuat_toan(config, logs):
    available = {}
    opt_cfgs = config.get("optimizers", {})
    for name in OPTIMIZER_ORDER:
        opt_cfg = opt_cfgs.get(name)
        if opt_cfg is None:
            logs.append(f"[SKIP] Optimizer '{name}': missing from config.yaml.")
            continue
        if opt_cfg.get("lr") is None:
            logs.append(f"[SKIP] Optimizer '{name}': lr is null in config.yaml.")
            continue
        module_name = f"src.optimizers.{name}"
        try:
            mod = importlib.import_module(module_name)
        except ModuleNotFoundError:
            logs.append(f"[SKIP] Optimizer '{name}': module {module_name} not found.")
            continue
        if hasattr(mod, "toi_uu"):
            available[name] = mod.toi_uu
            logs.append(f"[OK] Loaded optimizer '{name}' (toi_uu) from {module_name}.")
        elif hasattr(mod, "optimize"):
            available[name] = mod.optimize
            logs.append(f"[OK] Loaded optimizer '{name}' (optimize) from {module_name}.")
        else:
            logs.append(f"[SKIP] Optimizer '{name}': missing toi_uu()/optimize() function.")
    return available


def tao_cac_bai_toan(config):
    base_seed = int(config["seed"])
    init_scale = float(config.get("init_scale", 1.0))
    prob_cfg = config["problems"]
    ref_cfg = config.get("reference", {})

    cases = []
    ref_rows = []

    # --- Bai toan A: Quadratic (duong cheo + xoay goc) ---
    q_cfg = prob_cfg["quadratic"]
    q_dim = int(q_cfg["dim"])
    kappas = [float(k) for k in q_cfg["condition_numbers"]]
    angles = [float(a) for a in q_cfg["rotation_angles_deg"]]
    rot_mode = q_cfg.get("rotation_mode", "givens")
    rotate_init_and_ref = bool(q_cfg.get("rotate_init_and_ref", True))

    base_rng_q = np.random.default_rng(base_seed)
    x_true_base = base_rng_q.standard_normal(q_dim).astype(np.float64)

    quad_specs = [(k, 0.0, "diag") for k in kappas]
    max_kappa = max(kappas)
    for ang in angles:
        if ang != 0.0:
            quad_specs.append((max_kappa, ang, rot_mode))

    for kappa, ang, mode in quad_specs:
        problem = tao_bai_toan_bac_hai(
            dim=q_dim,
            kappa=kappa,
            angle_deg=ang,
            seed=base_seed,
            rotation_mode=mode if mode != "diag" else "givens",
            x_true=x_true_base,
            rotate_x_true=(rotate_init_and_ref and ang != 0.0),
        )
        config_id = f"quad_d{q_dim}_k{int(kappa)}_ang{int(ang) if ang.is_integer() else ang}"
        note = (
            f"kappa={problem['actual_kappa']:.3f};"
            f"r_off={problem['r_off']:.4f};"
            f"angle={ang};"
            f"ref_res={problem['ref_residual']:.3e}"
        )
        cases.append(
            {
                "config_id": config_id,
                "problem": problem,
                "dim": q_dim,
                "note": note,
                "rotate_Q": problem["Q"] if (rotate_init_and_ref and ang != 0.0) else None,
                "init_scale": init_scale,
            }
        )
        ref_rows.append(
            {
                "bai_toan": problem["name"],
                "loai": "quadratic",
                "kich_co": q_dim,
                "kappa_cau_hinh": kappa,
                "kappa_thuc_te": problem["actual_kappa"],
                "lambda_min": problem["lambda_min"],
                "lambda_max": problem["lambda_max"],
                "r_off": problem["r_off"],
                "actual_sparsity": "",
                "ref_residual_or_grad": problem["ref_residual"],
                "ref_err_bound": problem["ref_err_vs_true"],
                "ref_success": True,
            }
        )

    # --- Bai toan B: Sparse L2 Logistic Regression ---
    l_cfg = prob_cfg["logistic"]
    n_samples = int(l_cfg["n_samples"])
    l_dim = int(l_cfg["dim"])
    l2_reg = float(l_cfg["l2_reg"])
    ftol = float(ref_cfg.get("ftol", 0.0))
    gtol = float(ref_cfg.get("gtol", 1e-12))
    ref_max_iter = int(ref_cfg.get("max_iter", 1000))

    for sp in l_cfg["sparsities"]:
        sp = float(sp)
        problem = tao_bai_toan_logistic(
            n_samples=n_samples,
            dim=l_dim,
            sparsity=sp,
            l2_reg=l2_reg,
            seed=base_seed,
            ftol=ftol,
            gtol=gtol,
            ref_max_iter=ref_max_iter,
        )
        config_id = f"logit_n{n_samples}_d{l_dim}_sp{int(round(sp * 100))}"
        note = (
            f"target_sp={sp:.2f};"
            f"actual_sp={problem['actual_sparsity']:.4f};"
            f"l2={l2_reg};"
            f"ref_grad={problem['ref_grad_norm']:.3e};"
            f"ref_bound={problem['ref_err_bound']:.3e}"
        )
        cases.append(
            {
                "config_id": config_id,
                "problem": problem,
                "dim": l_dim,
                "note": note,
                "rotate_Q": None,
                "init_scale": init_scale,
            }
        )
        ref_rows.append(
            {
                "bai_toan": problem["name"],
                "loai": "logistic",
                "kich_co": l_dim,
                "kappa_cau_hinh": "",
                "kappa_thuc_te": "",
                "lambda_min": l2_reg,
                "lambda_max": "",
                "r_off": "",
                "actual_sparsity": problem["actual_sparsity"],
                "ref_residual_or_grad": problem["ref_grad_norm"],
                "ref_err_bound": problem["ref_err_bound"],
                "ref_success": problem["ref_success"],
            }
        )

    # --- Bai toan C: Tiny Gradient ---
    t_cfg = prob_cfg["tiny_gradient"]
    t_dim = int(t_cfg["dim"])
    n_small = int(t_cfg["n_small_coords"])
    for delta in t_cfg["deltas"]:
        delta = float(delta)
        problem = tao_bai_toan_gradient_nho(
            dim=t_dim,
            delta=delta,
            n_small=n_small,
            seed=base_seed,
        )
        config_id = f"tiny_d{t_dim}_delta{delta:.0e}"
        note = f"delta={delta:.0e};n_small={n_small};ref_res=0.000e+00"
        cases.append(
            {
                "config_id": config_id,
                "problem": problem,
                "dim": t_dim,
                "note": note,
                "rotate_Q": None,
                "init_scale": init_scale,
            }
        )
        ref_rows.append(
            {
                "bai_toan": problem["name"],
                "loai": "tiny_gradient",
                "kich_co": t_dim,
                "kappa_cau_hinh": 1.0 / delta,
                "kappa_thuc_te": problem["actual_kappa"],
                "lambda_min": problem["lambda_min"],
                "lambda_max": problem["lambda_max"],
                "r_off": 0.0,
                "actual_sparsity": "",
                "ref_residual_or_grad": 0.0,
                "ref_err_bound": 0.0,
                "ref_success": True,
            }
        )

    # --- Thi nghiem nghich 2: Bai toan tong huu han (muc 4.3, ca SGD) ---
    sgd_ce_cfg = config.get("sgd_counterexample")
    if sgd_ce_cfg is not None:
        ce_dim = int(sgd_ce_cfg["dim"])
        c_values = tuple(float(c) for c in sgd_ce_cfg["c_values"])
        scale_min = float(sgd_ce_cfg["init_scale_min"])
        scale_max = float(sgd_ce_cfg["init_scale_max"])
        problem = tao_bai_toan_nghich_sgd(
            dim=ce_dim,
            c_values=c_values,
            seed=base_seed,
        )
        config_id = f"sgd_ce_d{ce_dim}"
        note = (
            f"mode=stochastic_shared_idx;"
            f"c_values={list(c_values)};"
            f"scale=[{scale_min:.0e},{scale_max:.0e}];"
            f"ref_res=0.000e+00"
        )
        cases.append(
            {
                "config_id": config_id,
                "problem": problem,
                "dim": ce_dim,
                "note": note,
                "rotate_Q": None,
                "init_scale": init_scale,
                "is_stochastic_ce": True,
                "scale_min": scale_min,
                "scale_max": scale_max,
            }
        )
        ref_rows.append(
            {
                "bai_toan": problem["name"],
                "loai": "sgd_counterexample",
                "kich_co": ce_dim,
                "kappa_cau_hinh": 1.0,
                "kappa_thuc_te": problem["actual_kappa"],
                "lambda_min": problem["lambda_min"],
                "lambda_max": problem["lambda_max"],
                "r_off": 0.0,
                "actual_sparsity": "",
                "ref_residual_or_grad": 0.0,
                "ref_err_bound": 0.0,
                "ref_success": True,
            }
        )

    return cases, ref_rows


def tao_diem_khoi_tao(dim, run_seed, init_scale, rotate_Q=None):
    rng = np.random.default_rng(run_seed)
    x0 = init_scale * rng.standard_normal(dim).astype(np.float64)
    if rotate_Q is not None:
        x0 = rotate_Q.T @ x0
    return x0


def tao_dau_vao(case, config, run_seed):
    prob = case["problem"]
    if case.get("is_stochastic_ce", False):
        x0 = tao_diem_khoi_tao_lech_thang(
            prob["x_ref"],
            scale_min=case["scale_min"],
            scale_max=case["scale_max"],
            seed=run_seed,
        )
        batch_indices = tao_chuoi_chi_so_lo(
            n_components=prob["n_components"],
            max_iter=int(config["max_iter"]),
            seed=run_seed,
        )
    else:
        x0 = tao_diem_khoi_tao(
            case["dim"],
            run_seed,
            case["init_scale"],
            rotate_Q=case["rotate_Q"],
        )
        batch_indices = None
    return x0, batch_indices


def chay_mot_lan(opt_fn, problem, x0, config, run_seed, batch_indices=None):
    kw = dict(
        objective=problem,
        x0=x0,
        config=config,
        seed=run_seed,
        batch_indices=batch_indices,
    )
    # Lan 1: do thoi gian khong bat tracemalloc (tranh cham ~9-10 lan)
    res = opt_fn(**kw)
    # Lan 2: chi bat tracemalloc de do bo nho dinh
    tracemalloc.start()
    try:
        opt_fn(**kw)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return res, int(peak_bytes)


def ghi_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def luu_hinh_nhanh(cases, optimizers, config, figures_dir, logs):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logs.append("[SKIP] matplotlib not installed; skipping quick figure generation.")
        return

    if not optimizers:
        return

    # Lay bai toan bac hai duong cheo co kappa lon nhat
    diag_cases = [c for c in cases if c["problem"]["name"].startswith("quadratic_") and c["problem"]["angle_deg"] == 0.0]
    if not diag_cases:
        return
    target_case = max(diag_cases, key=lambda c: c["problem"]["kappa"])

    plot_cfg = dict(case_config(target_case, config))
    plot_cfg["record_history"] = True
    base_seed = int(config["seed"])
    x0 = tao_diem_khoi_tao(
        target_case["dim"],
        base_seed + 1000,
        target_case["init_scale"],
        rotate_Q=target_case["rotate_Q"],
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for opt_fn in optimizers.values():
        res = opt_fn(
            objective=target_case["problem"],
            x0=x0,
            config=plot_cfg,
            seed=base_seed,
            batch_indices=None,
        )
        hist = res.get("history")
        if hist is None:
            continue
        ax.semilogy(hist["iter"], hist["rel_err"], label=res["optimizer"].upper())

    ax.axhline(float(config["tol_rel"]), color="gray", linestyle="--", linewidth=1, label=f"tol={config['tol_rel']}")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Relative error ||x_t - x_ref|| / ||x_0 - x_ref||")
    ax.set_title(f"Convergence on {target_case['problem']['name']}")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend()

    figures_dir.mkdir(parents=True, exist_ok=True)
    out_path = figures_dir / "H1_quadratic_diag_error.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logs.append(f"[OK] Saved figure {out_path.relative_to(REPO_ROOT).as_posix()}.")


def chay_chinh():
    parser = argparse.ArgumentParser(description="Run Nhom 09 - B4 experiments.")
    parser.add_argument("--config", default="config.yaml", help="Relative path to YAML config file.")
    parser.add_argument("--calibrate-rmsprop", action="store_true", help="Calibrate RMSProp on disjoint seeds and exit.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    logs = []
    config = doc_cau_hinh(args.config)
    paths_cfg = config.get("paths", {})

    results_dir = duong_dan_tuong_doi(paths_cfg.get("results_dir", "results"))
    ket_qua_csv = duong_dan_tuong_doi(paths_cfg.get("ket_qua_csv", "results/ket_qua.csv"))
    figures_dir = duong_dan_tuong_doi(paths_cfg.get("figures_dir", "results/figures"))
    tables_dir = duong_dan_tuong_doi(paths_cfg.get("tables_dir", "results/tables"))
    run_log_path = duong_dan_tuong_doi(paths_cfg.get("run_log", "results/run_log.txt"))

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    owners = config.get("owners", {})
    base_seed = int(config["seed"])
    num_seeds = int(config["num_seeds"])

    optimizers = nap_thuat_toan(config, logs)
    cases, ref_rows = tao_cac_bai_toan(config)

    if args.calibrate_rmsprop:
        records, scores = calibrate_rmsprop(cases, config, tao_diem_khoi_tao)
        ghi_csv(tables_dir / "rmsprop_calibration_runs.csv", list(records[0]), records)
        ghi_csv(tables_dir / "rmsprop_calibration.csv", list(scores[0]), scores)
        print(f"Recommended RMSProp lr: {scores[0]['lr']}")
        return

    ref_table_path = tables_dir / "reference_check.csv"
    ghi_csv(ref_table_path, list(ref_rows[0].keys()), ref_rows)
    logs.append(f"[OK] Wrote {ref_table_path.relative_to(REPO_ROOT).as_posix()} ({len(ref_rows)} problems).")

    rows = []
    if not optimizers:
        logs.append("[WARN] No optimizers ready to run. Check src/optimizers/ and config.yaml.")
    else:
        for case in cases:
            prob = case["problem"]
            settings = case_config(case, config)
            for s in range(num_seeds):
                run_seed = base_seed + 1000 + s
                x0, batch_indices = tao_dau_vao(case, config, run_seed)
                for opt_name, opt_fn in optimizers.items():
                    opt_cfg = settings["optimizers"][opt_name]
                    eps_val = opt_cfg.get("eps", "")
                    res, peak_bytes = chay_mot_lan(
                        opt_fn, prob, x0, settings, run_seed, batch_indices=batch_indices
                    )
                    rows.append(
                        {
                            "phuong_an": opt_name,
                            "bai_toan": prob["name"],
                            "kich_co": case["dim"],
                            "sai_so": f"{float(res['rel_err']):.12e}",
                            "thoi_gian_s": f"{float(res['elapsed_s']):.9f}",
                            "bo_nho_byte": peak_bytes,
                            "ghi_chu": case["note"],
                            "seed": run_seed,
                            "so_vong_lap": int(res["n_iter"]),
                            "trang_thai": res["status"],
                            "nguoi_phu_trach": owners.get(opt_name, ""),
                            "config_id": case["config_id"],
                            "epsilon": eps_val,
                            "lr": opt_cfg["lr"],
                            "gradient_mode": "stochastic" if batch_indices is not None else "full",
                        }
                    )

    ghi_csv(ket_qua_csv, CSV_COLUMNS, rows)
    logs.append(f"[OK] Wrote {ket_qua_csv.relative_to(REPO_ROOT).as_posix()} ({len(rows)} rows).")

    luu_hinh_nhanh(cases, optimizers, config, figures_dir, logs)
    if rows and "epsilon_sweep" in config and "bootstrap" in config:
        run_analysis(cases, ref_rows, optimizers, config, rows, tao_diem_khoi_tao, tao_dau_vao, tables_dir, figures_dir, ghi_csv, logs)

    # --- Phan tich tong hop & bang quyet dinh (B2, B3 - Tin) ---
    if rows:
        decision_rows = tao_bang_quyet_dinh(rows, max_iter=int(config["max_iter"]))
        if decision_rows:
            ghi_csv(tables_dir / "decision.csv", list(decision_rows[0].keys()), decision_rows)
            logs.append(f"[OK] Wrote results/tables/decision.csv ({len(decision_rows)} rows).")
        pros_cons_rows = tao_bang_uu_nhuoc_diem(rows, max_iter=int(config["max_iter"]))
        if pros_cons_rows:
            ghi_csv(tables_dir / "pros_cons.csv", list(pros_cons_rows[0].keys()), pros_cons_rows)
            logs.append(f"[OK] Wrote results/tables/pros_cons.csv ({len(pros_cons_rows)} rows).")

    # --- Thi nghiem thuan & nghich chi tiet cua Adam (H2 - Tin) ---
    if "adam" in optimizers:
        strength_rows = chay_thi_nghiem_thuan(config)
        if strength_rows:
            ghi_csv(tables_dir / "adam_strength_diag.csv", list(strength_rows[0].keys()), strength_rows)
            logs.append(f"[OK] Wrote results/tables/adam_strength_diag.csv ({len(strength_rows)} rows).")
        rot_rows = chay_thi_nghiem_hessian_xoay(config)
        if rot_rows:
            ghi_csv(tables_dir / "adam_weakness_rotation.csv", list(rot_rows[0].keys()), rot_rows)
            logs.append(f"[OK] Wrote results/tables/adam_weakness_rotation.csv ({len(rot_rows)} rows).")
        try:
            ve_quy_dao_2d_duong_cheo(config, out_path=figures_dir / "adam_diag_2d_trajectory.png")
            ve_hinh_H2_quy_dao_xoay(config, out_path=figures_dir / "H2_hessian_rotation_trajectory.png")
            logs.append("[OK] Saved figures adam_diag_2d_trajectory.png and H2_hessian_rotation_trajectory.png.")
        except ImportError:
            logs.append("[SKIP] matplotlib not installed; skipping Adam 2D figures.")

    # --- Do chi phi thoi gian (H3) va do phuc tap log-log (H7 - Tram) ---
    if optimizers:
        diag_cases = [c for c in cases if c["problem"]["name"].startswith("quadratic_") and c["problem"]["angle_deg"] == 0.0]
        if diag_cases:
            target_case = max(diag_cases, key=lambda c: c["problem"]["kappa"])
            x0_h3 = tao_diem_khoi_tao(target_case["dim"], base_seed + 1000, target_case["init_scale"])
            h3_cfg = case_config(target_case, config)
            curves_h3 = collect_error_vs_time_curves(
                optimizers, target_case["problem"], x0_h3, h3_cfg, seed=base_seed + 1000
            )
            try:
                plot_error_vs_time(
                    curves_h3,
                    figures_dir / "H3_error_vs_time.png",
                    tol_rel=float(config["tol_rel"]),
                    title=f"H3. Sai so tuong doi theo thoi gian thuc ({target_case['problem']['name']})",
                )
                logs.append("[OK] Saved figure results/figures/H3_error_vs_time.png.")
            except ImportError:
                logs.append("[SKIP] matplotlib not installed; skipping H3.")

        if "complexity_dims" in config:
            prob_factory, theo_orders = build_default_problem_factory("quadratic", config)
            comp_params = config.get("complexity", {})
            comp_cfg = deepcopy(config)
            if "sgd" in comp_cfg.get("optimizers", {}) and comp_params.get("sgd_lr") is not None:
                comp_cfg["optimizers"]["sgd"]["lr"] = float(comp_params["sgd_lr"])
            comp_n_seeds = min(int(comp_params.get("num_seeds", 5)), num_seeds)
            sweep_res = run_complexity_sweep(
                optimizers,
                comp_cfg,
                problem_factory=prob_factory,
                dims=config["complexity_dims"],
                seeds=[base_seed + 1000 + i for i in range(comp_n_seeds)],
                fixed_steps=int(comp_params.get("fixed_steps", 100)),
                measure_time_to_tol=bool(comp_params.get("measure_time_to_tol", False)),
                theoretical_orders=theo_orders,
                problem_kind_label="quadratic",
            )
            save_complexity_tables(sweep_res, tables_dir, prefix="complexity")
            logs.append("[OK] Wrote complexity_raw.csv, complexity_summary.csv, complexity_slopes.csv.")
            try:
                plot_complexity_loglog(
                    sweep_res["aggregated_rows"],
                    sweep_res["slope_rows"],
                    figures_dir / "H7_complexity_loglog.png",
                )
                logs.append("[OK] Saved figure results/figures/H7_complexity_loglog.png.")
            except ImportError:
                logs.append("[SKIP] matplotlib not installed; skipping H7.")

    # --- H4: Anh huong do thua du lieu logistic ---
    if optimizers:
        logit_cases = [c for c in cases if c["problem"]["name"].startswith("logistic_")]
        if logit_cases:
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                fig, axes = plt.subplots(1, len(logit_cases), figsize=(5.8 * len(logit_cases), 4.2), squeeze=False)
                for ax, lcase in zip(axes[0], logit_cases):
                    plot_cfg = deepcopy(case_config(lcase, config))
                    plot_cfg["record_history"] = True
                    x0_l = tao_diem_khoi_tao(lcase["dim"], base_seed + 1000, lcase["init_scale"])
                    for opt_name, opt_fn in optimizers.items():
                        res_l = opt_fn(lcase["problem"], x0_l, plot_cfg, seed=base_seed + 1000)
                        hist_l = res_l.get("history")
                        if hist_l:
                            ax.semilogy(hist_l["iter"], np.maximum(hist_l["rel_err"], 1e-16), label=opt_name.upper())
                    ax.axhline(float(config["tol_rel"]), color="gray", linestyle="--", linewidth=1)
                    ax.set_title(f"Sparsity = {lcase['problem']['actual_sparsity']:.1%}")
                    ax.set_xlabel("Iteration")
                    ax.set_ylabel("Relative error")
                    ax.grid(True, which="both", linestyle=":", alpha=0.55)
                    ax.legend(fontsize=8.5)
                fig.suptitle("H4. Hoi tu tren hoi quy logistic L2 theo do thua du lieu")
                fig.tight_layout()
                fig.savefig(figures_dir / "H4_logistic_sparsity.png", dpi=150)
                plt.close(fig)
                logs.append("[OK] Saved figure results/figures/H4_logistic_sparsity.png.")
            except ImportError:
                logs.append("[SKIP] matplotlib not installed; skipping H4.")

    total_s = time.perf_counter() - t_start
    logs.append(f"[DONE] Total runtime: {total_s:.3f}s")

    run_log_path.parent.mkdir(parents=True, exist_ok=True)
    run_log_path.write_text("\n".join(logs) + "\n", encoding="utf-8")

    for line in logs:
        print(line)


if __name__ == "__main__":
    chay_chinh()
