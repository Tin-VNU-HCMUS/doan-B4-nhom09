"""Phan tich do phuc tap thuc nghiem: quet kich co, hoi quy log-log va ve hinh.

- Quet it nhat 4 kich co tu config['complexity_dims'] (vd. [64, 128, 256, 512]).
- Co dinh so vong lap khi do chi phi moi buoc (time_per_step_s, algo_peak_bytes,
  total_core_plus_algo_bytes), va do rieng thoi gian dat nguong sai so (time_to_tol).
- Uoc luong do doc p_hat tren thang log-log: log(y) = a + p * log(d) + eps.
- Xuat bang CSV vao results/tables/ va ve hinh vao results/figures/.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.analysis.memory import measure_optimizers_on_problem
from src.experiments.benchmark import benchmark_optimizers_on_problem


DEFAULT_COMPLEXITY_CFG: Dict[str, Any] = {
    "dims": [64, 128, 256, 512],
    "num_seeds": 5,
    "fixed_steps": 200,
    "n_warmup": 1,
    "n_repeats_time": 5,
    "n_repeats_mem": 3,
    "n_repeats_tol": 3,
    "measure_time_to_tol": True,
}

# Bac do phuc tap ly thuyet mac dinh theo ho bai toan
THEORETICAL_ORDERS_BY_KIND: Dict[str, Dict[str, float]] = {
    # Bai toan bac hai ma tran dac (A @ x - b): gradient O(d^2), trang thai thuat toan O(d)
    "quadratic": {
        "time_per_step_s": 2.0,
        "grad_time_per_step_s": 2.0,
        "update_overhead_per_step_s": 1.0,
        "algo_state_theory_bytes": 1.0,
        "algo_peak_bytes": 1.0,
        "problem_core_data_bytes": 2.0,
        "total_core_plus_algo_bytes": 2.0,
    },
    # Bai toan gradient nho (duong cheo dang vector): ca gradient va bo nho deu O(d)
    "tiny_gradient": {
        "time_per_step_s": 1.0,
        "grad_time_per_step_s": 1.0,
        "update_overhead_per_step_s": 1.0,
        "algo_state_theory_bytes": 1.0,
        "algo_peak_bytes": 1.0,
        "problem_core_data_bytes": 1.0,
        "total_core_plus_algo_bytes": 1.0,
    },
    # Logistic giu co dinh n_samples, quet dim: X la (n x d) => O(d) theo dim
    "logistic": {
        "time_per_step_s": 1.0,
        "grad_time_per_step_s": 1.0,
        "update_overhead_per_step_s": 1.0,
        "algo_state_theory_bytes": 1.0,
        "algo_peak_bytes": 1.0,
        "problem_core_data_bytes": 1.0,
        "total_core_plus_algo_bytes": 1.0,
    },
}


def fit_loglog_slope(
    dims: Sequence[float],
    values: Sequence[float],
    *,
    theoretical_order: Optional[float] = None,
) -> Dict[str, Any]:
    """Uoc luong bac tang truong p_hat bang hoi quy OLS tren thang log-log.

    Mo hinh: ln(y_i) = a + p * ln(d_i) + eps_i  <=>  y_hat(d) = exp(a) * d^p.
    Chi giu cac cap (d_i, y_i) duong va huu han.
    """
    d_arr = np.asarray(dims, dtype=np.float64)
    y_arr = np.asarray(values, dtype=np.float64)
    if d_arr.shape != y_arr.shape:
        raise ValueError(f"dims ({d_arr.shape}) va values ({y_arr.shape}) phai cung kich thuoc.")

    mask = (d_arr > 0.0) & (y_arr > 0.0) & np.isfinite(d_arr) & np.isfinite(y_arr)
    d_valid = d_arr[mask]
    y_valid = y_arr[mask]
    n_pts = int(d_valid.size)
    n_unique_dims = int(np.unique(d_valid).size)

    if n_pts < 2 or n_unique_dims < 2:
        return {
            "n_points": n_pts,
            "n_unique_dims": n_unique_dims,
            "meets_min_4_dims": False,
            "slope": float("nan"),
            "intercept": float("nan"),
            "scale_c": float("nan"),
            "r2": float("nan"),
            "se_slope": float("nan"),
            "theoretical_order": (
                float(theoretical_order) if theoretical_order is not None else float("nan")
            ),
            "slope_diff": float("nan"),
        }

    u = np.log(d_valid)
    v = np.log(y_valid)
    u_mean = float(np.mean(u))
    v_mean = float(np.mean(v))
    du = u - u_mean
    dv = v - v_mean

    s_uu = float(np.dot(du, du))
    s_uv = float(np.dot(du, dv))
    s_vv = float(np.dot(dv, dv))

    slope = s_uv / s_uu
    intercept = v_mean - slope * u_mean
    v_hat = intercept + slope * u
    resid = v - v_hat
    ss_res = float(np.dot(resid, resid))

    if s_vv > 0.0:
        r2 = max(0.0, min(1.0, 1.0 - ss_res / s_vv))
    else:
        r2 = 1.0 if ss_res == 0.0 else 0.0

    se_slope = (
        math.sqrt((ss_res / float(n_pts - 2)) / s_uu) if n_pts > 2 and s_uu > 0.0 else float("nan")
    )
    theo_val = float(theoretical_order) if theoretical_order is not None else float("nan")
    slope_diff = slope - theo_val if math.isfinite(theo_val) else float("nan")

    return {
        "n_points": n_pts,
        "n_unique_dims": n_unique_dims,
        "meets_min_4_dims": n_unique_dims >= 4,
        "slope": float(slope),
        "intercept": float(intercept),
        "scale_c": float(math.exp(intercept)),
        "r2": float(r2),
        "se_slope": float(se_slope),
        "theoretical_order": theo_val,
        "slope_diff": float(slope_diff),
    }


def build_default_problem_factory(
    problem_kind: str = "quadratic",
    config: Optional[Mapping[str, Any]] = None,
) -> Tuple[Callable[[int, int], Dict[str, Any]], Dict[str, float]]:
    """Tao ham sinh bai toan theo kich co (dim, seed) tu src/problems/."""
    cfg = config or {}
    prob_cfg = cfg.get("problems", {}) if isinstance(cfg, Mapping) else {}
    kind = str(problem_kind).strip().lower()

    if kind == "quadratic":
        from src.problems.quadratic import tao_bai_toan_bac_hai

        q_cfg = prob_cfg.get("quadratic", {})
        kappas = q_cfg.get("condition_numbers", [100.0])
        # Chon kappa trung binh/lon trong cau hinh (mac dinh 100.0 neu co, khong thi max)
        kappa = 100.0 if 100 in kappas or 100.0 in kappas else float(max(kappas))
        rot_mode = str(q_cfg.get("rotation_mode", "givens"))

        def _factory(dim: int, seed: int) -> Dict[str, Any]:
            return tao_bai_toan_bac_hai(
                dim=int(dim),
                kappa=kappa,
                angle_deg=0.0,
                seed=int(seed),
                rotation_mode=rot_mode,
            )

        return _factory, dict(THEORETICAL_ORDERS_BY_KIND["quadratic"])

    if kind == "tiny_gradient":
        from src.problems.tiny_gradient import tao_bai_toan_gradient_nho

        t_cfg = prob_cfg.get("tiny_gradient", {})
        deltas = t_cfg.get("deltas", [1e-6])
        delta = float(deltas[0])

        def _factory(dim: int, seed: int) -> Dict[str, Any]:
            return tao_bai_toan_gradient_nho(
                dim=int(dim),
                delta=delta,
                n_small=int(dim) // 2,
                seed=int(seed),
            )

        return _factory, dict(THEORETICAL_ORDERS_BY_KIND["tiny_gradient"])

    if kind == "logistic":
        from src.problems.logistic import tao_bai_toan_logistic

        l_cfg = prob_cfg.get("logistic", {})
        ref_cfg = cfg.get("reference", {}) if isinstance(cfg, Mapping) else {}
        n_samples = int(l_cfg.get("n_samples", 1000))
        sparsities = l_cfg.get("sparsities", [0.80])
        sparsity = float(sparsities[0])
        l2_reg = float(l_cfg.get("l2_reg", 0.01))
        ftol = float(ref_cfg.get("ftol", 0.0))
        gtol = float(ref_cfg.get("gtol", 1e-12))
        ref_max_iter = int(ref_cfg.get("max_iter", 1000))

        def _factory(dim: int, seed: int) -> Dict[str, Any]:
            return tao_bai_toan_logistic(
                n_samples=n_samples,
                dim=int(dim),
                sparsity=sparsity,
                l2_reg=l2_reg,
                seed=int(seed),
                ftol=ftol,
                gtol=gtol,
                ref_max_iter=ref_max_iter,
            )

        return _factory, dict(THEORETICAL_ORDERS_BY_KIND["logistic"])

    raise ValueError(
        f"problem_kind phai thuoc ('quadratic', 'tiny_gradient', 'logistic'), nhan duoc {problem_kind!r}."
    )


def _resolve_complexity_params(
    config: Mapping[str, Any],
    *,
    dims: Optional[Sequence[int]] = None,
    seeds: Optional[Sequence[int]] = None,
    fixed_steps: Optional[int] = None,
    measure_time_to_tol: Optional[bool] = None,
) -> Dict[str, Any]:
    """Doc tham so quet do phuc tap tu config.yaml (ho tro config['complexity_dims'] va config['complexity'])."""
    ccfg = config.get("complexity", {})
    if not isinstance(ccfg, Mapping):
        ccfg = {}
    bcfg = config.get("benchmark", {})
    if not isinstance(bcfg, Mapping):
        bcfg = {}
    mcfg = config.get("memory", {})
    if not isinstance(mcfg, Mapping):
        mcfg = {}

    raw_dims = (
        dims
        if dims is not None
        else ccfg.get("dims", config.get("complexity_dims", DEFAULT_COMPLEXITY_CFG["dims"]))
    )
    dim_list = sorted({int(d) for d in raw_dims})
    if len(dim_list) < 2 or any(d < 1 for d in dim_list):
        raise ValueError(f"Can it nhat 2 kich co duong de hoi quy log-log, nhan duoc {dim_list}.")

    if seeds is not None:
        seed_list = [int(s) for s in seeds]
    else:
        base_seed = int(config.get("seed", 42))
        n_seeds = int(
            ccfg.get(
                "num_seeds",
                config.get("num_seeds", DEFAULT_COMPLEXITY_CFG["num_seeds"]),
            )
        )
        seed_list = [base_seed + 2000 + i for i in range(max(1, n_seeds))]

    steps_val = int(
        fixed_steps
        if fixed_steps is not None
        else ccfg.get(
            "fixed_steps",
            bcfg.get("fixed_steps", DEFAULT_COMPLEXITY_CFG["fixed_steps"]),
        )
    )
    tol_flag = bool(
        measure_time_to_tol
        if measure_time_to_tol is not None
        else ccfg.get("measure_time_to_tol", DEFAULT_COMPLEXITY_CFG["measure_time_to_tol"])
    )

    return {
        "dims": dim_list,
        "seeds": seed_list,
        "fixed_steps": steps_val,
        "n_warmup": int(
            ccfg.get("n_warmup", bcfg.get("n_warmup", DEFAULT_COMPLEXITY_CFG["n_warmup"]))
        ),
        "n_repeats_time": int(
            ccfg.get(
                "n_repeats_time",
                bcfg.get("n_repeats", DEFAULT_COMPLEXITY_CFG["n_repeats_time"]),
            )
        ),
        "n_repeats_mem": int(
            ccfg.get(
                "n_repeats_mem",
                mcfg.get("n_repeats", DEFAULT_COMPLEXITY_CFG["n_repeats_mem"]),
            )
        ),
        "n_repeats_tol": int(
            ccfg.get("n_repeats_tol", DEFAULT_COMPLEXITY_CFG["n_repeats_tol"])
        ),
        "measure_time_to_tol": tol_flag,
        "init_scale": float(config.get("init_scale", 1.0)),
    }


def _median_and_iqr(values: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return float(med), float(q75 - q25)


def run_complexity_sweep(
    optimizers: Mapping[str, Callable[..., Dict[str, Any]]],
    config: Mapping[str, Any],
    *,
    problem_factory: Callable[[int, int], Dict[str, Any]],
    dims: Optional[Sequence[int]] = None,
    seeds: Optional[Sequence[int]] = None,
    fixed_steps: Optional[int] = None,
    measure_time_to_tol: Optional[bool] = None,
    theoretical_orders: Optional[Mapping[str, float]] = None,
    problem_kind_label: str = "quadratic",
    batch_indices_factory: Optional[Callable[[Dict[str, Any], int], Sequence[Any]]] = None,
) -> Dict[str, Any]:
    """Chay thi nghiem quet kich co cho nhieu thuat toan va tinh do doc log-log."""
    if not optimizers:
        raise ValueError("optimizers khong duoc rong.")

    params = _resolve_complexity_params(
        config,
        dims=dims,
        seeds=seeds,
        fixed_steps=fixed_steps,
        measure_time_to_tol=measure_time_to_tol,
    )
    theo_map = dict(
        theoretical_orders
        if theoretical_orders is not None
        else THEORETICAL_ORDERS_BY_KIND.get(problem_kind_label, {})
    )

    raw_rows: List[Dict[str, Any]] = []
    for dim in params["dims"]:
        for run_seed in params["seeds"]:
            problem = problem_factory(dim, run_seed)
            rng_x0 = np.random.default_rng(run_seed + 10000 + dim)
            x0 = params["init_scale"] * rng_x0.standard_normal(dim).astype(np.float64)
            batches = (
                batch_indices_factory(problem, run_seed)
                if batch_indices_factory is not None
                else None
            )

            # 1. Do chi phi moi buoc (co dinh fixed_steps vong lap)
            time_rows = benchmark_optimizers_on_problem(
                optimizers=optimizers,
                objective=problem,
                x0=x0,
                config=config,
                seed=run_seed,
                batch_indices=batches,
                mode="fixed_steps",
                fixed_steps=params["fixed_steps"],
                n_warmup=params["n_warmup"],
                n_repeats=params["n_repeats_time"],
                measure_grad_cost=True,
            )

            # 2. Do bo nho dinh & phan tach du lieu vs trang thai thuat toan
            mem_rows = measure_optimizers_on_problem(
                optimizers=optimizers,
                objective=problem,
                x0=x0,
                config=config,
                seed=run_seed,
                batch_indices=batches,
                mode="fixed_steps",
                fixed_steps=params["fixed_steps"],
                n_warmup=params["n_warmup"],
                n_repeats=params["n_repeats_mem"],
            )

            # 3. Do rieng thoi gian dat nguong sai so (time_to_tol)
            tol_by_opt: Dict[str, Dict[str, Any]] = {}
            if params["measure_time_to_tol"]:
                tol_rows = benchmark_optimizers_on_problem(
                    optimizers=optimizers,
                    objective=problem,
                    x0=x0,
                    config=config,
                    seed=run_seed,
                    batch_indices=batches,
                    mode="time_to_tol",
                    n_warmup=params["n_warmup"],
                    n_repeats=params["n_repeats_tol"],
                    measure_grad_cost=False,
                )
                tol_by_opt = {r["optimizer"]: r for r in tol_rows}

            mem_by_opt = {r["optimizer"]: r for r in mem_rows}
            for t_row in time_rows:
                opt_name = t_row["optimizer"]
                m_row = mem_by_opt[opt_name]
                tol_row = tol_by_opt.get(opt_name)

                raw_rows.append(
                    {
                        "problem_kind": problem_kind_label,
                        "problem_name": t_row["problem_name"],
                        "optimizer": opt_name,
                        "dim": int(dim),
                        "seed": int(run_seed),
                        "dtype": t_row["dtype"],
                        "fixed_steps_executed": int(t_row["n_iter"]),
                        "fixed_steps_status": t_row["status"],
                        "fixed_median_s": float(t_row["median_s"]),
                        "fixed_iqr_s": float(t_row["iqr_s"]),
                        "time_per_step_s": float(t_row["time_per_step_s"]),
                        "grad_time_per_step_s": float(t_row["grad_time_per_step_s"]),
                        "update_overhead_per_step_s": float(t_row["update_overhead_per_step_s"]),
                        "grad_share_pct": float(t_row["grad_share_pct"]),
                        "algo_state_theory_bytes": int(m_row["algo_state_theory_bytes"]),
                        "algo_peak_bytes": int(m_row["algo_peak_bytes"]),
                        "algo_overhead_bytes": int(m_row["algo_overhead_bytes"]),
                        "problem_core_data_bytes": int(m_row["problem_core_data_bytes"]),
                        "total_core_plus_algo_bytes": int(m_row["total_core_plus_algo_bytes"]),
                        "peak_ratio_vs_sgd": float(m_row["peak_ratio_vs_sgd"]),
                        "tol_median_s": (
                            float(tol_row["median_s"]) if tol_row is not None else float("nan")
                        ),
                        "tol_n_iter": int(tol_row["n_iter"]) if tol_row is not None else -1,
                        "tol_status": str(tol_row["status"]) if tol_row is not None else "",
                        "tol_rel_err": (
                            float(tol_row["rel_err"]) if tol_row is not None else float("nan")
                        ),
                    }
                )

    # Tong hop trung vi + IQR theo tung cap (optimizer, dim)
    opt_names = list(optimizers.keys())
    aggregated_rows: List[Dict[str, Any]] = []
    agg_metrics = (
        "time_per_step_s",
        "grad_time_per_step_s",
        "update_overhead_per_step_s",
        "grad_share_pct",
        "algo_state_theory_bytes",
        "algo_peak_bytes",
        "problem_core_data_bytes",
        "total_core_plus_algo_bytes",
        "tol_median_s",
        "tol_n_iter",
    )

    for opt_name in opt_names:
        for dim in params["dims"]:
            sub = [r for r in raw_rows if r["optimizer"] == opt_name and r["dim"] == dim]
            if not sub:
                continue
            agg: Dict[str, Any] = {
                "problem_kind": problem_kind_label,
                "optimizer": opt_name,
                "dim": int(dim),
                "n_seeds": len(sub),
                "dtype": sub[0]["dtype"],
            }
            for metric in agg_metrics:
                vals = [
                    float(r[metric])
                    for r in sub
                    if metric != "tol_n_iter" or int(r[metric]) >= 0
                ]
                med, iqr = _median_and_iqr(vals)
                agg[f"{metric}_median"] = med
                agg[f"{metric}_iqr"] = iqr

            if params["measure_time_to_tol"]:
                n_conv = sum(1 for r in sub if r["tol_status"] == "converged")
                agg["tol_converged_rate"] = float(n_conv) / float(len(sub))
            else:
                agg["tol_converged_rate"] = float("nan")

            aggregated_rows.append(agg)

    # Hoi quy do doc log-log theo kich co d cho tung thuat toan va dai luong
    slope_metrics = [
        "time_per_step_s",
        "grad_time_per_step_s",
        "update_overhead_per_step_s",
        "algo_state_theory_bytes",
        "algo_peak_bytes",
        "problem_core_data_bytes",
        "total_core_plus_algo_bytes",
    ]
    if params["measure_time_to_tol"]:
        slope_metrics.append("tol_median_s")

    slope_rows: List[Dict[str, Any]] = []
    for opt_name in opt_names:
        sub_agg = sorted(
            [r for r in aggregated_rows if r["optimizer"] == opt_name],
            key=lambda r: r["dim"],
        )
        d_vals = [float(r["dim"]) for r in sub_agg]
        for metric in slope_metrics:
            y_vals = [float(r[f"{metric}_median"]) for r in sub_agg]
            fit = fit_loglog_slope(
                d_vals,
                y_vals,
                theoretical_order=theo_map.get(metric),
            )
            slope_rows.append(
                {
                    "problem_kind": problem_kind_label,
                    "optimizer": opt_name,
                    "metric": metric,
                    **fit,
                }
            )

    return {
        "problem_kind": problem_kind_label,
        "dims": params["dims"],
        "seeds": params["seeds"],
        "fixed_steps": params["fixed_steps"],
        "raw_rows": raw_rows,
        "aggregated_rows": aggregated_rows,
        "slope_rows": slope_rows,
    }


def _find_slope_row(
    slope_rows: Sequence[Mapping[str, Any]],
    optimizer: str,
    metric: str,
) -> Optional[Mapping[str, Any]]:
    for r in slope_rows:
        if r.get("optimizer") == optimizer and r.get("metric") == metric:
            return r
    return None


def plot_complexity_loglog(
    aggregated_rows: Sequence[Mapping[str, Any]],
    slope_rows: Sequence[Mapping[str, Any]],
    out_path: str | Path,
    *,
    time_metric: str = "time_per_step_s",
    memory_metric: str = "total_core_plus_algo_bytes",
    show_algo_memory_subplot: bool = True,
    title: Optional[str] = None,
) -> Path:
    """Ve va luu hinh: Do thi log-log cua thoi gian va bo nho theo kich co d.

    Neu show_algo_memory_subplot=True: ve 3 panel ngang de nhin tach bach:
      (1) Thoi gian moi buoc T_step(d)
      (2) Bo nho dinh rieng thuat toan M_algo(d) [ly thuyet O(d)]
      (3) Tong bo nho du lieu loi + thuat toan M_total(d) [O(d^2) hoac O(d)]
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    opt_names: List[str] = []
    for r in aggregated_rows:
        name = str(r["optimizer"])
        if name not in opt_names:
            opt_names.append(name)

    panels: List[Tuple[str, str, float, str]] = [
        (time_metric, "Thoi gian moi buoc (us)", 1e6, "Thoi gian moi buoc"),
    ]
    if show_algo_memory_subplot and memory_metric != "algo_peak_bytes":
        panels.append(("algo_peak_bytes", "Bo nho dinh thuat toan (KB)", 1.0 / 1024.0, "Bo nho trang thai & tam"))
        panels.append((memory_metric, "Tong bo nho loi + thuat toan (KB)", 1.0 / 1024.0, "Tong bo nho bai toan"))
    else:
        panels.append((memory_metric, "Bo nho (KB)", 1.0 / 1024.0, "Bo nho theo kich co"))

    n_panels = len(panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.5))
    if n_panels == 1:
        axes = [axes]

    markers = ["o", "s", "^", "D", "v", "P"]

    for ax, (metric, ylabel, y_scale, subtitle) in zip(axes, panels):
        all_dims: List[float] = []
        anchor_y: List[float] = []

        for idx, opt_name in enumerate(opt_names):
            sub = sorted(
                [r for r in aggregated_rows if r["optimizer"] == opt_name],
                key=lambda r: float(r["dim"]),
            )
            d_vals = np.asarray([float(r["dim"]) for r in sub], dtype=np.float64)
            y_med = np.asarray([float(r[f"{metric}_median"]) for r in sub], dtype=np.float64) * y_scale
            mask = (d_vals > 0) & (y_med > 0) & np.isfinite(y_med)
            if not np.any(mask):
                continue

            d_ok = d_vals[mask]
            y_ok = y_med[mask]
            all_dims.extend(d_ok.tolist())
            anchor_y.append(float(y_ok[0]))

            s_row = _find_slope_row(slope_rows, opt_name, metric)
            slope_val = float(s_row["slope"]) if s_row is not None else float("nan")
            r2_val = float(s_row["r2"]) if s_row is not None else float("nan")
            lbl = (
                f"{opt_name.upper()} ($\\hat{{p}}={slope_val:.2f}$, $R^2={r2_val:.3f}$)"
                if math.isfinite(slope_val)
                else opt_name.upper()
            )

            marker = markers[idx % len(markers)]
            line = ax.loglog(d_ok, y_ok, marker=marker, linewidth=1.6, markersize=5.5, label=lbl)[0]

            # Ve duong hoi quy log-log mo hon cung mau
            if s_row is not None and math.isfinite(slope_val) and math.isfinite(float(s_row["scale_c"])):
                d_grid = np.geomspace(float(np.min(d_ok)), float(np.max(d_ok)), 50)
                y_fit = float(s_row["scale_c"]) * (d_grid ** slope_val) * y_scale
                ax.loglog(d_grid, y_fit, linestyle=":", linewidth=1.1, color=line.get_color(), alpha=0.8)

        # Duong tham chieu ly thuyet O(d) va O(d^2) neo tai kich co nho nhat
        if all_dims and anchor_y:
            d_min, d_max = min(all_dims), max(all_dims)
            d_ref = np.geomspace(d_min, d_max, 50)
            y0 = float(np.median(anchor_y))
            ax.loglog(d_ref, y0 * (d_ref / d_min) ** 1.0, "--", color="gray", linewidth=1.0, alpha=0.7, label=r"Tham chieu $O(d)$")
            ax.loglog(d_ref, y0 * (d_ref / d_min) ** 2.0, "-.", color="dimgray", linewidth=1.0, alpha=0.7, label=r"Tham chieu $O(d^2)$")

        ax.set_xlabel("Kich co bai toan $d$ (thang log)")
        ax.set_ylabel(ylabel)
        ax.set_title(subtitle)
        ax.grid(True, which="both", linestyle=":", alpha=0.55)
        ax.legend(fontsize=7.5, loc="best")

    fig.suptitle(title or "H7. Do thi log-log cua thoi gian va bo nho theo kich co bai toan", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _write_dict_csv(rows: Sequence[Mapping[str, Any]], out_path: Path) -> Path:
    if not rows:
        raise ValueError(f"Khong co du lieu de ghi ra {out_path}.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            clean = {
                k: ("" if isinstance(row.get(k), float) and math.isnan(row[k]) else row.get(k, ""))
                for k in fieldnames
            }
            writer.writerow(clean)
    return out_path


def save_complexity_tables(
    sweep_result: Mapping[str, Any],
    tables_dir: str | Path,
    *,
    prefix: str = "complexity",
) -> Dict[str, Path]:
    """Luu 3 bang CSV (raw, summary, slopes) vao thu muc results/tables/."""
    base_dir = Path(tables_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    saved: Dict[str, Path] = {}
    if sweep_result.get("raw_rows"):
        saved["raw"] = _write_dict_csv(sweep_result["raw_rows"], base_dir / f"{prefix}_raw.csv")
    if sweep_result.get("aggregated_rows"):
        saved["summary"] = _write_dict_csv(
            sweep_result["aggregated_rows"], base_dir / f"{prefix}_summary.csv"
        )
    if sweep_result.get("slope_rows"):
        saved["slopes"] = _write_dict_csv(
            sweep_result["slope_rows"], base_dir / f"{prefix}_slopes.csv"
        )
    return saved


METRIC_LABELS: Dict[str, str] = {
    "time_per_step_s": "Thoi gian / buoc (T_step)",
    "grad_time_per_step_s": "Thoi gian tinh grad (T_grad)",
    "update_overhead_per_step_s": "Overhead cap nhat (T_upd)",
    "algo_state_theory_bytes": "Bo nho trang thai ly thuyet",
    "algo_peak_bytes": "Bo nho dinh thuat toan (M_algo)",
    "problem_core_data_bytes": "Bo nho du lieu loi (M_data)",
    "total_core_plus_algo_bytes": "Tong bo nho loi + TT (M_total)",
    "tol_median_s": "Thoi gian dat nguong (T_tol)",
}


def _fmt_num(val: Any, fmt: str) -> str:
    if val is None:
        return "-"
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(fval):
        return "-"
    return format(fval, fmt)


def format_complexity_table(
    slope_rows: Sequence[Mapping[str, Any]],
    *,
    as_markdown: bool = False,
) -> str:
    """Dinh dang bang do doc hoi quy log-log can cot thang hang (hoac Markdown)."""
    headers = ["Thuat toan", "Dai luong do", "p_hat", "Ly thuyet", "Chenh lech", "SE(p)", "R^2"]
    table_rows: List[List[str]] = []

    for r in slope_rows:
        metric = str(r.get("metric", ""))
        label = METRIC_LABELS.get(metric, metric)
        table_rows.append(
            [
                str(r.get("optimizer", "")).upper(),
                label,
                _fmt_num(r.get("slope"), ".3f"),
                _fmt_num(r.get("theoretical_order"), ".2f"),
                _fmt_num(r.get("slope_diff"), "+.3f"),
                _fmt_num(r.get("se_slope"), ".3f"),
                _fmt_num(r.get("r2"), ".4f"),
            ]
        )

    if as_markdown:
        lines = [
            "| " + " | ".join(headers) + " |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in table_rows:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in table_rows)) if table_rows else len(headers[i])
        for i in range(len(headers))
    ]
    aligns = ["<", "<", ">", ">", ">", ">", ">"]

    def _fmt_line(cols: Sequence[str]) -> str:
        return " | ".join(f"{c:{a}{w}}" for c, a, w in zip(cols, aligns, widths))

    sep = "-+-".join("-" * w for w in widths)
    out_lines = [_fmt_line(headers), sep]
    out_lines.extend(_fmt_line(row) for row in table_rows)
    return "\n".join(out_lines)