"""Phan tich do phuc tap thuc nghiem (E8): quet kich co, hoi quy log-log va ve hinh H7."""

import csv
import math
from pathlib import Path

import numpy as np

from src.analysis.memory import measure_optimizers_on_problem
from src.experiments.benchmark import benchmark_optimizers_on_problem

# Bac do phuc tap ly thuyet theo ho bai toan
THEORETICAL_ORDERS = {
    "quadratic": {
        "time_per_step_s": 2.0,
        "grad_time_per_step_s": 2.0,
        "update_overhead_per_step_s": 1.0,
        "algo_state_theory_bytes": 1.0,
        "algo_peak_bytes": 1.0,
        "problem_core_data_bytes": 2.0,
        "total_core_plus_algo_bytes": 2.0,
    },
    "tiny_gradient": {
        "time_per_step_s": 1.0,
        "grad_time_per_step_s": 1.0,
        "update_overhead_per_step_s": 1.0,
        "algo_state_theory_bytes": 1.0,
        "algo_peak_bytes": 1.0,
        "problem_core_data_bytes": 1.0,
        "total_core_plus_algo_bytes": 1.0,
    },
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


def fit_loglog_slope(dims, values, theoretical_order=None):
    """Hoi quy OLS tren thang log-log: ln(y) = a + p * ln(d) + eps."""
    d_arr = np.asarray(dims, dtype=np.float64)
    y_arr = np.asarray(values, dtype=np.float64)
    mask = (d_arr > 0) & (y_arr > 0) & np.isfinite(d_arr) & np.isfinite(y_arr)
    d_ok, y_ok = d_arr[mask], y_arr[mask]
    n_pts = int(d_ok.size)
    n_unique = int(np.unique(d_ok).size)
    theo = float(theoretical_order) if theoretical_order is not None else float("nan")

    if n_pts < 2 or n_unique < 2:
        return {
            "n_points": n_pts, "n_unique_dims": n_unique, "meets_min_4_dims": False,
            "slope": float("nan"), "intercept": float("nan"), "scale_c": float("nan"),
            "r2": float("nan"), "se_slope": float("nan"),
            "theoretical_order": theo, "slope_diff": float("nan"),
        }

    u, v = np.log(d_ok), np.log(y_ok)
    du, dv = u - np.mean(u), v - np.mean(v)
    s_uu, s_uv, s_vv = float(du @ du), float(du @ dv), float(dv @ dv)

    slope = s_uv / s_uu
    intercept = float(np.mean(v) - slope * np.mean(u))
    ss_res = float(np.sum((v - (intercept + slope * u)) ** 2))
    r2 = max(0.0, min(1.0, 1.0 - ss_res / s_vv)) if s_vv > 0 else (1.0 if ss_res == 0 else 0.0)
    se_slope = math.sqrt((ss_res / (n_pts - 2)) / s_uu) if n_pts > 2 else float("nan")

    return {
        "n_points": n_pts,
        "n_unique_dims": n_unique,
        "meets_min_4_dims": n_unique >= 4,
        "slope": float(slope),
        "intercept": intercept,
        "scale_c": float(math.exp(intercept)),
        "r2": float(r2),
        "se_slope": float(se_slope),
        "theoretical_order": theo,
        "slope_diff": float(slope - theo) if math.isfinite(theo) else float("nan"),
    }


def build_default_problem_factory(problem_kind="quadratic", config=None):
    """Tao ham sinh bai toan theo (dim, seed) tu src/problems/ kem bac ly thuyet."""
    prob_cfg = (config or {}).get("problems", {})
    kind = str(problem_kind).strip().lower()

    if kind == "quadratic":
        from src.problems.quadratic import tao_bai_toan_bac_hai
        q_cfg = prob_cfg.get("quadratic", {})
        kappas = q_cfg.get("condition_numbers", [100.0])
        kappa = 100.0 if (100 in kappas or 100.0 in kappas) else float(max(kappas))
        rot_mode = str(q_cfg.get("rotation_mode", "givens"))
        return (
            lambda d, s: tao_bai_toan_bac_hai(dim=int(d), kappa=kappa, angle_deg=0.0, seed=int(s), rotation_mode=rot_mode),
            dict(THEORETICAL_ORDERS["quadratic"]),
        )
    if kind == "tiny_gradient":
        from src.problems.tiny_gradient import tao_bai_toan_gradient_nho
        delta = float(prob_cfg.get("tiny_gradient", {}).get("deltas", [1e-6])[0])
        return (
            lambda d, s: tao_bai_toan_gradient_nho(dim=int(d), delta=delta, n_small=int(d) // 2, seed=int(s)),
            dict(THEORETICAL_ORDERS["tiny_gradient"]),
        )
    if kind == "logistic":
        from src.problems.logistic import tao_bai_toan_logistic
        l_cfg = prob_cfg.get("logistic", {})
        n_samples = int(l_cfg.get("n_samples", 1000))
        sp = float(l_cfg.get("sparsities", [0.80])[0])
        l2 = float(l_cfg.get("l2_reg", 0.01))
        return (
            lambda d, s: tao_bai_toan_logistic(n_samples=n_samples, dim=int(d), sparsity=sp, l2_reg=l2, seed=int(s)),
            dict(THEORETICAL_ORDERS["logistic"]),
        )
    raise ValueError(f"Ho bai toan khong hop le: {problem_kind!r}")


def run_complexity_sweep(
    optimizers,
    config,
    *,
    problem_factory,
    dims=None,
    seeds=None,
    fixed_steps=200,
    measure_time_to_tol=True,
    theoretical_orders=None,
    problem_kind_label="quadratic",
):
    """Quet cac kich co d, do thoi gian/bo nho va uoc luong do doc log-log."""
    dim_list = sorted({int(d) for d in (dims or config.get("complexity_dims", [64, 128, 256, 512]))})
    base_seed = int(config.get("seed", 42))
    seed_list = [int(s) for s in seeds] if seeds is not None else [base_seed + 2000 + i for i in range(5)]
    init_scale = float(config.get("init_scale", 1.0))
    theo_map = dict(theoretical_orders or THEORETICAL_ORDERS.get(problem_kind_label, {}))

    raw_rows = []
    for dim in dim_list:
        for run_seed in seed_list:
            prob = problem_factory(dim, run_seed)
            x0 = init_scale * np.random.default_rng(run_seed + 10000 + dim).standard_normal(dim)

            t_rows = benchmark_optimizers_on_problem(
                optimizers, prob, x0, config, seed=run_seed, mode="fixed_steps", fixed_steps=fixed_steps
            )
            m_rows = {
                r["optimizer"]: r
                for r in measure_optimizers_on_problem(
                    optimizers, prob, x0, config, seed=run_seed, mode="fixed_steps", fixed_steps=fixed_steps
                )
            }
            tol_rows = {}
            if measure_time_to_tol:
                tol_rows = {
                    r["optimizer"]: r
                    for r in benchmark_optimizers_on_problem(
                        optimizers, prob, x0, config, seed=run_seed,
                        mode="time_to_tol", n_repeats=3, measure_grad_cost=False,
                    )
                }

            for tr in t_rows:
                name = tr["optimizer"]
                mr, tolr = m_rows[name], tol_rows.get(name)
                raw_rows.append({
                    "problem_kind": problem_kind_label,
                    "optimizer": name,
                    "dim": dim,
                    "seed": run_seed,
                    "time_per_step_s": tr["time_per_step_s"],
                    "grad_time_per_step_s": tr["grad_time_per_step_s"],
                    "update_overhead_per_step_s": tr["update_overhead_per_step_s"],
                    "grad_share_pct": tr["grad_share_pct"],
                    "algo_state_theory_bytes": mr["algo_state_theory_bytes"],
                    "algo_peak_bytes": mr["algo_peak_bytes"],
                    "problem_core_data_bytes": mr["problem_core_data_bytes"],
                    "total_core_plus_algo_bytes": mr["total_core_plus_algo_bytes"],
                    "tol_median_s": tolr["median_s"] if tolr else float("nan"),
                })

    metrics = [
        "time_per_step_s", "grad_time_per_step_s", "update_overhead_per_step_s",
        "algo_state_theory_bytes", "algo_peak_bytes",
        "problem_core_data_bytes", "total_core_plus_algo_bytes",
    ]
    if measure_time_to_tol:
        metrics.append("tol_median_s")

    # Gom trung vi + IQR theo (thuat toan, dim)
    aggregated_rows = []
    for name in optimizers:
        for dim in dim_list:
            sub = [r for r in raw_rows if r["optimizer"] == name and r["dim"] == dim]
            agg = {"problem_kind": problem_kind_label, "optimizer": name, "dim": dim, "n_seeds": len(sub)}
            for m in metrics:
                vals = np.asarray([r[m] for r in sub], dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    q25, med, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
                    agg[f"{m}_median"], agg[f"{m}_iqr"] = float(med), float(q75 - q25)
                else:
                    agg[f"{m}_median"], agg[f"{m}_iqr"] = float("nan"), float("nan")
            aggregated_rows.append(agg)

    # Hoi quy do doc log-log cho tung (thuat toan, dai luong)
    slope_rows = []
    for name in optimizers:
        sub = sorted([r for r in aggregated_rows if r["optimizer"] == name], key=lambda r: r["dim"])
        d_vals = [r["dim"] for r in sub]
        for m in metrics:
            fit = fit_loglog_slope(d_vals, [r[f"{m}_median"] for r in sub], theoretical_order=theo_map.get(m))
            slope_rows.append({"problem_kind": problem_kind_label, "optimizer": name, "metric": m, **fit})

    return {
        "problem_kind": problem_kind_label,
        "dims": dim_list,
        "seeds": seed_list,
        "fixed_steps": fixed_steps,
        "raw_rows": raw_rows,
        "aggregated_rows": aggregated_rows,
        "slope_rows": slope_rows,
    }


def plot_complexity_loglog(aggregated_rows, slope_rows, out_path, title=None):
    """Ve va luu hinh H7: Do thi log-log cua thoi gian va bo nho theo kich co d."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opt_names = list(dict.fromkeys(r["optimizer"] for r in aggregated_rows))
    panels = [
        ("time_per_step_s", "Thoi gian moi buoc (us)", 1e6, "Thoi gian moi buoc"),
        ("algo_peak_bytes", "Bo nho dinh thuat toan (KB)", 1.0 / 1024.0, "Bo nho trang thai & tam"),
        ("total_core_plus_algo_bytes", "Tong bo nho loi + TT (KB)", 1.0 / 1024.0, "Tong bo nho bai toan"),
    ]
    slope_lookup = {(r["optimizer"], r["metric"]): r for r in slope_rows}
    markers = ["o", "s", "^", "D"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    for ax, (metric, ylabel, y_scale, subtitle) in zip(axes, panels):
        anchor_y, all_dims = [], []
        for idx, name in enumerate(opt_names):
            sub = sorted([r for r in aggregated_rows if r["optimizer"] == name], key=lambda r: r["dim"])
            d_ok = np.asarray([r["dim"] for r in sub], dtype=np.float64)
            y_ok = np.asarray([r[f"{metric}_median"] for r in sub], dtype=np.float64) * y_scale
            mask = (d_ok > 0) & (y_ok > 0) & np.isfinite(y_ok)
            if not np.any(mask):
                continue
            d_ok, y_ok = d_ok[mask], y_ok[mask]
            all_dims.extend(d_ok.tolist())
            anchor_y.append(float(y_ok[0]))

            sr = slope_lookup.get((name, metric))
            p_hat = sr["slope"] if sr else float("nan")
            r2 = sr["r2"] if sr else float("nan")
            lbl = f"{name.upper()} ($\\hat{{p}}={p_hat:.2f}$, $R^2={r2:.3f}$)" if math.isfinite(p_hat) else name.upper()
            line = ax.loglog(d_ok, y_ok, marker=markers[idx % 4], linewidth=1.6, markersize=5.5, label=lbl)[0]
            if sr and math.isfinite(p_hat) and math.isfinite(sr["scale_c"]):
                d_grid = np.geomspace(d_ok.min(), d_ok.max(), 40)
                ax.loglog(d_grid, sr["scale_c"] * (d_grid ** p_hat) * y_scale, ":", color=line.get_color(), alpha=0.8)

        if all_dims and anchor_y:
            d_min, d_max = min(all_dims), max(all_dims)
            d_ref = np.geomspace(d_min, d_max, 40)
            y0 = float(np.median(anchor_y))
            ax.loglog(d_ref, y0 * (d_ref / d_min), "--", color="gray", linewidth=1.0, label=r"Tham chieu $O(d)$")
            ax.loglog(d_ref, y0 * (d_ref / d_min) ** 2, "-.", color="dimgray", linewidth=1.0, label=r"Tham chieu $O(d^2)$")

        ax.set_xlabel("Kich co bai toan $d$ (thang log)")
        ax.set_ylabel(ylabel)
        ax.set_title(subtitle)
        ax.grid(True, which="both", linestyle=":", alpha=0.55)
        ax.legend(fontsize=7.5)

    fig.suptitle(title or "H7. Do thi log-log cua thoi gian va bo nho theo kich co bai toan", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_complexity_tables(sweep_result, tables_dir, prefix="complexity"):
    """Luu 3 bang CSV (raw, summary, slopes) vao thu muc results/tables/."""
    base = Path(tables_dir)
    base.mkdir(parents=True, exist_ok=True)
    saved = {}
    for key, suffix in (("raw_rows", "raw"), ("aggregated_rows", "summary"), ("slope_rows", "slopes")):
        rows = sweep_result.get(key)
        if not rows:
            continue
        out_path = base / f"{prefix}_{suffix}.csv"
        cols = list(rows[0].keys())
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: ("" if isinstance(r.get(k), float) and math.isnan(r[k]) else r.get(k, "")) for k in cols})
        saved[suffix] = out_path
    return saved