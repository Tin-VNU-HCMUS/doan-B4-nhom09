"""Do thoi gian thuc te (wall-clock benchmark) va ve hinh H3 cho cac thuat toan toi uu."""

import copy
import gc
import math
import time
from pathlib import Path

import numpy as np


def _chuan_bi_cau_hinh(config, mode="time_to_tol", fixed_steps=200, record_history=False):
    """Tao ban sao config de do sach, khong lam thay doi config goc."""
    cfg = copy.deepcopy(dict(config))
    cfg["record_history"] = bool(record_history)
    if mode == "fixed_steps":
        # Ep tat ca 4 thuat toan chay dung fixed_steps buoc (khong dung som)
        cfg["max_iter"] = int(fixed_steps)
        cfg["tol_rel"] = 0.0
        cfg["stop_on_tol"] = False
        cfg["diverge_factor"] = 1.0e30
    else:
        cfg["stop_on_tol"] = True
    return cfg


def benchmark_gradient_cost(
    objective, x0, n_steps=200, dtype="float64", batch_indices=None, n_warmup=1, n_repeats=5
):
    """Do rieng thoi gian tinh gradient thuan cho 1 buoc (don vi: giay)."""
    x_eval = np.array(x0, dtype=np.dtype(dtype), copy=True)
    use_batch = batch_indices is not None and callable(objective.get("grad_batch"))

    def _chay_grad():
        if use_batch:
            n_b = len(batch_indices)
            for t in range(n_steps):
                objective["grad_batch"](x_eval, batch_indices[t % n_b])
        else:
            grad_fn = objective["grad"]
            for _ in range(n_steps):
                grad_fn(x_eval)

    for _ in range(n_warmup):
        _chay_grad()

    times = []
    for _ in range(n_repeats):
        gc.collect()
        t0 = time.perf_counter()
        _chay_grad()
        times.append(time.perf_counter() - t0)

    return float(np.median(times) / n_steps)


def benchmark_optimizer_run(
    opt_fn,
    objective,
    x0,
    config,
    opt_name=None,
    seed=None,
    batch_indices=None,
    mode="time_to_tol",
    fixed_steps=200,
    n_warmup=1,
    n_repeats=5,
):
    """Do thoi gian 1 thuat toan bang time.perf_counter() co lam nong va do lap."""
    run_cfg = _chuan_bi_cau_hinh(config, mode=mode, fixed_steps=fixed_steps, record_history=False)
    x0_base = np.asarray(x0, dtype=np.float64)

    # Lam nong (bo ket qua lan dau de tranh nhieu cache/BLAS)
    for _ in range(n_warmup):
        opt_fn(objective=objective, x0=x0_base.copy(), config=run_cfg, seed=seed, batch_indices=batch_indices)

    # Do lap (khong bat tracemalloc trong luc do thoi gian)
    times = []
    res = None
    for _ in range(n_repeats):
        x_in = x0_base.copy()
        gc.collect()
        t0 = time.perf_counter()
        res = opt_fn(objective=objective, x0=x_in, config=run_cfg, seed=seed, batch_indices=batch_indices)
        times.append(time.perf_counter() - t0)

    q25, med, q75 = np.percentile(times, [25.0, 50.0, 75.0])
    n_iter = int(res.get("n_iter", 0))
    return {
        "optimizer": str(opt_name or res.get("optimizer", "unknown")),
        "problem_name": str(objective.get("name", "unknown")),
        "dim": int(x0_base.size),
        "mode": mode,
        "dtype": str(res.get("dtype", run_cfg.get("dtype_main", "float64"))),
        "n_iter": n_iter,
        "status": str(res.get("status", "unknown")),
        "rel_err": float(res.get("rel_err", float("nan"))),
        "median_s": float(med),
        "iqr_s": float(q75 - q25),
        "mean_s": float(np.mean(times)),
        "std_s": float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
        "time_per_step_s": float(med / n_iter) if n_iter > 0 else float("nan"),
    }


def benchmark_optimizers_on_problem(
    optimizers,
    objective,
    x0,
    config,
    seed=None,
    batch_indices=None,
    mode="time_to_tol",
    fixed_steps=200,
    n_warmup=1,
    n_repeats=5,
    measure_grad_cost=True,
):
    """Do va so sanh thoi gian nhieu thuat toan tren cung bai toan, tach chi phi gradient."""
    dtype = config.get("dtype", config.get("dtype_main", "float64"))
    g_step = float("nan")
    if measure_grad_cost:
        g_steps = fixed_steps if mode == "fixed_steps" else min(200, int(config.get("max_iter", 200)))
        g_step = benchmark_gradient_cost(
            objective, x0, n_steps=max(1, g_steps), dtype=dtype,
            batch_indices=batch_indices, n_warmup=n_warmup, n_repeats=n_repeats,
        )

    rows = []
    for name, opt_fn in optimizers.items():
        row = benchmark_optimizer_run(
            opt_fn, objective, x0, config, opt_name=name, seed=seed,
            batch_indices=batch_indices, mode=mode, fixed_steps=fixed_steps,
            n_warmup=n_warmup, n_repeats=n_repeats,
        )
        t_step = row["time_per_step_s"]
        row["grad_time_per_step_s"] = g_step
        if math.isfinite(g_step) and math.isfinite(t_step) and t_step > 0:
            row["update_overhead_per_step_s"] = max(0.0, t_step - g_step)
            row["grad_share_pct"] = min(100.0, 100.0 * g_step / t_step)
        else:
            row["update_overhead_per_step_s"] = float("nan")
            row["grad_share_pct"] = float("nan")
        rows.append(row)
    return rows


def collect_error_vs_time_curves(
    optimizers, objective, x0, config, seed=None, batch_indices=None, n_warmup=1, n_repeats_clean=3
):
    """Thu duong cong sai so theo thoi gian thuc te (hinh H3), da hieu chuan overhead luu lich su."""
    hist_cfg = _chuan_bi_cau_hinh(config, mode="time_to_tol", record_history=True)
    x0_base = np.asarray(x0, dtype=np.float64)
    curves = {}

    for name, opt_fn in optimizers.items():
        clean = benchmark_optimizer_run(
            opt_fn, objective, x0_base, config, opt_name=name, seed=seed,
            batch_indices=batch_indices, mode="time_to_tol",
            n_warmup=n_warmup, n_repeats=n_repeats_clean,
        )
        res = opt_fn(objective=objective, x0=x0_base.copy(), config=hist_cfg, seed=seed, batch_indices=batch_indices)
        hist = res.get("history")
        if hist is None:
            continue

        raw_t = np.asarray(hist["elapsed_s"], dtype=np.float64)
        scale = clean["median_s"] / raw_t[-1] if (raw_t.size > 0 and raw_t[-1] > 0) else 1.0
        curves[name] = {
            "optimizer": name,
            "iter": np.asarray(hist["iter"], dtype=np.int64),
            "rel_err": np.asarray(hist["rel_err"], dtype=np.float64),
            "elapsed_s": raw_t * scale,
            "clean_median_s": clean["median_s"],
            "n_iter": int(res.get("n_iter", 0)),
        }
    return curves


def plot_error_vs_time(curves, out_path, tol_rel=None, title=None, use_ms=True):
    """Ve va luu hinh H3: Sai so tuong doi theo thoi gian thuc te."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scale = 1000.0 if use_ms else 1.0
    unit = "ms" if use_ms else "s"

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for name, c in curves.items():
        lbl = f"{name.upper()} ({c['n_iter']} buoc, {c['clean_median_s'] * scale:.2f} {unit})"
        ax.semilogy(c["elapsed_s"] * scale, np.maximum(c["rel_err"], 1e-16), linewidth=1.8, label=lbl)

    if tol_rel is not None and tol_rel > 0:
        ax.axhline(float(tol_rel), color="gray", linestyle="--", linewidth=1.0, label=f"tol = {tol_rel:.0e}")

    ax.set_xlabel(f"Thoi gian thuc te ({unit})")
    ax.set_ylabel(r"Sai so tuong doi $\|x_t - x_{\mathrm{ref}}\|_2 / \|x_0 - x_{\mathrm{ref}}\|_2$")
    ax.set_title(title or "H3. Sai so tuong doi theo thoi gian thuc te")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path