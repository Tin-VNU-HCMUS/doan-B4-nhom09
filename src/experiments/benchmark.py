"""Do thoi gian thuc te (wall-clock benchmark) cho cac thuat toan toi uu.

Hai che do do:
1. fixed_steps: co dinh so vong lap de do chi phi moi buoc (phuc vu complexity.py),
   ket hop do rieng chi phi tinh gradient de tach overhead cap nhat trang thai.
2. time_to_tol: do thoi gian thuc te dat nguong sai so chung e_t <= tol_rel
   va thu duong cong sai so theo thoi gian thuc.
"""

from __future__ import annotations

import copy
import csv
import gc
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np


DEFAULT_BENCHMARK_CFG: Dict[str, Any] = {
    "n_warmup": 1,
    "n_repeats": 5,
    "fixed_steps": 200,
    "collect_gc": True,
}


def _resolve_benchmark_params(
    config: Optional[Mapping[str, Any]] = None,
    n_warmup: Optional[int] = None,
    n_repeats: Optional[int] = None,
    fixed_steps: Optional[int] = None,
    collect_gc: Optional[bool] = None,
) -> Dict[str, Any]:
    """Doc tham so benchmark tu config['benchmark'] neu co, uu tien tham so truyen truc tiep."""
    bcfg = config.get("benchmark", {}) if isinstance(config, Mapping) else {}
    if not isinstance(bcfg, Mapping):
        bcfg = {}

    warmup_val = int(
        n_warmup
        if n_warmup is not None
        else bcfg.get("n_warmup", DEFAULT_BENCHMARK_CFG["n_warmup"])
    )
    repeats_val = int(
        n_repeats
        if n_repeats is not None
        else bcfg.get("n_repeats", DEFAULT_BENCHMARK_CFG["n_repeats"])
    )
    steps_val = int(
        fixed_steps
        if fixed_steps is not None
        else bcfg.get("fixed_steps", DEFAULT_BENCHMARK_CFG["fixed_steps"])
    )
    gc_val = bool(
        collect_gc
        if collect_gc is not None
        else bcfg.get("collect_gc", DEFAULT_BENCHMARK_CFG["collect_gc"])
    )

    if warmup_val < 0:
        raise ValueError(f"n_warmup phai >= 0, nhan duoc {warmup_val}.")
    if repeats_val < 1:
        raise ValueError(f"n_repeats phai >= 1, nhan duoc {repeats_val}.")
    if steps_val < 1:
        raise ValueError(f"fixed_steps phai >= 1, nhan duoc {steps_val}.")

    return {
        "n_warmup": warmup_val,
        "n_repeats": repeats_val,
        "fixed_steps": steps_val,
        "collect_gc": gc_val,
    }


def summarize_times(times_s: Sequence[float]) -> Dict[str, float]:
    """Tong hop cac dai luong thong ke mo ta tu chuoi thoi gian do (tinh bang giay)."""
    arr = np.asarray(times_s, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("times_s khong duoc rong.")

    q25, median, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "n_repeats": int(arr.size),
        "median_s": float(median),
        "mean_s": float(np.mean(arr)),
        "std_s": std,
        "q25_s": float(q25),
        "q75_s": float(q75),
        "iqr_s": float(q75 - q25),
        "min_s": float(np.min(arr)),
        "max_s": float(np.max(arr)),
    }


def benchmark_callable(
    fn: Callable[[], Any],
    *,
    setup: Optional[Callable[[], Any]] = None,
    n_warmup: int = 1,
    n_repeats: int = 5,
    collect_gc: bool = True,
) -> Dict[str, Any]:
    """Do thoi gian thuc thi cua mot ham bang time.perf_counter(), co lam nong va do lap.

    Luu y: khong bat tracemalloc trong luc do thoi gian de tranh sai lech chi phi.
    """
    if n_warmup < 0:
        raise ValueError(f"n_warmup phai >= 0, nhan duoc {n_warmup}.")
    if n_repeats < 1:
        raise ValueError(f"n_repeats phai >= 1, nhan duoc {n_repeats}.")

    for _ in range(n_warmup):
        if setup is not None:
            setup()
        fn()

    times_s: List[float] = []
    last_result: Any = None
    for _ in range(n_repeats):
        if setup is not None:
            setup()
        if collect_gc:
            gc.collect()
        t0 = time.perf_counter()
        last_result = fn()
        elapsed = time.perf_counter() - t0
        times_s.append(float(elapsed))

    stats = summarize_times(times_s)
    return {
        **stats,
        "n_warmup": int(n_warmup),
        "times_s": times_s,
        "last_result": last_result,
    }


def benchmark_gradient_cost(
    objective: Mapping[str, Any],
    x0: np.ndarray,
    *,
    n_steps: int = 200,
    dtype: Any = "float64",
    batch_indices: Optional[Sequence[Any]] = None,
    n_warmup: int = 1,
    n_repeats: int = 5,
    collect_gc: bool = True,
) -> Dict[str, Any]:
    """Do rieng chi phi tinh gradient thuan (grad hoac grad_batch) trong n_steps buoc.

    Dung de tach chi phi tinh gradient (vi du O(d^2) cho Hessian dac) khoi chi phi
    cap nhat trang thai rieng cua thuat toan toi uu (O(d)).
    """
    if n_steps < 1:
        raise ValueError(f"n_steps phai >= 1, nhan duoc {n_steps}.")

    np_dtype = np.dtype(dtype)
    x_eval = np.array(x0, dtype=np_dtype, copy=True)

    use_batch = (
        batch_indices is not None
        and "grad_batch" in objective
        and callable(objective["grad_batch"])
    )
    if use_batch:
        n_batches = len(batch_indices)
        if n_batches == 0:
            raise ValueError("batch_indices khong duoc rong khi duoc truyen vao.")
        grad_batch_fn = objective["grad_batch"]

        def _run_grad_loop() -> np.ndarray:
            g = None
            for t in range(n_steps):
                idx = batch_indices[t % n_batches]
                g = grad_batch_fn(x_eval, idx)
            return g
    else:
        grad_fn = objective["grad"]

        def _run_grad_loop() -> np.ndarray:
            g = None
            for _ in range(n_steps):
                g = grad_fn(x_eval)
            return g

    raw = benchmark_callable(
        _run_grad_loop,
        n_warmup=n_warmup,
        n_repeats=n_repeats,
        collect_gc=collect_gc,
    )
    raw.pop("last_result", None)

    return {
        "problem_name": str(objective.get("name", "unknown")),
        "dim": int(x_eval.size),
        "dtype": str(np_dtype),
        "n_steps": int(n_steps),
        "use_batch": bool(use_batch),
        "grad_median_s": raw["median_s"],
        "grad_mean_s": raw["mean_s"],
        "grad_std_s": raw["std_s"],
        "grad_iqr_s": raw["iqr_s"],
        "grad_time_per_step_s": raw["median_s"] / float(n_steps),
        "times_s": raw["times_s"],
    }


def _build_run_config(
    config: Mapping[str, Any],
    *,
    mode: str,
    fixed_steps: int,
    record_history: bool = False,
) -> Dict[str, Any]:
    """Tao ban sao config phu hop cho tung che do do ma khong sua config goc."""
    run_cfg = copy.deepcopy(dict(config))
    run_cfg["record_history"] = bool(record_history)

    if mode == "fixed_steps":
        # Ep tat ca 4 optimizer (ke ca file khong co khoa stop_on_tol) chay du fixed_steps buoc
        run_cfg["max_iter"] = int(fixed_steps)
        run_cfg["tol_rel"] = -1.0
        run_cfg["stop_on_tol"] = False
        run_cfg["diverge_factor"] = float("inf")
    elif mode == "time_to_tol":
        run_cfg["stop_on_tol"] = True
    else:
        raise ValueError(f"mode phai la 'time_to_tol' hoac 'fixed_steps', nhan duoc {mode!r}.")
    return run_cfg


def benchmark_optimizer_run(
    opt_fn: Callable[..., Dict[str, Any]],
    objective: Mapping[str, Any],
    x0: np.ndarray,
    config: Mapping[str, Any],
    *,
    opt_name: Optional[str] = None,
    seed: Optional[int] = None,
    batch_indices: Optional[Sequence[Any]] = None,
    mode: str = "time_to_tol",
    fixed_steps: Optional[int] = None,
    n_warmup: Optional[int] = None,
    n_repeats: Optional[int] = None,
    collect_gc: Optional[bool] = None,
) -> Dict[str, Any]:
    """Do thoi gian thuc te cua mot thuat toan toi uu tren mot bai toan cu the.

    Tham so:
    opt_fn : callable
        Ham `toi_uu` / `optimize` theo giao dien chung cua nhom.
    objective : dict
        Tu dien bai toan (chua toi thieu 'grad' va 'x_ref').
    x0 : np.ndarray
        Diem khoi tao dung chung cho cac thuat toan.
    config : dict
        Cau hinh doc tu config.yaml.
    mode : {'time_to_tol', 'fixed_steps'}
        - 'time_to_tol': do thoi gian dat nguong tol_rel (hoac het max_iter).
        - 'fixed_steps': co dinh so vong lap de do chi phi moi buoc.
    """
    params = _resolve_benchmark_params(
        config=config,
        n_warmup=n_warmup,
        n_repeats=n_repeats,
        fixed_steps=fixed_steps,
        collect_gc=collect_gc,
    )
    run_cfg = _build_run_config(
        config,
        mode=mode,
        fixed_steps=params["fixed_steps"],
        record_history=False,
    )

    x0_base = np.asarray(x0, dtype=np.float64)
    holder: Dict[str, np.ndarray] = {"x_in": x0_base.copy()}

    def _prepare_input() -> None:
        # Sao chep x0 BEN NGOAI bo dem thoi gian de bao dam an toan neu optimizer sua tai cho
        holder["x_in"] = x0_base.copy()

    def _invoke() -> Dict[str, Any]:
        return opt_fn(
            objective=objective,
            x0=holder["x_in"],
            config=run_cfg,
            seed=seed,
            batch_indices=batch_indices,
        )

    raw = benchmark_callable(
        _invoke,
        setup=_prepare_input,
        n_warmup=params["n_warmup"],
        n_repeats=params["n_repeats"],
        collect_gc=params["collect_gc"],
    )
    res: Dict[str, Any] = raw["last_result"]
    n_iter = int(res.get("n_iter", 0))
    rel_err = float(res.get("rel_err", float("nan")))
    status = str(res.get("status", "unknown"))
    resolved_opt = str(opt_name or res.get("optimizer", "unknown"))
    resolved_dtype = str(
        res.get("dtype", run_cfg.get("dtype", run_cfg.get("dtype_main", "float64")))
    )

    time_per_step_s = (
        raw["median_s"] / float(n_iter) if n_iter > 0 else float("nan")
    )
    completed_fixed_steps = (
        (n_iter == params["fixed_steps"] and status != "numerical_error")
        if mode == "fixed_steps"
        else None
    )

    return {
        "optimizer": resolved_opt,
        "problem_name": str(objective.get("name", "unknown")),
        "dim": int(x0_base.size),
        "mode": mode,
        "dtype": resolved_dtype,
        "seed": seed,
        "n_iter": n_iter,
        "target_steps": params["fixed_steps"] if mode == "fixed_steps" else int(run_cfg.get("max_iter", 0)),
        "completed_fixed_steps": completed_fixed_steps,
        "status": status,
        "rel_err": rel_err,
        "n_warmup": params["n_warmup"],
        "n_repeats": raw["n_repeats"],
        "median_s": raw["median_s"],
        "mean_s": raw["mean_s"],
        "std_s": raw["std_s"],
        "q25_s": raw["q25_s"],
        "q75_s": raw["q75_s"],
        "iqr_s": raw["iqr_s"],
        "min_s": raw["min_s"],
        "max_s": raw["max_s"],
        "time_per_step_s": time_per_step_s,
        "internal_elapsed_s": float(res.get("elapsed_s", float("nan"))),
        "times_s": raw["times_s"],
    }


def benchmark_optimizers_on_problem(
    optimizers: Mapping[str, Callable[..., Dict[str, Any]]],
    objective: Mapping[str, Any],
    x0: np.ndarray,
    config: Mapping[str, Any],
    *,
    seed: Optional[int] = None,
    batch_indices: Optional[Sequence[Any]] = None,
    mode: str = "time_to_tol",
    fixed_steps: Optional[int] = None,
    n_warmup: Optional[int] = None,
    n_repeats: Optional[int] = None,
    collect_gc: Optional[bool] = None,
    measure_grad_cost: bool = True,
) -> List[Dict[str, Any]]:
    """So sanh thoi gian cua nhieu thuat toan tren CUNG bai toan, x0, seed va batch_indices."""
    params = _resolve_benchmark_params(
        config=config,
        n_warmup=n_warmup,
        n_repeats=n_repeats,
        fixed_steps=fixed_steps,
        collect_gc=collect_gc,
    )
    dtype = config.get("dtype", config.get("dtype_main", "float64"))

    grad_cost: Optional[Dict[str, Any]] = None
    if measure_grad_cost:
        grad_steps = params["fixed_steps"] if mode == "fixed_steps" else min(200, int(config.get("max_iter", 200)))
        grad_cost = benchmark_gradient_cost(
            objective=objective,
            x0=x0,
            n_steps=max(1, grad_steps),
            dtype=dtype,
            batch_indices=batch_indices,
            n_warmup=params["n_warmup"],
            n_repeats=params["n_repeats"],
            collect_gc=params["collect_gc"],
        )

    rows: List[Dict[str, Any]] = []
    for opt_name, opt_fn in optimizers.items():
        row = benchmark_optimizer_run(
            opt_fn=opt_fn,
            objective=objective,
            x0=x0,
            config=config,
            opt_name=opt_name,
            seed=seed,
            batch_indices=batch_indices,
            mode=mode,
            fixed_steps=params["fixed_steps"],
            n_warmup=params["n_warmup"],
            n_repeats=params["n_repeats"],
            collect_gc=params["collect_gc"],
        )
        if grad_cost is not None and math.isfinite(row["time_per_step_s"]):
            g_step = float(grad_cost["grad_time_per_step_s"])
            t_step = float(row["time_per_step_s"])
            row["grad_time_per_step_s"] = g_step
            row["update_overhead_per_step_s"] = max(0.0, t_step - g_step)
            row["grad_share_pct"] = (
                min(100.0, 100.0 * g_step / t_step) if t_step > 0.0 else float("nan")
            )
        else:
            row["grad_time_per_step_s"] = float("nan")
            row["update_overhead_per_step_s"] = float("nan")
            row["grad_share_pct"] = float("nan")
        rows.append(row)
    return rows


def collect_error_vs_time_curves(
    optimizers: Mapping[str, Callable[..., Dict[str, Any]]],
    objective: Mapping[str, Any],
    x0: np.ndarray,
    config: Mapping[str, Any],
    *,
    seed: Optional[int] = None,
    batch_indices: Optional[Sequence[Any]] = None,
    n_warmup: int = 1,
    n_repeats_clean: int = 3,
) -> Dict[str, Dict[str, Any]]:
    """Thu duong cong sai so tuong doi theo thoi gian thuc te.

    Vua chay co record_history=True (sau warm-up) de lay moc thoi gian tung buoc,
    vua do them thoi gian sach (record_history=False) de hieu chuan ty le overhead
    cua viec luu lich su (neu can bao cao chuan xac).
    """
    hist_cfg = _build_run_config(
        config,
        mode="time_to_tol",
        fixed_steps=int(config.get("max_iter", 2000)),
        record_history=True,
    )
    x0_base = np.asarray(x0, dtype=np.float64)

    curves: Dict[str, Dict[str, Any]] = {}
    for opt_name, opt_fn in optimizers.items():
        # 1. Do thoi gian sach khong ghi lich su
        clean = benchmark_optimizer_run(
            opt_fn=opt_fn,
            objective=objective,
            x0=x0_base,
            config=config,
            opt_name=opt_name,
            seed=seed,
            batch_indices=batch_indices,
            mode="time_to_tol",
            n_warmup=n_warmup,
            n_repeats=n_repeats_clean,
        )

        # 2. Chay 1 lan ghi lich su (da duoc warm-up o buoc 1)
        gc.collect()
        res_hist = opt_fn(
            objective=objective,
            x0=x0_base.copy(),
            config=hist_cfg,
            seed=seed,
            batch_indices=batch_indices,
        )
        hist = res_hist.get("history")
        if hist is None:
            continue

        raw_t = np.asarray(hist["elapsed_s"], dtype=np.float64)
        rel_err = np.asarray(hist["rel_err"], dtype=np.float64)
        iters = np.asarray(hist["iter"], dtype=np.int64)

        # Hieu chuan truc thoi gian theo tong thoi gian sach (bo overhead .copy() cua history)
        if raw_t.size > 0 and raw_t[-1] > 0.0 and math.isfinite(clean["median_s"]):
            scale = clean["median_s"] / raw_t[-1]
            calibrated_t = raw_t * scale
        else:
            calibrated_t = raw_t.copy()

        curves[opt_name] = {
            "optimizer": opt_name,
            "problem_name": str(objective.get("name", "unknown")),
            "iter": iters,
            "rel_err": rel_err,
            "raw_elapsed_s": raw_t,
            "elapsed_s": calibrated_t,
            "clean_median_s": clean["median_s"],
            "n_iter": int(res_hist.get("n_iter", 0)),
            "status": str(res_hist.get("status", "unknown")),
            "final_rel_err": float(res_hist.get("rel_err", float("nan"))),
        }

    return curves


def plot_error_vs_time(
    curves: Mapping[str, Mapping[str, Any]],
    out_path: str | Path,
    *,
    tol_rel: Optional[float] = None,
    title: Optional[str] = None,
    use_ms: bool = True,
) -> Path:
    """Ve va luu hinh: Sai so tuong doi theo thoi gian thuc te cua cac thuat toan."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    time_scale = 1000.0 if use_ms else 1.0
    unit_label = "ms" if use_ms else "s"

    for opt_name, curve in curves.items():
        t_vals = np.asarray(curve["elapsed_s"], dtype=np.float64) * time_scale
        err_vals = np.asarray(curve["rel_err"], dtype=np.float64)
        label = f"{opt_name.upper()} ({curve['n_iter']} buoc, {curve['clean_median_s'] * time_scale:.2f} {unit_label})"
        ax.semilogy(t_vals, np.maximum(err_vals, 1e-16), linewidth=1.8, label=label)

    if tol_rel is not None and tol_rel > 0:
        ax.axhline(
            float(tol_rel),
            color="gray",
            linestyle="--",
            linewidth=1.0,
            label=f"Nguong tol = {tol_rel:.0e}",
        )

    ax.set_xlabel(f"Thoi gian thuc te ({unit_label})")
    ax.set_ylabel(r"Sai so tuong doi $\|x_t - x_{\mathrm{ref}}\|_2 / \|x_0 - x_{\mathrm{ref}}\|_2$")
    ax.set_title(title or "H3. Sai so tuong doi theo thoi gian thuc te")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_benchmark_csv(
    rows: Sequence[Mapping[str, Any]],
    out_path: str | Path,
) -> Path:
    """Luu bang ket qua benchmark ra tep CSV (bo cot list tho 'times_s')."""
    if not rows:
        raise ValueError("Khong co dong du lieu nao de ghi CSV.")

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [k for k in rows[0].keys() if k != "times_s"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            clean_row = {k: row.get(k, "") for k in fieldnames}
            writer.writerow(clean_row)
    return path


def _fmt_bench_num(val: Any, fmt: str, scale: float = 1.0) -> str:
    if val is None:
        return "-"
    try:
        num = float(val) * scale
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(num):
        return "-"
    return format(num, fmt)


def format_benchmark_table(
    rows: Sequence[Mapping[str, Any]],
    *,
    as_markdown: bool = False,
) -> str:
    """Dinh dang bang ket qua benchmark thoi gian can cot thang hang (hoac Markdown)."""
    headers = [
        "Thuat toan",
        "Che do",
        "Trang thai",
        "Buoc",
        "Median (ms)",
        "IQR (ms)",
        "Moi buoc (us)",
        "Grad (us)",
        "Ti le grad",
    ]
    table_rows: List[List[str]] = []

    for r in rows:
        g_pct = _fmt_bench_num(r.get("grad_share_pct"), ".1f")
        table_rows.append(
            [
                str(r.get("optimizer", "")).upper(),
                str(r.get("mode", "-")),
                str(r.get("status", "-")),
                str(r.get("n_iter", "-")),
                _fmt_bench_num(r.get("median_s"), ".3f", scale=1e3),
                _fmt_bench_num(r.get("iqr_s"), ".3f", scale=1e3),
                _fmt_bench_num(r.get("time_per_step_s"), ".2f", scale=1e6),
                _fmt_bench_num(r.get("grad_time_per_step_s"), ".2f", scale=1e6),
                f"{g_pct}%" if g_pct != "-" else "-",
            ]
        )

    if as_markdown:
        lines = [
            "| " + " | ".join(headers) + " |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in table_rows:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in table_rows)) if table_rows else len(headers[i])
        for i in range(len(headers))
    ]
    aligns = ["<", "<", "<", ">", ">", ">", ">", ">", ">"]

    def _fmt_line(cols: Sequence[str]) -> str:
        return " | ".join(f"{c:{a}{w}}" for c, a, w in zip(cols, aligns, widths))

    sep = "-+-".join("-" * w for w in widths)
    out_lines = [_fmt_line(headers), sep]
    out_lines.extend(_fmt_line(row) for row in table_rows)
    return "\n".join(out_lines)