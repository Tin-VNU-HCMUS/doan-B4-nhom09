"""Do bo nho dinh (tracemalloc) va phan tach bo nho du lieu va trang thai rieng cua thuat toan.

Do phuc tap va chi phi tinh toan:
- Do bo nho dinh dong cua rieng thuat toan khi chay (khong lan du lieu bai toan da cap phat).
- Tinh rieng bo nho du lieu bai toan (O(d^2) voi Hessian dac, O(n*d) voi logistic).
- Doi chieu voi bo nho trang thai ben vung ly thuyet O(d) cua 4 thuat toan:
  SGD/GD (1 vector: x), AdaGrad (2: x, G), RMSProp (2: x, v), Adam (3: x, m, v).
"""

from __future__ import annotations

import copy
import csv
import gc
import math
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# So vector trang thai ben vung kich thuoc d ma moi thuat toan phai luu trong vong lap
OPTIMIZER_STATE_SPECS: Dict[str, Tuple[str, ...]] = {
    "gd": ("x",),
    "sgd": ("x",),
    "adagrad": ("x", "G"),
    "rmsprop": ("x", "v"),
    "adam": ("x", "m", "v"),
}

# Cac mang du lieu loi truc tiep tham gia tinh ham muc tieu, gradient va danh gia dung
CORE_PROBLEM_ARRAY_KEYS = frozenset({"A", "b", "X", "y", "a", "x_ref"})

DEFAULT_MEMORY_CFG: Dict[str, Any] = {
    "n_warmup": 1,
    "n_repeats": 3,
    "fixed_steps": 200,
    "collect_gc": True,
}


def _resolve_memory_params(
    config: Optional[Mapping[str, Any]] = None,
    n_warmup: Optional[int] = None,
    n_repeats: Optional[int] = None,
    fixed_steps: Optional[int] = None,
    collect_gc: Optional[bool] = None,
) -> Dict[str, Any]:
    """Doc tham so do bo nho tu config['memory'] (hoac fallback config['benchmark'])."""
    mcfg = config.get("memory", {}) if isinstance(config, Mapping) else {}
    bcfg = config.get("benchmark", {}) if isinstance(config, Mapping) else {}
    if not isinstance(mcfg, Mapping):
        mcfg = {}
    if not isinstance(bcfg, Mapping):
        bcfg = {}

    warmup_val = int(
        n_warmup
        if n_warmup is not None
        else mcfg.get("n_warmup", bcfg.get("n_warmup", DEFAULT_MEMORY_CFG["n_warmup"]))
    )
    repeats_val = int(
        n_repeats
        if n_repeats is not None
        else mcfg.get("n_repeats", DEFAULT_MEMORY_CFG["n_repeats"])
    )
    steps_val = int(
        fixed_steps
        if fixed_steps is not None
        else mcfg.get(
            "fixed_steps", bcfg.get("fixed_steps", DEFAULT_MEMORY_CFG["fixed_steps"])
        )
    )
    gc_val = bool(
        collect_gc
        if collect_gc is not None
        else mcfg.get("collect_gc", bcfg.get("collect_gc", DEFAULT_MEMORY_CFG["collect_gc"]))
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


def theoretical_optimizer_state_bytes(
    opt_name: str,
    dim: int,
    dtype: Any = "float64",
) -> Dict[str, Any]:
    """Tinh bo nho trang thai ben vung ly thuyet (byte) cua thuat toan o kich co dim.

    Cong thuc: n_state_vectors * dim * dtype.itemsize
    - gd / sgd: 1 * d * itemsize (chi luu x)
    - adagrad : 2 * d * itemsize (luu x, G)
    - rmsprop : 2 * d * itemsize (luu x, v)
    - adam    : 3 * d * itemsize (luu x, m, v)
    """
    if dim < 1:
        raise ValueError(f"dim phai >= 1, nhan duoc {dim}.")

    np_dtype = np.dtype(dtype)
    key = str(opt_name).strip().lower()
    vec_names = OPTIMIZER_STATE_SPECS.get(key)
    itemsize = int(np_dtype.itemsize)
    sgd_bytes = int(dim) * itemsize

    if vec_names is None:
        return {
            "optimizer": key,
            "dim": int(dim),
            "dtype": str(np_dtype),
            "itemsize_bytes": itemsize,
            "n_state_vectors": 0,
            "state_vector_names": (),
            "state_bytes": 0,
            "ratio_vs_sgd": float("nan"),
        }

    n_vecs = len(vec_names)
    state_bytes = n_vecs * sgd_bytes
    return {
        "optimizer": key,
        "dim": int(dim),
        "dtype": str(np_dtype),
        "itemsize_bytes": itemsize,
        "n_state_vectors": n_vecs,
        "state_vector_names": vec_names,
        "state_bytes": int(state_bytes),
        "ratio_vs_sgd": float(n_vecs),
    }


def estimate_problem_data_bytes(objective: Mapping[str, Any]) -> Dict[str, Any]:
    """Tinh bo nho (byte) cua cac mang du lieu trong tu dien bai toan objective.

    Khu trung theo id(arr) de khong dem hai lan khi 2 khoa tro cung mang
    Tach thanh:
    - core_data_bytes: cac mang loi tham gia truc tiep (A, b, X, y, a, x_ref).
    - aux_data_bytes : cac mang phu sinh du lieu / doi chung (Q, D, eigs, ...).
    - total_data_bytes: tong bo nho mang duy nhat trong objective.
    """
    seen_ids: Dict[int, str] = {}
    breakdown: Dict[str, int] = {}
    core_bytes = 0
    aux_bytes = 0

    # Uu tien duyet cac khoa loi truoc de khi 2 khoa trung id (vd x_ref va x_true),
    # bo nho duoc tinh vao nhom core_data_bytes.
    ordered_keys = [k for k in objective.keys() if k in CORE_PROBLEM_ARRAY_KEYS] + [
        k for k in objective.keys() if k not in CORE_PROBLEM_ARRAY_KEYS
    ]

    for key in ordered_keys:
        val = objective[key]
        if not isinstance(val, np.ndarray):
            continue
        arr_id = id(val)
        nbytes = int(val.nbytes)
        if arr_id in seen_ids:
            breakdown[f"{key} (alias of {seen_ids[arr_id]})"] = 0
            continue
        seen_ids[arr_id] = str(key)
        breakdown[str(key)] = nbytes
        if key in CORE_PROBLEM_ARRAY_KEYS:
            core_bytes += nbytes
        else:
            aux_bytes += nbytes

    return {
        "problem_name": str(objective.get("name", "unknown")),
        "core_data_bytes": int(core_bytes),
        "aux_data_bytes": int(aux_bytes),
        "total_data_bytes": int(core_bytes + aux_bytes),
        "breakdown": breakdown,
    }


def _build_memory_run_config(
    config: Mapping[str, Any],
    *,
    mode: str,
    fixed_steps: int,
) -> Dict[str, Any]:
    """Tao ban sao config tat record_history de do bo nho thuan cua thuat toan."""
    run_cfg = copy.deepcopy(dict(config))
    run_cfg["record_history"] = False

    if mode == "fixed_steps":
        run_cfg["max_iter"] = int(fixed_steps)
        run_cfg["tol_rel"] = -1.0
        run_cfg["stop_on_tol"] = False
        run_cfg["diverge_factor"] = float("inf")
    elif mode == "time_to_tol":
        run_cfg["stop_on_tol"] = True
    else:
        raise ValueError(f"mode phai la 'time_to_tol' hoac 'fixed_steps', nhan duoc {mode!r}.")
    return run_cfg


def measure_callable_peak_memory(
    fn: Callable[[], Any],
    *,
    setup: Optional[Callable[[], Any]] = None,
    n_warmup: int = 1,
    n_repeats: int = 3,
    collect_gc: bool = True,
) -> Dict[str, Any]:
    """Do bo nho dinh (byte) cua mot ham bang tracemalloc, co warm-up va do lap."""
    if n_warmup < 0:
        raise ValueError(f"n_warmup phai >= 0, nhan duoc {n_warmup}.")
    if n_repeats < 1:
        raise ValueError(f"n_repeats phai >= 1, nhan duoc {n_repeats}.")

    for _ in range(n_warmup):
        if setup is not None:
            setup()
        fn()

    peaks: List[int] = []
    currents: List[int] = []
    last_result: Any = None

    outer_tracing = tracemalloc.is_tracing()
    for _ in range(n_repeats):
        if setup is not None:
            setup()
        if collect_gc:
            gc.collect()

        if outer_tracing:
            tracemalloc.reset_peak()
            last_result = fn()
            cur_b, peak_b = tracemalloc.get_traced_memory()
        else:
            tracemalloc.start()
            try:
                last_result = fn()
                cur_b, peak_b = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()

        currents.append(int(cur_b))
        peaks.append(int(peak_b))

    peaks_arr = np.asarray(peaks, dtype=np.float64)
    cur_arr = np.asarray(currents, dtype=np.float64)
    return {
        "n_warmup": int(n_warmup),
        "n_repeats": int(n_repeats),
        "peak_bytes": int(round(float(np.median(peaks_arr)))),
        "peak_bytes_mean": float(np.mean(peaks_arr)),
        "peak_bytes_min": int(np.min(peaks_arr)),
        "peak_bytes_max": int(np.max(peaks_arr)),
        "current_bytes": int(round(float(np.median(cur_arr)))),
        "peaks_list": peaks,
        "last_result": last_result,
    }


def measure_optimizer_memory(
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
    """Do bo nho dinh cua mot thuat toan va tach ro bo nho du lieu vs trang thai thuat toan."""
    params = _resolve_memory_params(
        config=config,
        n_warmup=n_warmup,
        n_repeats=n_repeats,
        fixed_steps=fixed_steps,
        collect_gc=collect_gc,
    )
    run_cfg = _build_memory_run_config(
        config,
        mode=mode,
        fixed_steps=params["fixed_steps"],
    )

    x0_base = np.asarray(x0, dtype=np.float64)
    dim = int(x0_base.size)
    holder: Dict[str, np.ndarray] = {"x_in": x0_base.copy()}

    def _prepare_input() -> None:
        # Sao chep x0 truoc khi bat tracemalloc de khong tinh nham vao dinh thuat toan
        holder["x_in"] = x0_base.copy()

    def _invoke() -> Dict[str, Any]:
        return opt_fn(
            objective=objective,
            x0=holder["x_in"],
            config=run_cfg,
            seed=seed,
            batch_indices=batch_indices,
        )

    measured = measure_callable_peak_memory(
        _invoke,
        setup=_prepare_input,
        n_warmup=params["n_warmup"],
        n_repeats=params["n_repeats"],
        collect_gc=params["collect_gc"],
    )
    res: Dict[str, Any] = measured["last_result"]

    resolved_opt = str(opt_name or res.get("optimizer", "unknown"))
    resolved_dtype = str(
        res.get("dtype", run_cfg.get("dtype", run_cfg.get("dtype_main", "float64")))
    )
    theory = theoretical_optimizer_state_bytes(resolved_opt, dim, dtype=resolved_dtype)
    data_mem = estimate_problem_data_bytes(objective)

    algo_peak = int(measured["peak_bytes"])
    state_theory = int(theory["state_bytes"])
    algo_overhead = max(0, algo_peak - state_theory)
    core_data = int(data_mem["core_data_bytes"])
    total_data = int(data_mem["total_data_bytes"])

    total_core_plus_algo = core_data + algo_peak
    total_all_plus_algo = total_data + algo_peak
    algo_share_core_pct = (
        100.0 * float(algo_peak) / float(total_core_plus_algo)
        if total_core_plus_algo > 0
        else float("nan")
    )

    return {
        "optimizer": resolved_opt,
        "problem_name": str(objective.get("name", "unknown")),
        "dim": dim,
        "mode": mode,
        "dtype": resolved_dtype,
        "seed": seed,
        "n_iter": int(res.get("n_iter", 0)),
        "status": str(res.get("status", "unknown")),
        "rel_err": float(res.get("rel_err", float("nan"))),
        "n_state_vectors": int(theory["n_state_vectors"]),
        "algo_state_theory_bytes": state_theory,
        "algo_peak_bytes": algo_peak,
        "algo_peak_bytes_min": int(measured["peak_bytes_min"]),
        "algo_peak_bytes_max": int(measured["peak_bytes_max"]),
        "algo_current_bytes": int(measured["current_bytes"]),
        "algo_overhead_bytes": int(algo_overhead),
        "problem_core_data_bytes": core_data,
        "problem_aux_data_bytes": int(data_mem["aux_data_bytes"]),
        "problem_total_data_bytes": total_data,
        "total_core_plus_algo_bytes": int(total_core_plus_algo),
        "total_all_plus_algo_bytes": int(total_all_plus_algo),
        "algo_share_of_core_pct": float(algo_share_core_pct),
        "theory_ratio_vs_sgd": float(theory["ratio_vs_sgd"]),
        "peaks_list": measured["peaks_list"],
        "data_breakdown": data_mem["breakdown"],
    }


def measure_optimizers_on_problem(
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
) -> List[Dict[str, Any]]:
    """Do va so sanh bo nho cua nhieu thuat toan tren cung bai toan va diem khoi tao."""
    rows: List[Dict[str, Any]] = []
    for opt_name, opt_fn in optimizers.items():
        row = measure_optimizer_memory(
            opt_fn=opt_fn,
            objective=objective,
            x0=x0,
            config=config,
            opt_name=opt_name,
            seed=seed,
            batch_indices=batch_indices,
            mode=mode,
            fixed_steps=fixed_steps,
            n_warmup=n_warmup,
            n_repeats=n_repeats,
            collect_gc=collect_gc,
        )
        rows.append(row)

    # Tinh ti so bo nho dinh thuc do so voi SGD/GD (neu co mat trong bang)
    sgd_ref_peak: Optional[int] = None
    for r in rows:
        if r["optimizer"].lower() in ("sgd", "gd") and r["algo_peak_bytes"] > 0:
            sgd_ref_peak = int(r["algo_peak_bytes"])
            break

    for r in rows:
        if sgd_ref_peak is not None and sgd_ref_peak > 0:
            r["peak_ratio_vs_sgd"] = float(r["algo_peak_bytes"]) / float(sgd_ref_peak)
        else:
            r["peak_ratio_vs_sgd"] = float("nan")
    return rows


def save_memory_csv(
    rows: Sequence[Mapping[str, Any]],
    out_path: str | Path,
) -> Path:
    """Luu bang phan tach bo nho ra tep CSV (bo cac cot list/dict tho)."""
    if not rows:
        raise ValueError("Khong co dong du lieu nao de ghi CSV.")

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    skip_keys = {"peaks_list", "data_breakdown"}
    fieldnames = [k for k in rows[0].keys() if k not in skip_keys]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            clean_row = {
                k: ("" if isinstance(row.get(k), float) and math.isnan(row[k]) else row.get(k, ""))
                for k in fieldnames
            }
            writer.writerow(clean_row)
    return path


def _fmt_bytes(val: Any, unit: str = "B") -> str:
    if val is None:
        return "-"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(num):
        return "-"
    u = unit.upper()
    if u == "KB":
        return f"{num / 1024.0:,.2f} KB"
    if u == "MB":
        return f"{num / (1024.0 * 1024.0):,.3f} MB"
    return f"{int(round(num)):,} B"


def _fmt_float(val: Any, fmt: str) -> str:
    if val is None:
        return "-"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(num):
        return "-"
    return format(num, fmt)


def format_memory_table(
    rows: Sequence[Mapping[str, Any]],
    *,
    unit: str = "B",
    as_markdown: bool = False,
) -> str:
    """Dinh dang bang phan tach bo nho can cot thang hang (hoac Markdown).

    Parameters
    ----------
    unit : {'B', 'KB', 'MB'}
        Don vi hien thi bo nho (mac dinh 'B' khop cot bo_nho_byte).
    as_markdown : bool
        Neu True, tra ve bang Markdown de dan vao bao cao / README.
    """
    headers = [
        "Thuat toan",
        "d",
        "TT ly thuyet",
        "Dinh TT",
        "Overhead TT",
        "Du lieu loi",
        "Tong loi+TT",
        "Ti le TT",
        "vs SGD",
    ]
    table_rows: List[List[str]] = []

    for r in rows:
        share_str = _fmt_float(r.get("algo_share_of_core_pct"), ".2f")
        ratio_str = _fmt_float(r.get("peak_ratio_vs_sgd"), ".2f")
        table_rows.append(
            [
                str(r.get("optimizer", "")).upper(),
                str(r.get("dim", "-")),
                _fmt_bytes(r.get("algo_state_theory_bytes"), unit),
                _fmt_bytes(r.get("algo_peak_bytes"), unit),
                _fmt_bytes(r.get("algo_overhead_bytes"), unit),
                _fmt_bytes(r.get("problem_core_data_bytes"), unit),
                _fmt_bytes(r.get("total_core_plus_algo_bytes"), unit),
                f"{share_str}%" if share_str != "-" else "-",
                f"{ratio_str}x" if ratio_str != "-" else "-",
            ]
        )

    if as_markdown:
        lines = [
            "| " + " | ".join(headers) + " |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in table_rows:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in table_rows)) if table_rows else len(headers[i])
        for i in range(len(headers))
    ]
    aligns = ["<", ">", ">", ">", ">", ">", ">", ">", ">"]

    def _fmt_line(cols: Sequence[str]) -> str:
        return " | ".join(f"{c:{a}{w}}" for c, a, w in zip(cols, aligns, widths))

    sep = "-+-".join("-" * w for w in widths)
    out_lines = [_fmt_line(headers), sep]
    out_lines.extend(_fmt_line(row) for row in table_rows)
    return "\n".join(out_lines)