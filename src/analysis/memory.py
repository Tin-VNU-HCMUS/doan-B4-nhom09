"""Do bo nho dinh (tracemalloc) va tach bo nho du lieu vs trang thai rieng cua thuat toan."""

import copy
import gc
import tracemalloc

import numpy as np

# So vector trang thai ben vung kich thuoc d moi thuat toan can luu
OPTIMIZER_STATE_VECTORS = {
    "gd": 1,       # x
    "sgd": 1,      # x
    "adagrad": 2,  # x, G
    "rmsprop": 2,  # x, v
    "adam": 3,     # x, m, v
}

# Cac mang du lieu loi tham gia truc tiep vao tinh gradient va danh gia dung
CORE_DATA_KEYS = {"A", "b", "X", "y", "a", "x_ref"}


def theoretical_optimizer_state_bytes(opt_name, dim, dtype="float64"):
    """Bo nho trang thai ly thuyet (byte) = so_vector * dim * itemsize."""
    n_vecs = OPTIMIZER_STATE_VECTORS.get(str(opt_name).lower(), 0)
    return int(n_vecs * int(dim) * np.dtype(dtype).itemsize)


def estimate_problem_data_bytes(objective):
    """Tinh dung luong (byte) cac mang du lieu trong objective, co khu trung alias."""
    seen_ids = set()
    core_bytes = 0
    total_bytes = 0

    # Duyet khoa loi truoc de neu 2 khoa tro cung mang (vd x_ref va x_true) thi tinh vao loi
    ordered_keys = [k for k in objective if k in CORE_DATA_KEYS] + [
        k for k in objective if k not in CORE_DATA_KEYS
    ]
    for key in ordered_keys:
        val = objective[key]
        if isinstance(val, np.ndarray) and id(val) not in seen_ids:
            seen_ids.add(id(val))
            total_bytes += int(val.nbytes)
            if key in CORE_DATA_KEYS:
                core_bytes += int(val.nbytes)

    return {"core_data_bytes": core_bytes, "total_data_bytes": total_bytes}


def measure_optimizer_memory(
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
    n_repeats=3,
):
    """Do bo nho dinh rieng thuat toan bang tracemalloc (tat record_history)."""
    run_cfg = copy.deepcopy(dict(config))
    run_cfg["record_history"] = False
    if mode == "fixed_steps":
        run_cfg["max_iter"] = int(fixed_steps)
        run_cfg["tol_rel"] = 0.0
        run_cfg["stop_on_tol"] = False
        run_cfg["diverge_factor"] = 1.0e30

    x0_base = np.asarray(x0, dtype=np.float64)
    for _ in range(n_warmup):
        opt_fn(objective=objective, x0=x0_base.copy(), config=run_cfg, seed=seed, batch_indices=batch_indices)

    peaks = []
    res = None
    outer_tracing = tracemalloc.is_tracing()
    for _ in range(n_repeats):
        x_in = x0_base.copy()
        gc.collect()
        if outer_tracing:
            tracemalloc.reset_peak()
            res = opt_fn(objective=objective, x0=x_in, config=run_cfg, seed=seed, batch_indices=batch_indices)
            _, peak_b = tracemalloc.get_traced_memory()
        else:
            tracemalloc.start()
            try:
                res = opt_fn(objective=objective, x0=x_in, config=run_cfg, seed=seed, batch_indices=batch_indices)
                _, peak_b = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
        peaks.append(int(peak_b))

    name = str(opt_name or res.get("optimizer", "unknown"))
    dtype = str(res.get("dtype", run_cfg.get("dtype_main", "float64")))
    dim = int(x0_base.size)

    algo_peak = int(round(float(np.median(peaks))))
    state_theory = theoretical_optimizer_state_bytes(name, dim, dtype)
    data_mem = estimate_problem_data_bytes(objective)
    core_data = data_mem["core_data_bytes"]
    total_core_algo = core_data + algo_peak

    return {
        "optimizer": name,
        "problem_name": str(objective.get("name", "unknown")),
        "dim": dim,
        "dtype": dtype,
        "n_iter": int(res.get("n_iter", 0)),
        "algo_state_theory_bytes": state_theory,
        "algo_peak_bytes": algo_peak,
        "algo_overhead_bytes": max(0, algo_peak - state_theory),
        "problem_core_data_bytes": core_data,
        "problem_total_data_bytes": data_mem["total_data_bytes"],
        "total_core_plus_algo_bytes": total_core_algo,
        "algo_share_of_core_pct": (100.0 * algo_peak / total_core_algo) if total_core_algo > 0 else float("nan"),
    }


def measure_optimizers_on_problem(
    optimizers,
    objective,
    x0,
    config,
    seed=None,
    batch_indices=None,
    mode="time_to_tol",
    fixed_steps=200,
    n_warmup=1,
    n_repeats=3,
):
    """Do va so sanh bo nho cua nhieu thuat toan tren cung bai toan."""
    rows = [
        measure_optimizer_memory(
            opt_fn, objective, x0, config, opt_name=name, seed=seed,
            batch_indices=batch_indices, mode=mode, fixed_steps=fixed_steps,
            n_warmup=n_warmup, n_repeats=n_repeats,
        )
        for name, opt_fn in optimizers.items()
    ]
    sgd_peak = next((r["algo_peak_bytes"] for r in rows if r["optimizer"].lower() in ("sgd", "gd")), None)
    for r in rows:
        r["peak_ratio_vs_sgd"] = (r["algo_peak_bytes"] / sgd_peak) if sgd_peak else float("nan")
    return rows