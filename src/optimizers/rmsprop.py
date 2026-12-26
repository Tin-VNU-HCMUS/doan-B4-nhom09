"""RMSProp với epsilon ngoài căn, theo quy ước của kế hoạch đồ án."""

import time

import numpy as np


def toi_uu(objective, x0, config, seed=None, batch_indices=None):
    """Tối ưu với gradient đầy đủ hoặc chuỗi chỉ số lô do runner cung cấp."""
    dtype = np.dtype(config.get("dtype", config.get("dtype_main", "float64")))
    if dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("RMSProp requires float32 or float64.")
    if "x_ref" not in objective or "grad" not in objective:
        raise ValueError("objective must contain x_ref and grad.")

    x = np.array(x0, dtype=dtype, copy=True)
    x_ref = np.asarray(objective["x_ref"], dtype=np.float64)
    if x.ndim != 1 or x.shape != x_ref.shape:
        raise ValueError("x0 and x_ref must be vectors with the same shape.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(x_ref)):
        raise ValueError("x0 and x_ref must be finite.")

    params = config["optimizers"]["rmsprop"]
    if any(params.get(key) is None for key in ("lr", "eps", "rho")):
        raise ValueError("RMSProp requires lr, eps and rho.")
    lr, eps, rho = (dtype.type(params[key]) for key in ("lr", "eps", "rho"))
    if not np.isfinite(lr) or lr <= 0 or not np.isfinite(eps) or eps <= 0:
        raise ValueError("lr and eps must be positive and finite in the working dtype.")
    if not 0 <= rho < 1:
        raise ValueError("rho must be in [0, 1) in the working dtype.")
    weight = dtype.type(1) - rho

    max_iter = int(config["max_iter"])
    tol = float(config["tol_rel"])
    diverge = float(config["diverge_factor"])
    if max_iter < 0 or not np.isfinite(tol) or tol < 0:
        raise ValueError("max_iter and tol_rel must be nonnegative, and tol_rel finite.")
    if not np.isfinite(diverge) or diverge <= 0:
        raise ValueError("diverge_factor must be positive and finite.")
    if batch_indices is not None and ("grad_batch" not in objective or len(batch_indices) == 0):
        raise ValueError("batch_indices requires grad_batch and at least one batch.")

    start = time.perf_counter()
    initial_distance = np.linalg.norm(x.astype(np.float64) - x_ref)
    rel_err = 0.0 if initial_distance == 0 else 1.0
    status = "converged" if rel_err <= tol else "max_iter"
    n_iter = 0
    second_moment = np.zeros_like(x)
    history = None
    if config.get("record_history", False):
        history = {
            "iter": [0], "x": [x.copy()], "rel_err": [rel_err], "elapsed_s": [0.0],
            "grad": [], "step": [], "eff_lr": [], "second_moment": [],
        }

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        steps = range(1, max_iter + 1) if status != "converged" else ()
        for iteration in steps:
            if batch_indices is None:
                grad = objective["grad"](x)
            else:
                indices = batch_indices[(iteration - 1) % len(batch_indices)]
                grad = objective["grad_batch"](x, indices)
            grad = np.asarray(grad, dtype=dtype)
            if grad.shape != x.shape:
                raise ValueError("gradient shape must match x.")
            second_moment = rho * second_moment + weight * np.square(grad)
            eff_lr = lr / (np.sqrt(second_moment) + eps)
            step = eff_lr * grad
            candidate = x - step
            if not np.all(np.isfinite(second_moment)) or not np.all(np.isfinite(candidate)):
                status = "numerical_error"
                break

            x = candidate
            n_iter = iteration
            rel_err = float(np.linalg.norm(x.astype(np.float64) - x_ref) / initial_distance)
            if history is not None:
                history["iter"].append(iteration)
                history["x"].append(x.copy())
                history["rel_err"].append(rel_err)
                history["grad"].append(grad.copy())
                history["step"].append(step.copy())
                history["eff_lr"].append(eff_lr.copy())
                history["second_moment"].append(second_moment.copy())
                history["elapsed_s"].append(time.perf_counter() - start)
            if rel_err <= tol:
                status = "converged"
                break
            if rel_err > diverge:
                status = "diverged"
                break

    elapsed = time.perf_counter() - start
    final_grad_norm = float("nan")
    if status != "numerical_error":
        final_grad = np.asarray(objective["grad"](x), dtype=np.float64)
        if final_grad.shape != x.shape:
            raise ValueError("gradient shape must match x.")
        if np.all(np.isfinite(final_grad)):
            final_grad_norm = float(np.linalg.norm(final_grad))
    return {
        "optimizer": "rmsprop", "x": x, "n_iter": n_iter, "status": status,
        "rel_err": rel_err, "elapsed_s": elapsed, "final_grad_norm": final_grad_norm,
        "dtype": str(dtype), "history": history,
    }


optimize = toi_uu
