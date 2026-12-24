import time
import numpy as np


def toi_uu(objective, x0, config, seed=None, batch_indices=None):
    t0 = time.perf_counter()

    dtype = np.dtype(config.get("dtype", config.get("dtype_main", "float64")))
    x = np.array(x0, dtype=dtype, copy=True)
    x_ref_64 = np.asarray(objective["x_ref"], dtype=np.float64)

    denom0 = float(np.linalg.norm(x.astype(np.float64) - x_ref_64))
    if denom0 == 0.0:
        elapsed_s = time.perf_counter() - t0
        return {
            "optimizer": "adagrad",
            "x": x,
            "n_iter": 0,
            "status": "converged",
            "rel_err": 0.0,
            "elapsed_s": elapsed_s,
            "final_grad_norm": float(np.linalg.norm(objective["grad"](x))),
            "dtype": str(dtype),
            "history": None,
        }

    opt_cfg = config["optimizers"]["adagrad"]
    lr = dtype.type(opt_cfg["lr"])
    eps = dtype.type(opt_cfg["eps"])
    max_iter = int(config["max_iter"])
    tol_rel = float(config["tol_rel"])
    diverge_factor = float(config["diverge_factor"])
    record_history = bool(config.get("record_history", False))

    use_batch = batch_indices is not None and "grad_batch" in objective
    if use_batch:
        n_batches = len(batch_indices)
        if n_batches == 0:
            raise ValueError("batch_indices must not be empty when provided.")

    G = np.zeros_like(x, dtype=dtype)
    status = "max_iter"
    rel_err = 1.0
    n_iter = 0
    final_grad_norm = float("nan")

    history = None
    if record_history:
        history = {
            "iter": [0],
            "x": [x.copy()],
            "rel_err": [rel_err],
            "grad": [],
            "step": [],
            "eff_lr": [],
            "elapsed_s": [0.0],
        }

    for t in range(1, max_iter + 1):
        if use_batch:
            idx = batch_indices[(t - 1) % n_batches]
            g = np.asarray(objective["grad_batch"](x, idx), dtype=dtype)
        else:
            g = np.asarray(objective["grad"](x), dtype=dtype)

        if not np.all(np.isfinite(g)):
            status = "numerical_error"
            break

        final_grad_norm = float(np.linalg.norm(g.astype(np.float64)))
        G = G + g * g
        denom = np.sqrt(G + eps).astype(dtype)
        eff_lr = (lr / denom).astype(dtype)
        step = (eff_lr * g).astype(dtype)
        x = (x - step).astype(dtype)
        n_iter = t

        if not np.all(np.isfinite(x)):
            status = "numerical_error"
            break

        rel_err = float(np.linalg.norm(x.astype(np.float64) - x_ref_64) / denom0)
        if record_history:
            history["iter"].append(t)
            history["x"].append(x.copy())
            history["rel_err"].append(rel_err)
            history["grad"].append(g.copy())
            history["step"].append(step.copy())
            history["eff_lr"].append(eff_lr.copy())
            history["elapsed_s"].append(time.perf_counter() - t0)

        if rel_err <= tol_rel:
            status = "converged"
            break
        if rel_err > diverge_factor:
            status = "diverged"
            break

    elapsed_s = time.perf_counter() - t0
    return {
        "optimizer": "adagrad",
        "x": x,
        "n_iter": n_iter,
        "status": status,
        "rel_err": rel_err,
        "elapsed_s": elapsed_s,
        "final_grad_norm": final_grad_norm,
        "dtype": str(dtype),
        "history": history,
    }


# Giu ten optimize theo quy uoc giao dien chung muc 7.2
optimize = toi_uu
