import time
import numpy as np


def toi_uu(objective, x0, config, seed=None, batch_indices=None):
    if "x_ref" not in objective or "grad" not in objective:
        raise ValueError("objective must contain at least 'x_ref' and 'grad'.")

    dtype = np.dtype(config.get("dtype", config.get("dtype_main", "float64")))
    x = np.array(x0, dtype=dtype, copy=True)
    x_ref_64 = np.asarray(objective["x_ref"], dtype=np.float64)

    if x.ndim != 1 or x_ref_64.ndim != 1:
        raise ValueError(f"x0 and x_ref must be 1D vectors, got {x.shape} and {x_ref_64.shape}.")
    if x.shape != x_ref_64.shape:
        raise ValueError(f"x0 shape {x.shape} does not match x_ref shape {x_ref_64.shape}.")
    if not np.all(np.isfinite(x)):
        raise ValueError("x0 must contain only finite values.")
    if not np.all(np.isfinite(x_ref_64)):
        raise ValueError("objective['x_ref'] must contain only finite values.")

    opt_cfg = config["optimizers"]["adagrad"]
    if opt_cfg.get("lr") is None:
        raise ValueError("config['optimizers']['adagrad']['lr'] must not be None.")
    if opt_cfg.get("eps") is None:
        raise ValueError("config['optimizers']['adagrad']['eps'] must not be None.")

    lr_f64 = float(opt_cfg["lr"])
    eps_f64 = float(opt_cfg["eps"])
    max_iter = int(config["max_iter"])
    tol_rel = float(config["tol_rel"])
    diverge_factor = float(config["diverge_factor"])
    record_history = bool(config.get("record_history", False))

    if not np.isfinite(lr_f64) or lr_f64 <= 0.0:
        raise ValueError(f"learning rate (lr) must be finite and > 0, got {lr_f64}.")
    if not np.isfinite(eps_f64) or eps_f64 <= 0.0:
        raise ValueError(f"epsilon (eps) must be finite and > 0, got {eps_f64}.")
    if max_iter < 0:
        raise ValueError(f"max_iter must be >= 0, got {max_iter}.")
    if not np.isfinite(tol_rel) or tol_rel < 0.0:
        raise ValueError(f"tol_rel must be finite and >= 0, got {tol_rel}.")
    if not np.isfinite(diverge_factor) or diverge_factor <= 0.0:
        raise ValueError(f"diverge_factor must be finite and > 0, got {diverge_factor}.")

    use_batch = batch_indices is not None
    if use_batch:
        if "grad_batch" not in objective:
            raise ValueError(
                "batch_indices was provided, but objective does not define 'grad_batch'."
            )
        n_batches = len(batch_indices)
        if n_batches == 0:
            raise ValueError("batch_indices must not be empty when provided.")

    lr = dtype.type(lr_f64)
    eps = dtype.type(eps_f64)

    t0 = time.perf_counter()
    denom0 = float(np.linalg.norm(x.astype(np.float64) - x_ref_64))
    if denom0 == 0.0:
        elapsed_s = time.perf_counter() - t0
        g_final = np.asarray(objective["grad"](x), dtype=dtype)
        final_grad_norm = (
            float(np.linalg.norm(g_final.astype(np.float64)))
            if g_final.shape == x.shape and np.all(np.isfinite(g_final))
            else float("nan")
        )
        return {
            "optimizer": "adagrad",
            "x": x,
            "n_iter": 0,
            "status": "converged",
            "rel_err": 0.0,
            "elapsed_s": elapsed_s,
            "final_grad_norm": final_grad_norm,
            "dtype": str(dtype),
            "history": None,
        }

    G = np.zeros_like(x, dtype=dtype)
    status = "max_iter"
    rel_err = 1.0
    n_iter = 0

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

        if g.shape != x.shape:
            raise ValueError(f"gradient shape {g.shape} does not match x shape {x.shape}.")
        if not np.all(np.isfinite(g)):
            status = "numerical_error"
            break

        G = G + g * g
        denom = np.sqrt(G + eps).astype(dtype)
        eff_lr = (lr / denom).astype(dtype)
        step = (eff_lr * g).astype(dtype)
        x = (x - step).astype(dtype)
        n_iter = t

        if not np.all(np.isfinite(x)):
            status = "numerical_error"
            rel_err = float("nan")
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

    # Tinh lai chuan gradient tai nghiem cuoi cung (ngoai khoang do thoi gian thuc thi)
    final_grad_norm = float("nan")
    if status != "numerical_error" and np.all(np.isfinite(x)):
        g_final = np.asarray(objective["grad"](x), dtype=dtype)
        if g_final.shape != x.shape:
            raise ValueError(f"gradient shape {g_final.shape} does not match x shape {x.shape}.")
        if np.all(np.isfinite(g_final)):
            final_grad_norm = float(np.linalg.norm(g_final.astype(np.float64)))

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
