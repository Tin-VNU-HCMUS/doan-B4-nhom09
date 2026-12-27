"""Cai dat thuat toan GD (Gradient Descent) va SGD (Stochastic Gradient Descent)"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Sequence

import numpy as np

TRANG_THAI = ("converged", "max_iter", "diverged", "numerical_error")
_MODES = ("gd", "sgd")

def gd_max_stable_step(lam_max: float) -> float:
    """Nguong on dinh 2/L voi L = lambda_max(A): GD phan ky khi lr > 2/L."""
    return 2.0 / float(lam_max)

def gd_optimal_step(lam_min: float, lam_max: float) -> float:
    """Buoc hoc co dinh toi uu lr* = 2 / (lambda_max + lambda_min)."""
    return 2.0 / (float(lam_max) + float(lam_min))

def gd_contraction_factor(kappa: float) -> float:
    """He so co q = (kappa - 1) / (kappa + 1) theo chuan Euclid khi lr = lr*."""
    k = float(kappa)
    return (k - 1.0) / (k + 1.0)

def gd_predicted_iterations(kappa: float, tau: float) -> int:
    """So vong lap ly thuyet du de sai so e_t <= tau khi lr = lr*."""
    q = gd_contraction_factor(kappa)
    if q <= 0.0:
        return 1
    return int(math.ceil(math.log(tau) / math.log(q)))

def make_batch_indices(n_samples: int, batch_size: int, n_steps: int, seed: Optional[int] = None) -> np.ndarray:
    """Sinh truoc chuoi chi so lo, dang mang."""
    if n_samples < 1 or batch_size < 1 or n_steps < 1:
        raise ValueError("n_sample, batch_size, n_steps phai >= 1")
    if batch_size > n_samples:
        raise ValueError(f"batch_size={batch_size} lon hon n_samples={n_samples}")
    rng = np.random.default_rng(seed)
    if batch_size == 1:
        return rng.integers(0, n_samples, size=(n_steps, 1))
    return np.stack([rng.choice(n_samples, size=batch_size, replace=False) for _ in range(n_steps)])

def _extract_lr(config: Dict[str, Any]) -> float:
    opt_cfg = config.get("optimizers", {}).get("sgd", {})
    lr = opt_cfg.get("lr") if isinstance(opt_cfg, dict) and opt_cfg.get("lr") is not None else config.get("lr")
    if lr is None:
        raise ValueError("Thieu buoc hoc 'lr' trong config['optimizers']['sgd'] hoặc config['lr'].")
    lr_val = float(lr)
    if not (math.isfinite(lr_val) and lr_val > 0.0):
        raise ValueError(f"lr phai la so duong huu han, nhan duoc {lr_val}.")
    return lr_val

def _extract_batch_size(config: Dict[str, Any]) -> Optional[int]:
    opt_cfg = config.get("optimizers", {}).get("sgd", {})
    if isinstance(opt_cfg, dict) and opt_cfg.get("batch_size") is not None:
        return int(opt_cfg["batch_size"])
    if config.get("batch_size") is not None:
        return int(config["batch_size"])
    return None

def _full_grad_norm(objective: Dict[str, Any], x: np.ndarray) -> float:
    """Tinh chuan Euclid cua gradient day du tai x, ke ca khi chay SGD."""
    grad = np.asarray(objective["grad"](x), dtype=np.float64)
    if grad.shape != x.shape:
        raise ValueError(f"Gradient co shape {grad.shape} nhung x co shape {x.shape}.")
    if not np.all(np.isfinite(grad)):
        return float("nan")
    return float(np.linalg.norm(grad))

def toi_uu(
    objective: Dict[str, Any],
    x0: np.ndarray,
    config: Dict[str, Any],
    seed: Optional[int] = None,
    batch_indices: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Chay GD hoac SGD voi buoc hoc co dinh."""
    t0 = time.perf_counter()

    dtype = np.dtype(config.get("dtype", config.get("dtype_main", "float64")))
    if dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError(f"dtype phai la float32 hoac float64.")

    x = np.array(x0, dtype=dtype, copy=True)
    x_ref_64 = np.asarray(objective["x_ref"], dtype=np.float64)
    if x.shape != x_ref_64.shape:
        raise ValueError(f"x0 co shape {x.shape} nhung x_ref co shape {x_ref_64.shape}.")

    lr_val = _extract_lr(config)
    lr = dtype.type(lr_val)
    max_iter = int(config.get("max_iter", 2000))
    tol_rel = float(config.get("tol_rel", config.get("tol", 1e-3)))
    diverge_factor = float(config.get("diverge_factor", config.get("diverge_threshold", 1e6)))
    record_history = bool(config.get("record_history", False))
    stop_on_tol = bool(config.get("stop_on_tol", True))
    mode_cfg = str(config.get("mode", "auto")).lower()

    # Xác định dùng gradient đầy đủ (GD) hay gradient theo lô (SGD)
    has_grad_batch = "grad_batch" in objective and callable(objective["grad_batch"])
    use_batch = False
    batches = batch_indices

    if mode_cfg == "gd":
        use_batch = False
    elif batches is not None and has_grad_batch:
        if len(batches) == 0:
            raise ValueError("batch_indices khong duoc rong khi duoc truyen vao.")
        use_batch = True
    elif mode_cfg == "sgd":
        if not has_grad_batch:
            raise ValueError("Che do SGD yeu cau bai toan co ham `objective['grad_batch']`.")
        n_samples = objective.get("n_samples")
        if n_samples is None:
            raise ValueError("Che do SGD khi khong truyen batch_indices can `objective['n_samples']`.")
        b_size = _extract_batch_size(config) or 1
        batches = make_batch_indices(int(n_samples), b_size, max_iter, seed=seed)
        use_batch = True

    opt_label = "sgd" if use_batch else "gd"

    # Trường hợp điểm khởi tạo trùng nghiệm tham chiếu
    denom0 = float(np.linalg.norm(x.astype(np.float64) - x_ref_64))
    if denom0 == 0.0:
        elapsed_s = time.perf_counter() - t0
        return {
            "optimizer": opt_label,
            "x": x,
            "n_iter": 0,
            "status": "converged",
            "rel_err": 0.0,
            "elapsed_s": elapsed_s,
            "final_grad_norm": _full_grad_norm(objective, x),
            "dtype": str(dtype),
            "history": None,
        }

    n_batches = len(batches) if use_batch and batches is not None else 0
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

    with np.errstate(all="ignore"):
        for t in range(1, max_iter + 1):
            if use_batch and batches is not None:
                idx = batches[(t - 1) % n_batches]
                g = np.asarray(objective["grad_batch"](x, idx), dtype=dtype)
            else:
                g = np.asarray(objective["grad"](x), dtype=dtype)

            if not np.all(np.isfinite(g)):
                status = "numerical_error"
                break

            step = (lr * g).astype(dtype)
            x = (x - step).astype(dtype)
            n_iter = t

            if not np.all(np.isfinite(x)):
                status = "numerical_error"
                rel_err = float("nan")
                break

            rel_err = float(np.linalg.norm(x.astype(np.float64) - x_ref_64) / denom0)
            if not math.isfinite(rel_err):
                status = "numerical_error"
                break

            if record_history and history is not None:
                history["iter"].append(t)
                history["x"].append(x.copy())
                history["rel_err"].append(rel_err)
                history["grad"].append(g.copy())
                history["step"].append(step.copy())
                history["eff_lr"].append(np.full_like(x, lr, dtype=dtype))
                history["elapsed_s"].append(time.perf_counter() - t0)

            if rel_err > diverge_factor:
                status = "diverged"
                break
            if stop_on_tol and rel_err <= tol_rel:
                status = "converged"
                break

    elapsed_s = time.perf_counter() - t0
    # Tinh tai nghiem cuoi, ngoai khoang do thoi gian cua vong lap.
    final_grad_norm = float("nan") if status == "numerical_error" else _full_grad_norm(objective, x)
    return {
        "optimizer": opt_label,
        "x": x,
        "n_iter": n_iter,
        "status": status,
        "rel_err": rel_err,
        "elapsed_s": elapsed_s,
        "final_grad_norm": final_grad_norm,
        "dtype": str(dtype),
        "history": history,
    }

optimize = toi_uu

def run_gd(
    objective: Dict[str, Any],
    x0: np.ndarray,
    config: Dict[str, Any],
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Ham tien ich goi ro che do GD (toan bo gradient)."""
    return toi_uu(objective, x0, {**config, "mode": "gd"}, seed=seed, batch_indices=None)


def run_sgd(
    objective: Dict[str, Any],
    x0: np.ndarray,
    config: Dict[str, Any],
    seed: Optional[int] = None,
    batch_indices: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Ham tien ich goi ro che do SGD (lo ngau nhien)."""
    return toi_uu(objective, x0, {**config, "mode": "sgd"}, seed=seed, batch_indices=batch_indices)