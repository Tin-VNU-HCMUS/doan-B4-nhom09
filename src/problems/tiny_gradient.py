import numpy as np


def tao_bai_toan_gradient_nho(dim=64, delta=1e-6, n_small=32, seed=42):
    dim = int(dim)
    n_small = int(n_small)
    delta = float(delta)

    if dim <= 0:
        raise ValueError(f"dim must be > 0, got {dim}")
    if not np.isfinite(delta) or delta <= 0.0:
        raise ValueError(f"delta must be finite and > 0, got {delta}")
    if not (0 <= n_small <= dim):
        raise ValueError(f"n_small must be in [0, {dim}], got {n_small}")

    rng = np.random.default_rng(seed)

    a = np.ones(dim, dtype=np.float64)
    if n_small > 0:
        a[-n_small:] = float(delta)
    normal_idx = np.arange(0, dim - n_small, dtype=np.int64)
    small_idx = np.arange(dim - n_small, dim, dtype=np.int64)

    x_star = rng.standard_normal(dim).astype(np.float64)
    a32 = a.astype(np.float32)
    x_star32 = x_star.astype(np.float32)

    def f(x):
        xv = np.asarray(x, dtype=np.float64)
        diff = xv - x_star
        return float(0.5 * np.sum(a * diff * diff))

    def grad(x):
        if getattr(x, "dtype", None) == np.float32:
            return a32 * (x - x_star32)
        xv = np.asarray(x, dtype=np.float64)
        return a * (xv - x_star)

    return {
        "name": f"tiny_grad_d{dim}_delta{delta:.0e}",
        "a": a,
        "delta": float(delta),
        "n_small": int(n_small),
        "normal_idx": normal_idx,
        "small_idx": small_idx,
        "lambda_min": float(min(1.0, delta)),
        "lambda_max": float(max(1.0, delta)),
        "actual_kappa": float(max(1.0, delta) / min(1.0, delta)),
        "x_true": x_star,
        "x_ref": x_star,
        "ref_residual": 0.0,
        "f": f,
        "grad": grad,
    }
