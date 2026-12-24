import numpy as np
from scipy.special import expit
from .reference import giai_doi_chung_logistic


def tao_bai_toan_logistic(
    n_samples=1000,
    dim=64,
    sparsity=0.80,
    l2_reg=0.01,
    seed=42,
    ftol=0.0,
    gtol=1e-12,
    ref_max_iter=1000,
):
    rng = np.random.default_rng(seed)

    X = rng.standard_normal((n_samples, dim)).astype(np.float64)
    mask = rng.random((n_samples, dim)) >= sparsity
    X = X * mask
    actual_sparsity = float(np.mean(X == 0.0))

    w_true = rng.standard_normal(dim).astype(np.float64)
    logits = X @ w_true
    probs = expit(logits)
    y = np.where(rng.random(n_samples) < probs, 1.0, -1.0)

    X32 = X.astype(np.float32)
    y32 = y.astype(np.float32)

    def f(w):
        wv = np.asarray(w, dtype=np.float64)
        z = y * (X @ wv)
        loss = np.mean(np.logaddexp(0.0, -z))
        reg = 0.5 * l2_reg * float(np.dot(wv, wv))
        return float(loss + reg)

    def grad(w):
        is_f32 = getattr(w, "dtype", None) == np.float32
        if is_f32:
            z = y32 * (X32 @ w)
            coeff = (-expit(-z)).astype(np.float32)
            grad_data = (X32.T @ (coeff * y32)) / np.float32(n_samples)
            return grad_data + np.float32(l2_reg) * w
        wv = np.asarray(w, dtype=np.float64)
        z = y * (X @ wv)
        coeff = -expit(-z)
        grad_data = (X.T @ (coeff * y)) / n_samples
        return grad_data + l2_reg * wv

    def grad_batch(w, indices):
        idx = np.atleast_1d(np.asarray(indices, dtype=np.int64))
        is_f32 = getattr(w, "dtype", None) == np.float32
        if is_f32:
            Xb = X32[idx]
            yb = y32[idx]
            z = yb * (Xb @ w)
            coeff = (-expit(-z)).astype(np.float32)
            grad_data = (Xb.T @ (coeff * yb)) / np.float32(len(idx))
            return grad_data + np.float32(l2_reg) * w
        wv = np.asarray(w, dtype=np.float64)
        Xb = X[idx]
        yb = y[idx]
        z = yb * (Xb @ wv)
        coeff = -expit(-z)
        grad_data = (Xb.T @ (coeff * yb)) / len(idx)
        return grad_data + l2_reg * wv

    w_ref, grad_norm, err_bound, ref_info = giai_doi_chung_logistic(
        f,
        grad,
        dim,
        l2_reg,
        ftol=ftol,
        gtol=gtol,
        max_iter=ref_max_iter,
    )

    return {
        "name": f"logistic_n{n_samples}_d{dim}_sp{int(round(sparsity * 100))}",
        "n_samples": int(n_samples),
        "dim": int(dim),
        "X": X,
        "y": y,
        "l2_reg": float(l2_reg),
        "target_sparsity": float(sparsity),
        "actual_sparsity": actual_sparsity,
        "x_ref": w_ref,
        "ref_grad_norm": grad_norm,
        "ref_err_bound": err_bound,
        "ref_success": ref_info["success"],
        "ref_nit": ref_info["nit"],
        "ref_message": ref_info["message"],
        "f": f,
        "grad": grad,
        "grad_batch": grad_batch,
    }
