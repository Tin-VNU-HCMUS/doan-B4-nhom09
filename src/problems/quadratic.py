import numpy as np
from .reference import giai_doi_chung_bac_hai


def _tao_ma_tran_xoay(dim, angle_deg, rotation_mode="givens", rng=None):
    if angle_deg == 0.0:
        return np.eye(dim, dtype=np.float64)

    if dim == 2:
        theta = np.deg2rad(angle_deg)
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, -s], [s, c]], dtype=np.float64)

    if rotation_mode == "random_orthogonal":
        if rng is None:
            rng = np.random.default_rng()
        M = rng.standard_normal((dim, dim))
        Q, _ = np.linalg.qr(M)
        return Q.astype(np.float64)

    if rotation_mode == "givens":
        # Xoay tung cap truc doi xung (k, dim - 1 - k) de ghep tri rieng nho voi lon,
        # giup r_off tang don dieu theo goc xoay trong [0, 45] do.
        theta = np.deg2rad(angle_deg)
        c, s = np.cos(theta), np.sin(theta)
        Q = np.eye(dim, dtype=np.float64)
        for k in range(dim // 2):
            i, j = k, dim - 1 - k
            Q[i, i] = c
            Q[i, j] = -s
            Q[j, i] = s
            Q[j, j] = c
        return Q

    raise ValueError(f"Unsupported rotation_mode: {rotation_mode!r}")


def tao_bai_toan_bac_hai(
    dim=64,
    kappa=1000.0,
    angle_deg=0.0,
    seed=42,
    rotation_mode="givens",
    x_true=None,
    rotate_x_true=False,
):
    rng = np.random.default_rng(seed)
    eigs = np.geomspace(1.0, float(kappa), dim).astype(np.float64)
    D = np.diag(eigs)

    Q = _tao_ma_tran_xoay(
        dim=dim,
        angle_deg=float(angle_deg),
        rotation_mode=rotation_mode,
        rng=rng,
    )

    A = Q.T @ D @ Q
    # Dam bao doi xung so hoc tuyet doi sau phep nhan ma tran
    A = 0.5 * (A + A.T)

    if x_true is None:
        x_true_vec = rng.standard_normal(dim).astype(np.float64)
    else:
        x_true_vec = np.asarray(x_true, dtype=np.float64).copy()

    if rotate_x_true:
        x_true_vec = Q.T @ x_true_vec

    b = A @ x_true_vec
    x_ref, ref_residual = giai_doi_chung_bac_hai(A, b)
    ref_err_vs_true = float(np.linalg.norm(x_ref - x_true_vec))

    off_diag = A - np.diag(np.diag(A))
    norm_A = np.linalg.norm(A, "fro")
    r_off = float(np.linalg.norm(off_diag, "fro") / norm_A) if norm_A > 0 else 0.0

    eigvals = np.linalg.eigvalsh(A)
    lambda_min = float(eigvals[0])
    lambda_max = float(eigvals[-1])
    actual_kappa = float(lambda_max / lambda_min) if lambda_min > 0 else float("inf")

    def f(x):
        xv = np.asarray(x, dtype=np.float64)
        return float(0.5 * (xv @ (A @ xv)) - (b @ xv))

    def grad(x):
        xv = np.asarray(x, dtype=x.dtype if hasattr(x, "dtype") else np.float64)
        if xv.dtype == np.float32:
            return (A.astype(np.float32) @ xv) - b.astype(np.float32)
        return A @ xv - b

    angle_tag = int(angle_deg) if float(angle_deg).is_integer() else angle_deg
    mode_tag = "randQ" if (rotation_mode == "random_orthogonal" and angle_deg != 0.0 and dim > 2) else f"ang{angle_tag}"

    return {
        "name": f"quadratic_d{dim}_k{int(kappa)}_{mode_tag}",
        "A": A,
        "b": b,
        "Q": Q,
        "D": D,
        "eigs": eigs,
        "lambda_min": lambda_min,
        "lambda_max": lambda_max,
        "kappa": float(kappa),
        "actual_kappa": actual_kappa,
        "angle_deg": float(angle_deg),
        "rotation_mode": rotation_mode,
        "r_off": r_off,
        "x_true": x_true_vec,
        "x_ref": x_ref,
        "ref_residual": ref_residual,
        "ref_err_vs_true": ref_err_vs_true,
        "f": f,
        "grad": grad,
    }


def tao_bai_toan_nghich_sgd(dim=64, c_values=(0.9, 1.1), seed=42):
    """Sinh bai toan bac hai tong huu han cho thi nghiem nghich 2 (muc 4.3):
        f_i(x) = (c_i / 2) * ||x - x*||^2,   c_i trong c_values (xac suat bang nhau)
        f(x)   = (mean(c) / 2) * ||x - x*||^2
    Khi c_values = (0.9, 1.1), mean(c) = 1 va voi SGD (eta = 1):
        ||x_{t+1} - x*||_2 = 0.1 * ||x_t - x*||_2.
    """
    dim = int(dim)
    if dim <= 0:
        raise ValueError(f"dim must be > 0, got {dim}")

    c_arr = np.asarray(c_values, dtype=np.float64)
    if c_arr.ndim != 1 or c_arr.size < 2:
        raise ValueError("c_values must be a 1D sequence with at least 2 elements.")
    if not np.all(np.isfinite(c_arr)) or np.any(c_arr <= 0.0):
        raise ValueError(f"c_values must be finite and > 0, got {c_values}.")

    rng = np.random.default_rng(seed)
    x_star = rng.standard_normal(dim).astype(np.float64)
    c_mean = float(np.mean(c_arr))

    c_arr32 = c_arr.astype(np.float32)
    c_mean32 = np.float32(c_mean)
    x_star32 = x_star.astype(np.float32)

    def f(x):
        xv = np.asarray(x, dtype=np.float64)
        diff = xv - x_star
        return float(0.5 * c_mean * np.dot(diff, diff))

    def grad(x):
        if getattr(x, "dtype", None) == np.float32:
            return c_mean32 * (x - x_star32)
        xv = np.asarray(x, dtype=np.float64)
        return c_mean * (xv - x_star)

    def grad_batch(x, indices):
        idx = np.atleast_1d(np.asarray(indices, dtype=np.int64))
        if idx.size == 0:
            raise ValueError("indices must not be empty.")
        if np.any(idx < 0) or np.any(idx >= c_arr.size):
            raise ValueError(f"indices must be in [0, {c_arr.size - 1}], got {idx}.")
        if getattr(x, "dtype", None) == np.float32:
            c_batch = np.float32(np.mean(c_arr32[idx]))
            return c_batch * (x - x_star32)
        xv = np.asarray(x, dtype=np.float64)
        c_batch = float(np.mean(c_arr[idx]))
        return c_batch * (xv - x_star)

    return {
        "name": f"sgd_counterexample_d{dim}",
        "dim": dim,
        "c_values": c_arr,
        "c_mean": c_mean,
        "n_components": int(c_arr.size),
        "lambda_min": c_mean,
        "lambda_max": c_mean,
        "actual_kappa": 1.0,
        "r_off": 0.0,
        "x_true": x_star,
        "x_ref": x_star,
        "ref_residual": 0.0,
        "f": f,
        "grad": grad,
        "grad_batch": grad_batch,
    }


def tao_chuoi_chi_so_lo(n_components, max_iter, seed):
    """Sinh truoc chuoi chi so ngau nhien dung chung cho ca bon thuat toan."""
    n_components = int(n_components)
    max_iter = int(max_iter)
    if n_components <= 0:
        raise ValueError(f"n_components must be > 0, got {n_components}")
    if max_iter < 0:
        raise ValueError(f"max_iter must be >= 0, got {max_iter}")
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_components, size=max_iter, dtype=np.int64)


def tao_diem_khoi_tao_lech_thang(x_star, scale_min=1e-2, scale_max=1e2, seed=42):
    """Sinh x0 sao cho |x0_i - x_star_i| trai deu theo thang log tu scale_min den scale_max."""
    x_star = np.asarray(x_star, dtype=np.float64)
    dim = x_star.size
    scale_min = float(scale_min)
    scale_max = float(scale_max)
    if scale_min <= 0.0 or scale_max < scale_min:
        raise ValueError(
            f"Require 0 < scale_min <= scale_max, got ({scale_min}, {scale_max})."
        )
    rng = np.random.default_rng(seed)
    mags = np.geomspace(scale_min, scale_max, dim).astype(np.float64)
    rng.shuffle(mags)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=dim)
    return x_star + signs * mags
