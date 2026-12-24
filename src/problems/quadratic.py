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
