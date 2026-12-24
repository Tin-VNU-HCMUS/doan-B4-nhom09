import warnings
import numpy as np
from scipy.optimize import minimize


def giai_doi_chung_bac_hai(A, b):
    A64 = np.asarray(A, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    x_ref = np.linalg.solve(A64, b64)
    residual = float(np.linalg.norm(A64 @ x_ref - b64))
    return x_ref, residual


def giai_doi_chung_logistic(f, grad, dim, l2_reg, ftol=0.0, gtol=1e-12, max_iter=1000):
    w0 = np.zeros(dim, dtype=np.float64)
    res = minimize(
        f,
        w0,
        jac=grad,
        method="L-BFGS-B",
        options={"ftol": float(ftol), "gtol": float(gtol), "maxiter": int(max_iter)},
    )
    w_ref = res.x.astype(np.float64)
    grad_norm = float(np.linalg.norm(grad(w_ref)))
    err_bound = grad_norm / float(l2_reg)  # ||w_ref - w*||_2 <= ||grad||_2 / lambda
    ref_info = {
        "success": bool(res.success),
        "nit": int(res.nit),
        "message": str(res.message),
    }
    if not res.success:
        warnings.warn(
            f"L-BFGS-B reference solver did not fully converge "
            f"(grad_norm={grad_norm:.3e}, message={res.message}).",
            RuntimeWarning,
            stacklevel=2,
        )
    return w_ref, grad_norm, err_bound, ref_info
