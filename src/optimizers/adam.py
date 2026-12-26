"""Cai dat thuat toan toi uu Adam (co hieu chinh do chech, epsilon ngoai can).

Cong thuc cap nhat tai buoc t >= 1:
    m_t     = beta1 * m_{t-1} + (1 - beta1) * g_t
    v_t     = beta2 * v_{t-1} + (1 - beta2) * (g_t * g_t)
    m_hat_t = m_t / (1 - beta1^t)
    v_hat_t = v_t / (1 - beta2^t)
    x_{t+1} = x_t - lr * m_hat_t / (sqrt(v_hat_t) + eps)

Phu trach: Bui Thanh Tin (Nhom 09 - De tai B4).
"""

import time
import numpy as np


def toi_uu(objective, x0, config, seed=None, batch_indices=None):
    """Chay thuat toan Adam theo giao dien chung cua nhom (muc 7.2).

    Tham so:
        objective: dict chua it nhat 'x_ref' va 'grad' (va 'grad_batch' neu dung lo).
        x0: vector khoi tao 1 chieu.
        config: dict cau hinh doc tu config.yaml.
        seed: hat giong (giu de dong bo giao dien chung).
        batch_indices: danh sach chi so lo dung chung (None neu dung full gradient).

    Tra ve:
        dict chua nghiem cuoi, so vong lap, trang thai, sai so, thoi gian va lich su.
    """
    # 1. Kiem tra dau vao co ban
    if "x_ref" not in objective or "grad" not in objective:
        raise ValueError("objective phai co it nhat 'x_ref' va 'grad'.")

    dtype = np.dtype(config.get("dtype", config.get("dtype_main", "float64")))
    if dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError(f"Adam chi ho tro float32 hoac float64, nhan duoc {dtype}.")

    x = np.array(x0, dtype=dtype, copy=True)
    x_ref_64 = np.asarray(objective["x_ref"], dtype=np.float64)

    if x.ndim != 1 or x_ref_64.ndim != 1:
        raise ValueError("x0 va x_ref phai la vector 1 chieu.")
    if x.shape != x_ref_64.shape:
        raise ValueError(f"Kich thuoc x0 {x.shape} khong khop x_ref {x_ref_64.shape}.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(x_ref_64)):
        raise ValueError("x0 va x_ref phai chua cac gia tri huu han.")

    # 2. Doc tham so Adam tu config
    opt_cfg = config["optimizers"]["adam"]
    for key in ("lr", "beta1", "beta2", "eps"):
        if opt_cfg.get(key) is None:
            raise ValueError(f"Thieu tham so config['optimizers']['adam']['{key}'].")

    lr_val = float(opt_cfg["lr"])
    beta1_val = float(opt_cfg["beta1"])
    beta2_val = float(opt_cfg["beta2"])
    eps_val = float(opt_cfg["eps"])

    if not np.isfinite(lr_val) or lr_val <= 0.0:
        raise ValueError(f"lr phai > 0 va huu han, nhan duoc {lr_val}.")
    if not np.isfinite(eps_val) or eps_val <= 0.0:
        raise ValueError(f"eps phai > 0 va huu han, nhan duoc {eps_val}.")
    if not (0.0 <= beta1_val < 1.0):
        raise ValueError(f"beta1 phai nam trong [0, 1), nhan duoc {beta1_val}.")
    if not (0.0 <= beta2_val < 1.0):
        raise ValueError(f"beta2 phai nam trong [0, 1), nhan duoc {beta2_val}.")

    max_iter = int(config["max_iter"])
    tol_rel = float(config["tol_rel"])
    diverge_factor = float(config["diverge_factor"])
    record_history = bool(config.get("record_history", False))

    if max_iter < 0:
        raise ValueError(f"max_iter phai >= 0, nhan duoc {max_iter}.")
    if not np.isfinite(tol_rel) or tol_rel < 0.0:
        raise ValueError(f"tol_rel phai >= 0 va huu han, nhan duoc {tol_rel}.")
    if not np.isfinite(diverge_factor) or diverge_factor <= 0.0:
        raise ValueError(f"diverge_factor phai > 0 va huu han, nhan duoc {diverge_factor}.")

    use_batch = batch_indices is not None
    if use_batch:
        if "grad_batch" not in objective:
            raise ValueError("Co batch_indices nhung objective khong co 'grad_batch'.")
        n_batches = len(batch_indices)
        if n_batches == 0:
            raise ValueError("batch_indices khong duoc rong.")

    # Ep kieu cac he so ve dung dtype lam viec (float32 hoac float64)
    lr = dtype.type(lr_val)
    beta1 = dtype.type(beta1_val)
    beta2 = dtype.type(beta2_val)
    eps = dtype.type(eps_val)
    one = dtype.type(1.0)
    one_minus_b1 = one - beta1
    one_minus_b2 = one - beta2

    # 3. Khoi tao trang thai va bat dau do thoi gian
    t0 = time.perf_counter()
    denom0 = float(np.linalg.norm(x.astype(np.float64) - x_ref_64))

    # Truong hop diem khoi tao trung ngay voi nghiem doi chung
    if denom0 == 0.0:
        elapsed_s = time.perf_counter() - t0
        g_final = np.asarray(objective["grad"](x), dtype=dtype)
        final_grad_norm = (
            float(np.linalg.norm(g_final.astype(np.float64)))
            if g_final.shape == x.shape and np.all(np.isfinite(g_final))
            else float("nan")
        )
        history = None
        if record_history:
            history = {
                "iter": [0],
                "x": [x.copy()],
                "rel_err": [0.0],
                "grad": [],
                "step": [],
                "eff_lr": [],
                "m_hat": [],
                "v_hat": [],
                "second_moment": [],
                "elapsed_s": [0.0],
            }
        return {
            "optimizer": "adam",
            "x": x,
            "n_iter": 0,
            "status": "converged",
            "rel_err": 0.0,
            "elapsed_s": elapsed_s,
            "final_grad_norm": final_grad_norm,
            "dtype": str(dtype),
            "history": history,
        }

    m = np.zeros_like(x, dtype=dtype)
    v = np.zeros_like(x, dtype=dtype)
    beta1_pow = one
    beta2_pow = one

    rel_err = 1.0
    status = "converged" if rel_err <= tol_rel else "max_iter"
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
            "m_hat": [],
            "v_hat": [],
            "second_moment": [],  # luu v_hat de tuong thich diagnostics.py (sqrt(v_hat) / eps)
            "elapsed_s": [0.0],
        }

    # 4. Vong lap cap nhat Adam
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if status != "converged":
            for t in range(1, max_iter + 1):
                if use_batch:
                    idx = batch_indices[(t - 1) % n_batches]
                    g = np.asarray(objective["grad_batch"](x, idx), dtype=dtype)
                else:
                    g = np.asarray(objective["grad"](x), dtype=dtype)

                if g.shape != x.shape:
                    raise ValueError(f"Kich thuoc gradient {g.shape} khong khop x {x.shape}.")
                if not np.all(np.isfinite(g)):
                    status = "numerical_error"
                    rel_err = float("nan")
                    break

                # Cap nhat momen bac nhat va bac hai
                m = beta1 * m + one_minus_b1 * g
                v = beta2 * v + one_minus_b2 * (g * g)

                # Hieu chinh do chech cho cac vong lap dau
                beta1_pow = beta1_pow * beta1
                beta2_pow = beta2_pow * beta2
                m_hat = m / (one - beta1_pow)
                v_hat = v / (one - beta2_pow)

                # Tinh buoc hoc hieu dung theo tung toa do va cap nhat x
                denom = np.sqrt(v_hat) + eps
                eff_lr = lr / denom
                step = eff_lr * m_hat
                x_new = x - step

                if not np.all(np.isfinite(v_hat)) or not np.all(np.isfinite(x_new)):
                    status = "numerical_error"
                    rel_err = float("nan")
                    break

                x = x_new.astype(dtype, copy=False)
                n_iter = t
                rel_err = float(np.linalg.norm(x.astype(np.float64) - x_ref_64) / denom0)

                if history is not None:
                    history["iter"].append(t)
                    history["x"].append(x.copy())
                    history["rel_err"].append(rel_err)
                    history["grad"].append(g.copy())
                    history["step"].append(step.copy())
                    history["eff_lr"].append(eff_lr.copy())
                    history["m_hat"].append(m_hat.copy())
                    history["v_hat"].append(v_hat.copy())
                    history["second_moment"].append(v_hat.copy())
                    history["elapsed_s"].append(time.perf_counter() - t0)

                if rel_err <= tol_rel:
                    status = "converged"
                    break
                if rel_err > diverge_factor:
                    status = "diverged"
                    break

    elapsed_s = time.perf_counter() - t0

    # Tinh chuan gradient tai nghiem cuoi (nam ngoai khoang do thoi gian)
    final_grad_norm = float("nan")
    if status != "numerical_error" and np.all(np.isfinite(x)):
        g_final = np.asarray(objective["grad"](x), dtype=np.float64)
        if g_final.shape != x.shape:
            raise ValueError(f"Kich thuoc gradient {g_final.shape} khong khop x {x.shape}.")
        if np.all(np.isfinite(g_final)):
            final_grad_norm = float(np.linalg.norm(g_final))

    return {
        "optimizer": "adam",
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
