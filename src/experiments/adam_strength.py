"""Thi nghiem thuan cho Adam: Hessian duong cheo co so dieu kien lon (muc 4.1).

Muc tieu:
- Khao sat hanh vi cua Adam tren bai toan bac hai Hessian cheo voi cac muc kappa(A).
- Thu thap so vong lap, thoi gian, sai so theo toa do va buoc hoc hieu dung theo toa do.
- Cung cap ham hieu chinh buoc hoc (lr) cho Adam tren tap hat giong tach roi
  (cung ngan sach lua chon voi RMSProp, tranh ro ri du lieu thi nghiem).
- Ve quy dao 2D minh hoa cho truong hop A = diag(1, 1000).

Phu trach: Bui Thanh Tin (Nhom 09 - De tai B4).
"""

import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import yaml

from src.optimizers.adam import toi_uu as adam_optimize
from src.problems.quadratic import tao_bai_toan_bac_hai
from src.problems.logistic import tao_bai_toan_logistic
from src.problems.tiny_gradient import tao_bai_toan_gradient_nho

REPO_ROOT = Path(__file__).resolve().parents[2]


def doc_cau_hinh(config_path="config.yaml"):
    """Doc tep config.yaml bang duong dan tuong doi tu goc du an."""
    path = Path(config_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def tao_diem_khoi_tao(dim, run_seed, init_scale=1.0):
    """Sinh diem khoi tao x0 giong quy uoc chung cua run_all.py."""
    rng = np.random.default_rng(run_seed)
    return init_scale * rng.standard_normal(dim).astype(np.float64)


def chuan_bi_config_adam(config, adam_lr=None, record_history=False):
    """Tao ban sao config voi lr cua Adam va co record_history."""
    cfg = copy.deepcopy(config)
    cfg["record_history"] = bool(record_history)
    if adam_lr is not None:
        cfg["optimizers"]["adam"]["lr"] = float(adam_lr)
    if cfg["optimizers"]["adam"].get("lr") is None:
        raise ValueError(
            "config['optimizers']['adam']['lr'] dang la null. "
            "Hay truyen --lr hoac chay hieu_chinh_lr_adam() truoc."
        )
    return cfg


def hieu_chinh_lr_adam(config, lr_candidates=None):
    """Chon buoc hoc lr cho Adam tren cac hat giong tach roi voi thi nghiem chinh.

    Dung cung luoi lr va tap hat giong (seed + 10000 .. + 10002) nhu phan hieu chinh
    cua RMSProp trong config.yaml de bao dam cong bang giua cac thuat toan.
    """
    cal_cfg = config.get("rmsprop_calibration", {})
    if lr_candidates is None:
        lr_candidates = cal_cfg.get("learning_rates", [0.0001, 0.001, 0.01, 0.1, 0.3])

    base_seed = int(config["seed"])
    seed_offset = int(cal_cfg.get("seed_offset", 10000))
    n_cal_seeds = int(cal_cfg.get("num_seeds", 3))
    cal_seeds = [base_seed + seed_offset + i for i in range(n_cal_seeds)]
    init_scale = float(config.get("init_scale", 1.0))
    budget = int(config["max_iter"])

    # Dung tap bai toan dai dien giong run_all.py (bo qua ca stochastic)
    q_cfg = config["problems"]["quadratic"]
    l_cfg = config["problems"]["logistic"]
    t_cfg = config["problems"]["tiny_gradient"]
    ref_cfg = config.get("reference", {})

    base_rng = np.random.default_rng(base_seed)
    x_true_q = base_rng.standard_normal(int(q_cfg["dim"])).astype(np.float64)

    cal_problems = []
    for k in q_cfg["condition_numbers"]:
        cal_problems.append(
            tao_bai_toan_bac_hai(
                dim=int(q_cfg["dim"]),
                kappa=float(k),
                angle_deg=0.0,
                seed=base_seed,
                x_true=x_true_q,
            )
        )
    for sp in l_cfg["sparsities"]:
        cal_problems.append(
            tao_bai_toan_logistic(
                n_samples=int(l_cfg["n_samples"]),
                dim=int(l_cfg["dim"]),
                sparsity=float(sp),
                l2_reg=float(l_cfg["l2_reg"]),
                seed=base_seed,
                ftol=float(ref_cfg.get("ftol", 0.0)),
                gtol=float(ref_cfg.get("gtol", 1e-12)),
                ref_max_iter=int(ref_cfg.get("max_iter", 1000)),
            )
        )
    for delta in t_cfg["deltas"]:
        cal_problems.append(
            tao_bai_toan_gradient_nho(
                dim=int(t_cfg["dim"]),
                delta=float(delta),
                n_small=int(t_cfg["n_small_coords"]),
                seed=base_seed,
            )
        )

    scores = []
    for lr in lr_candidates:
        cfg = chuan_bi_config_adam(config, adam_lr=lr, record_history=False)
        steps_list = []
        errs_list = []
        n_conv = 0
        for prob in cal_problems:
            dim = prob["x_ref"].size
            for s in cal_seeds:
                x0 = tao_diem_khoi_tao(dim, s, init_scale=init_scale)
                res = adam_optimize(prob, x0, cfg, seed=s)
                if res["status"] == "converged":
                    n_conv += 1
                    steps_list.append(res["n_iter"])
                else:
                    steps_list.append(budget)
                if res["status"] == "numerical_error":
                    errs_list.append(np.inf)
                else:
                    errs_list.append(res["rel_err"])
        scores.append(
            {
                "lr": float(lr),
                "n_runs": len(steps_list),
                "converged": n_conv,
                "mean_capped_steps": float(np.mean(steps_list)),
                "median_rel_err": float(np.median(errs_list)),
            }
        )

    scores.sort(key=lambda r: (r["mean_capped_steps"], r["median_rel_err"], r["lr"]))
    return scores


def chay_thi_nghiem_thuan(config, adam_lr=None):
    """Chay Adam tren Hessian duong cheo voi cac muc kappa(A) trong config.yaml.

    Tra ve danh sach dong ket qua chi tiet gom:
    - so vong lap, thoi gian, sai so tuong doi
    - sai so tai toa do do cong nho nhat (lambda_min) va lon nhat (lambda_max)
    - buoc hoc hieu dung trung binh tai hai toa do bien do (de minh hoa co che thich nghi)
    """
    cfg = chuan_bi_config_adam(config, adam_lr=adam_lr, record_history=True)
    base_seed = int(config["seed"])
    num_seeds = int(config["num_seeds"])
    init_scale = float(config.get("init_scale", 1.0))

    q_cfg = config["problems"]["quadratic"]
    dim = int(q_cfg["dim"])
    kappas = [float(k) for k in q_cfg["condition_numbers"]]

    base_rng = np.random.default_rng(base_seed)
    x_true_base = base_rng.standard_normal(dim).astype(np.float64)

    rows = []
    for kappa in kappas:
        prob = tao_bai_toan_bac_hai(
            dim=dim,
            kappa=kappa,
            angle_deg=0.0,
            seed=base_seed,
            x_true=x_true_base,
        )
        for s in range(num_seeds):
            run_seed = base_seed + 1000 + s
            x0 = tao_diem_khoi_tao(dim, run_seed, init_scale=init_scale)
            res = adam_optimize(prob, x0, cfg, seed=run_seed)

            x_final = np.asarray(res["x"], dtype=np.float64)
            coord_err = np.abs(x_final - prob["x_ref"])

            hist = res.get("history")
            if hist and hist["eff_lr"]:
                eff_arr = np.asarray(hist["eff_lr"], dtype=np.float64)
                eff_min_eig = float(np.mean(eff_arr[:, 0]))
                eff_max_eig = float(np.mean(eff_arr[:, -1]))
                eff_ratio = eff_min_eig / eff_max_eig if eff_max_eig > 0 else float("nan")
            else:
                eff_min_eig = float("nan")
                eff_max_eig = float("nan")
                eff_ratio = float("nan")

            rows.append(
                {
                    "bai_toan": prob["name"],
                    "kappa": prob["actual_kappa"],
                    "r_off": prob["r_off"],
                    "seed": run_seed,
                    "lr": cfg["optimizers"]["adam"]["lr"],
                    "so_vong_lap": res["n_iter"],
                    "trang_thai": res["status"],
                    "sai_so": res["rel_err"],
                    "thoi_gian_s": res["elapsed_s"],
                    "err_coord_lambda_min": float(coord_err[0]),
                    "err_coord_lambda_max": float(coord_err[-1]),
                    "mean_eff_lr_lambda_min": eff_min_eig,
                    "mean_eff_lr_lambda_max": eff_max_eig,
                    "eff_lr_ratio_min_over_max": eff_ratio,
                }
            )
    return rows


def ve_quy_dao_2d_duong_cheo(config, adam_lr=None, out_path=None):
    """Ve quy dao hoi tu cua Adam tren ham 2D f(x1, x2) = 0.5 * (x1^2 + 1000 * x2^2)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = chuan_bi_config_adam(config, adam_lr=adam_lr, record_history=True)
    prob = tao_bai_toan_bac_hai(
        dim=2,
        kappa=1000.0,
        angle_deg=0.0,
        seed=int(config["seed"]),
        x_true=np.array([0.0, 0.0], dtype=np.float64),
    )
    x0 = np.array([2.0, 0.5], dtype=np.float64)
    res = adam_optimize(prob, x0, cfg, seed=int(config["seed"]))
    traj = np.asarray(res["history"]["x"], dtype=np.float64)

    # Ve duong dong muc
    x1_grid = np.linspace(-0.5, 2.5, 200)
    x2_grid = np.linspace(-0.8, 0.8, 200)
    X1, X2 = np.meshgrid(x1_grid, x2_grid)
    Z = 0.5 * (X1 ** 2 + 1000.0 * (X2 ** 2))

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    levels = np.geomspace(1e-2, 200.0, 12)
    ax.contour(X1, X2, Z, levels=levels, cmap="Greys", alpha=0.6)
    ax.plot(traj[:, 0], traj[:, 1], "-o", markersize=2.5, linewidth=1.4, label=f"Adam ({res['n_iter']} steps)")
    ax.scatter([x0[0]], [x0[1]], color="tab:green", s=50, zorder=5, label="Start $x_0$")
    ax.scatter([0.0], [0.0], color="tab:red", marker="*", s=90, zorder=5, label="Optimum $x^\\star$")
    ax.set_xlabel("$x_1$ ($\\lambda_1 = 1$)")
    ax.set_ylabel("$x_2$ ($\\lambda_2 = 1000$)")
    ax.set_title("Adam trajectory on diagonal Hessian ($\\kappa = 1000$)")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)

    if out_path is None:
        out_path = REPO_ROOT / config.get("paths", {}).get("figures_dir", "results/figures") / "adam_diag_2d_trajectory.png"
    else:
        out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path, res


def ghi_csv(path, rows):
    """Luu danh sach dict thanh tep CSV."""
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Chay thi nghiem thuan cho Adam (muc 4.1).")
    parser.add_argument("--config", default="config.yaml", help="Duong dan tuong doi toi config.yaml.")
    parser.add_argument("--lr", type=float, default=None, help="Buoc hoc Adam (neu config.yaml dang de null).")
    parser.add_argument("--calibrate", action="store_true", help="Chay hieu chinh lr cho Adam tren seed rieng.")
    args = parser.parse_args()

    config = doc_cau_hinh(args.config)
    tables_dir = REPO_ROOT / config.get("paths", {}).get("tables_dir", "results/tables")

    adam_lr = args.lr if args.lr is not None else config["optimizers"]["adam"].get("lr")
    if args.calibrate or adam_lr is None:
        scores = hieu_chinh_lr_adam(config)
        ghi_csv(tables_dir / "adam_calibration.csv", scores)
        adam_lr = scores[0]["lr"]
        print(f"[CALIBRATION] Recommended Adam lr = {adam_lr}")
        for row in scores:
            print(
                f"  lr={row['lr']:<7g} | converged={row['converged']}/{row['n_runs']} "
                f"| mean_steps={row['mean_capped_steps']:.1f} | median_err={row['median_rel_err']:.3e}"
            )

    rows = chay_thi_nghiem_thuan(config, adam_lr=adam_lr)
    out_csv = tables_dir / "adam_strength_diag.csv"
    ghi_csv(out_csv, rows)
    print(f"[OK] Da luu {len(rows)} dong vao {out_csv.relative_to(REPO_ROOT).as_posix()}")

    fig_path, res2d = ve_quy_dao_2d_duong_cheo(config, adam_lr=adam_lr)
    print(
        f"[OK] Da luu hinh 2D: {fig_path.relative_to(REPO_ROOT).as_posix()} "
        f"(status={res2d['status']}, n_iter={res2d['n_iter']})"
    )


if __name__ == "__main__":
    main()
