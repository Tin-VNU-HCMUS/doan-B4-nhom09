"""Thi nghiem nghich cho Adam:
1) Hessian xoay theo cac goc theta trong {0, 15, 30, 45} do (muc 4.2 + hinh H2).
2) Bai toan tong huu han dang huong c_i trong {0.9, 1.1} (muc 4.3 - phan cua Adam;
   ho tro truyen them cac thuat toan khac nhu SGD khi tich hop chung).

Phu trach: Bui Thanh Tin (Nhom 09 - De tai B4).
"""

import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import yaml

from src.optimizers.adam import toi_uu as adam_optimize
from src.problems.quadratic import (
    tao_bai_toan_bac_hai,
    tao_bai_toan_nghich_sgd,
    tao_chuoi_chi_so_lo,
    tao_diem_khoi_tao_lech_thang,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def doc_cau_hinh(config_path="config.yaml"):
    """Doc tep config.yaml bang duong dan tuong doi tu goc du an."""
    path = Path(config_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def chuan_bi_config_adam(config, adam_lr=None, record_history=False):
    """Tao ban sao config voi lr cua Adam."""
    cfg = copy.deepcopy(config)
    cfg["record_history"] = bool(record_history)
    if adam_lr is not None:
        cfg["optimizers"]["adam"]["lr"] = float(adam_lr)
    if cfg["optimizers"]["adam"].get("lr") is None:
        raise ValueError(
            "config['optimizers']['adam']['lr'] dang la null. "
            "Hay truyen --lr khi chay doc lap."
        )
    return cfg


def chay_thi_nghiem_hessian_xoay(config, adam_lr=None):
    """Thi nghiem nghich 1 (muc 4.2): giu nguyen pho Hessian (kappa lon),
    xoay he toa do theo goc theta trong rotation_angles_deg va xoay dong thoi x0, x*.
    """
    cfg = chuan_bi_config_adam(config, adam_lr=adam_lr, record_history=False)
    base_seed = int(config["seed"])
    num_seeds = int(config["num_seeds"])
    init_scale = float(config.get("init_scale", 1.0))

    q_cfg = config["problems"]["quadratic"]
    dim = int(q_cfg["dim"])
    max_kappa = float(max(q_cfg["condition_numbers"]))
    angles = [float(a) for a in q_cfg["rotation_angles_deg"]]
    rot_mode = q_cfg.get("rotation_mode", "givens")
    rotate_init_and_ref = bool(q_cfg.get("rotate_init_and_ref", True))

    base_rng = np.random.default_rng(base_seed)
    x_true_base = base_rng.standard_normal(dim).astype(np.float64)

    rows = []
    for ang in angles:
        prob = tao_bai_toan_bac_hai(
            dim=dim,
            kappa=max_kappa,
            angle_deg=ang,
            seed=base_seed,
            rotation_mode=rot_mode if ang != 0.0 else "givens",
            x_true=x_true_base,
            rotate_x_true=(rotate_init_and_ref and ang != 0.0),
        )
        rotate_Q = prob["Q"] if (rotate_init_and_ref and ang != 0.0) else None

        for s in range(num_seeds):
            run_seed = base_seed + 1000 + s
            rng = np.random.default_rng(run_seed)
            x0 = init_scale * rng.standard_normal(dim).astype(np.float64)
            if rotate_Q is not None:
                x0 = rotate_Q.T @ x0

            res = adam_optimize(prob, x0, cfg, seed=run_seed)
            rows.append(
                {
                    "bai_toan": prob["name"],
                    "angle_deg": ang,
                    "kappa": prob["actual_kappa"],
                    "r_off": prob["r_off"],
                    "seed": run_seed,
                    "lr": cfg["optimizers"]["adam"]["lr"],
                    "so_vong_lap": res["n_iter"],
                    "trang_thai": res["status"],
                    "sai_so": res["rel_err"],
                    "thoi_gian_s": res["elapsed_s"],
                }
            )
    return rows


def ve_hinh_H2_quy_dao_xoay(config, adam_lr=None, out_path=None):
    """Ve hinh H2: Quy dao hoi tu cua Adam tren duong dong muc 2D truoc va sau phep xoay.

    Giu nguyen pho D = diag(1, 1000) va xoay dong thoi Q_theta, x0, x* de bao toan
    cau truc hinh hoc ban dau (muc 4.2).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = chuan_bi_config_adam(config, adam_lr=adam_lr, record_history=True)
    angles = [float(a) for a in config["problems"]["quadratic"]["rotation_angles_deg"]]
    max_kappa = float(max(config["problems"]["quadratic"]["condition_numbers"]))
    base_seed = int(config["seed"])

    x_true_base = np.array([0.0, 0.0], dtype=np.float64)
    x0_base = np.array([2.0, 0.5], dtype=np.float64)

    n_panels = len(angles)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.2 * n_panels, 4.0), squeeze=False)
    axes = axes[0]

    for ax, ang in zip(axes, angles):
        prob = tao_bai_toan_bac_hai(
            dim=2,
            kappa=max_kappa,
            angle_deg=ang,
            seed=base_seed,
            rotation_mode="givens",
            x_true=x_true_base,
            rotate_x_true=(ang != 0.0),
        )
        Q = prob["Q"]
        x0 = (Q.T @ x0_base) if ang != 0.0 else x0_base.copy()
        res = adam_optimize(prob, x0, cfg, seed=base_seed)
        traj = np.asarray(res["history"]["x"], dtype=np.float64)

        # Luoi ve duong dong muc bao quanh quy dao
        lim = max(2.5, float(np.max(np.abs(traj))) * 1.15)
        grid = np.linspace(-lim, lim, 180)
        X1, X2 = np.meshgrid(grid, grid)
        A = prob["A"]
        Z = 0.5 * (A[0, 0] * X1 ** 2 + 2.0 * A[0, 1] * X1 * X2 + A[1, 1] * X2 ** 2)

        levels = np.geomspace(1e-2, max(1.0, float(prob["f"](x0)) * 2.0), 10)
        ax.contour(X1, X2, Z, levels=levels, cmap="Greys", alpha=0.55)
        ax.plot(traj[:, 0], traj[:, 1], "-o", markersize=2.0, linewidth=1.2, color="tab:blue")
        ax.scatter([x0[0]], [x0[1]], color="tab:green", s=35, zorder=5, label="$x_0$")
        ax.scatter([0.0], [0.0], color="tab:red", marker="*", s=70, zorder=5, label="$x^\\star$")
        ax.set_title(
            f"$\\theta = {int(ang)}^\\circ$ ($r_{{\\mathrm{{off}}}} = {prob['r_off']:.2f}$)\n"
            f"Adam: {res['n_iter']} steps ({res['status']})",
            fontsize=9.5,
        )
        ax.set_xlabel("$x_1$")
        ax.set_ylabel("$x_2$")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle=":", alpha=0.45)

    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"H2: Adam trajectory before and after Hessian rotation ($\\kappa = {int(max_kappa)}$)", fontsize=11)

    if out_path is None:
        out_path = REPO_ROOT / config.get("paths", {}).get("figures_dir", "results/figures") / "H2_hessian_rotation_trajectory.png"
    else:
        out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def chay_thi_nghiem_nghich_ca_sgd(config, adam_lr=None, extra_optimizers=None):
    """Thi nghiem nghich 2 (muc 4.3): bai toan tong huu han c_i in {0.9, 1.1},
    diem khoi tao lech thang do va chuoi chi so lo ngau nhien dung chung.

    Mac dinh chay Adam (phan cua Tin). Khi tich hop voi nhom, co the truyen
    extra_optimizers={'sgd': sgd_fn, ...} de so sanh truc tiep tren cung chuoi lo.
    """
    cfg = chuan_bi_config_adam(config, adam_lr=adam_lr, record_history=False)
    base_seed = int(config["seed"])
    num_seeds = int(config["num_seeds"])
    ce_cfg = config["sgd_counterexample"]

    dim = int(ce_cfg["dim"])
    c_values = tuple(float(c) for c in ce_cfg["c_values"])
    scale_min = float(ce_cfg["init_scale_min"])
    scale_max = float(ce_cfg["init_scale_max"])

    prob = tao_bai_toan_nghich_sgd(dim=dim, c_values=c_values, seed=base_seed)

    optimizers = {"adam": adam_optimize}
    if extra_optimizers:
        optimizers.update(extra_optimizers)

    rows = []
    for s in range(num_seeds):
        run_seed = base_seed + 1000 + s
        x0 = tao_diem_khoi_tao_lech_thang(
            prob["x_ref"],
            scale_min=scale_min,
            scale_max=scale_max,
            seed=run_seed,
        )
        batch_indices = tao_chuoi_chi_so_lo(
            n_components=prob["n_components"],
            max_iter=int(cfg["max_iter"]),
            seed=run_seed,
        )
        for opt_name, opt_fn in optimizers.items():
            res = opt_fn(
                objective=prob,
                x0=x0,
                config=cfg,
                seed=run_seed,
                batch_indices=batch_indices,
            )
            rows.append(
                {
                    "phuong_an": opt_name,
                    "bai_toan": prob["name"],
                    "dim": dim,
                    "seed": run_seed,
                    "so_vong_lap": res["n_iter"],
                    "trang_thai": res["status"],
                    "sai_so": res["rel_err"],
                    "thoi_gian_s": res["elapsed_s"],
                }
            )
    return rows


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
    parser = argparse.ArgumentParser(description="Chay thi nghiem nghich cho Adam (muc 4.2 & 4.3).")
    parser.add_argument("--config", default="config.yaml", help="Duong dan tuong doi toi config.yaml.")
    parser.add_argument("--lr", type=float, default=None, help="Buoc hoc Adam (neu config.yaml dang de null).")
    args = parser.parse_args()

    config = doc_cau_hinh(args.config)
    tables_dir = REPO_ROOT / config.get("paths", {}).get("tables_dir", "results/tables")

    adam_lr = args.lr if args.lr is not None else config["optimizers"]["adam"].get("lr")
    if adam_lr is None:
        raise ValueError("Chua co lr cho Adam. Hay truyen --lr (vi du: --lr 0.1).")

    rot_rows = chay_thi_nghiem_hessian_xoay(config, adam_lr=adam_lr)
    rot_csv = tables_dir / "adam_weakness_rotation.csv"
    ghi_csv(rot_csv, rot_rows)
    print(f"[OK] Da luu {len(rot_rows)} dong vao {rot_csv.relative_to(REPO_ROOT).as_posix()}")

    h2_path = ve_hinh_H2_quy_dao_xoay(config, adam_lr=adam_lr)
    print(f"[OK] Da luu hinh H2: {h2_path.relative_to(REPO_ROOT).as_posix()}")

    ce_rows = chay_thi_nghiem_nghich_ca_sgd(config, adam_lr=adam_lr)
    ce_csv = tables_dir / "adam_weakness_sgd_ce.csv"
    ghi_csv(ce_csv, ce_rows)
    print(f"[OK] Da luu {len(ce_rows)} dong vao {ce_csv.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
