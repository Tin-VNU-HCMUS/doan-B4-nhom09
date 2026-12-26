"""Tong hop ket qua so sanh, bang uu nhuoc diem (B2) va bang quyet dinh (B3 - decision.csv).

Nguyen tac (muc 6.2 ke hoach):
- Khong dien truoc thuat toan chien thang.
- Moi dong quyet dinh deu duoc rut ra truc tiep tu so lieu trong results/ket_qua.csv.

Phu trach: Bui Thanh Tin (Nhom 09 - De tai B4).
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def doc_cau_hinh(config_path="config.yaml"):
    """Doc tep config.yaml bang duong dan tuong doi tu goc du an."""
    path = Path(config_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def doc_ket_qua_csv(csv_path):
    """Doc bang ket qua goc results/ket_qua.csv."""
    path = Path(csv_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _parse_ghi_chu(note_str):
    """Tach chuoi ghi_chu dang 'key1=val1;key2=val2' thanh dict."""
    info = {}
    if not note_str:
        return info
    for part in note_str.split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            info[k.strip()] = v.strip()
    return info


def tong_hop_theo_cau_hinh(rows, max_iter=2000):
    """Nhom ket qua theo (config_id, phuong_an) va tinh cac chi so thong ke co ban."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["config_id"], row["phuong_an"])].append(row)

    summary = {}
    for (config_id, opt_name), items in groups.items():
        n_total = len(items)
        n_conv = sum(1 for r in items if r["trang_thai"] == "converged")
        conv_rate = n_conv / n_total if n_total > 0 else 0.0

        capped_steps = []
        valid_errs = []
        times = []
        mems = []
        for r in items:
            steps = int(r["so_vong_lap"])
            capped_steps.append(steps if r["trang_thai"] == "converged" else max_iter)
            if r["trang_thai"] != "numerical_error":
                try:
                    val = float(r["sai_so"])
                    if np.isfinite(val):
                        valid_errs.append(val)
                except ValueError:
                    pass
            try:
                times.append(float(r["thoi_gian_s"]))
            except ValueError:
                pass
            try:
                mems.append(float(r["bo_nho_byte"]))
            except ValueError:
                pass

        note_info = _parse_ghi_chu(items[0].get("ghi_chu", ""))
        summary[(config_id, opt_name)] = {
            "config_id": config_id,
            "bai_toan": items[0]["bai_toan"],
            "phuong_an": opt_name,
            "nguoi_phu_trach": items[0].get("nguoi_phu_trach", ""),
            "n_runs": n_total,
            "converged": n_conv,
            "conv_rate": conv_rate,
            "mean_capped_steps": float(np.mean(capped_steps)),
            "std_capped_steps": float(np.std(capped_steps)),
            "median_rel_err": float(np.median(valid_errs)) if valid_errs else float("inf"),
            "mean_time_s": float(np.mean(times)) if times else float("nan"),
            "mean_mem_byte": float(np.mean(mems)) if mems else float("nan"),
            "note_info": note_info,
        }
    return summary


def _chon_thuat_toan_tot_nhat(candidates):
    """Chon thuat toan tot nhat tren mot config_id dua tren so lieu do duoc.

    Thu tu uu tien:
    1) Ti le hoi tu cao nhat
    2) So vong lap trung binh co chan thap nhat
    3) Sai so trung vi thap nhat
    4) Thoi gian chay trung binh thap nhat
    """
    return min(
        candidates,
        key=lambda c: (
            -c["conv_rate"],
            c["mean_capped_steps"],
            c["median_rel_err"],
            c["mean_time_s"],
        ),
    )


def tao_bang_quyet_dinh(rows, max_iter=2000):
    """Xay dung bang quyet dinh (B3 - decision.csv) gom 5 dong theo muc 6.2.

    Moi dong gan voi mot dac tinh so hoc do duoc va bang chung truc tiep tu ket_qua.csv.
    """
    summary = tong_hop_theo_cau_hinh(rows, max_iter=max_iter)
    by_config = defaultdict(list)
    for (_, _), stats in summary.items():
        by_config[stats["config_id"]].append(stats)

    # Dinh nghia 5 nhom dac tinh so hoc theo bang muc 6.2
    specs = [
        {
            "dac_tinh": "Hessian cheo co so dieu kien lon",
            "dai_luong_do": "kappa(A)",
            "match": lambda cid: cid.startswith("quad_") and cid.endswith("_ang0") and "_k1_" not in cid,
            "pick": "max_kappa",
        },
        {
            "dac_tinh": "Hessian co phan tu ngoai duong cheo lon",
            "dai_luong_do": "r_off",
            "match": lambda cid: cid.startswith("quad_") and not cid.endswith("_ang0"),
            "pick": "max_roff",
        },
        {
            "dac_tinh": "Du lieu co do thua cao",
            "dai_luong_do": "Ti le phan tu bang 0",
            "match": lambda cid: cid.startswith("logit_"),
            "pick": "max_sparsity",
        },
        {
            "dac_tinh": "Gradient nho keo dai",
            "dai_luong_do": "delta (|g_{t,i}|, R_{t,i})",
            "match": lambda cid: cid.startswith("tiny_"),
            "pick": "min_delta",
        },
        {
            "dac_tinh": "Bai toan gan dang huong (ca SGD / kappa ~ 1)",
            "dai_luong_do": "kappa(A) ~ 1",
            "match": lambda cid: cid.startswith("sgd_ce_") or (cid.startswith("quad_") and "_k1_" in cid),
            "pick": "prefer_sgd_ce",
        },
    ]

    decision_rows = []
    for spec in specs:
        matched_ids = [cid for cid in by_config.keys() if spec["match"](cid)]
        if not matched_ids:
            continue

        # Chon config_id dai dien ro net nhat cho dac tinh dang xet
        if spec["pick"] == "max_kappa":
            target_id = max(
                matched_ids,
                key=lambda cid: float(by_config[cid][0]["note_info"].get("kappa", 0.0)),
            )
            metric_val = f"kappa={by_config[target_id][0]['note_info'].get('kappa', '?')}"
        elif spec["pick"] == "max_roff":
            target_id = max(
                matched_ids,
                key=lambda cid: float(by_config[cid][0]["note_info"].get("r_off", 0.0)),
            )
            metric_val = (
                f"r_off={by_config[target_id][0]['note_info'].get('r_off', '?')}, "
                f"angle={by_config[target_id][0]['note_info'].get('angle', '?')} deg"
            )
        elif spec["pick"] == "max_sparsity":
            target_id = max(
                matched_ids,
                key=lambda cid: float(by_config[cid][0]["note_info"].get("actual_sp", 0.0)),
            )
            metric_val = f"actual_sp={by_config[target_id][0]['note_info'].get('actual_sp', '?')}"
        elif spec["pick"] == "min_delta":
            target_id = min(
                matched_ids,
                key=lambda cid: float(by_config[cid][0]["note_info"].get("delta", 1.0)),
            )
            metric_val = f"delta={by_config[target_id][0]['note_info'].get('delta', '?')}"
        else:
            ce_ids = [cid for cid in matched_ids if cid.startswith("sgd_ce_")]
            target_id = ce_ids[0] if ce_ids else matched_ids[0]
            metric_val = "kappa=1.0"

        candidates = by_config[target_id]
        best = _chon_thuat_toan_tot_nhat(candidates)

        # Ghep bang chung so lieu cua tat ca thuat toan co mat tren config_id nay
        sorted_cands = sorted(
            candidates,
            key=lambda c: (-c["conv_rate"], c["mean_capped_steps"], c["median_rel_err"]),
        )
        evidence_parts = [
            (
                f"{c['phuong_an']}: conv={c['converged']}/{c['n_runs']}, "
                f"steps={c['mean_capped_steps']:.1f}, "
                f"med_err={c['median_rel_err']:.2e}, "
                f"t={c['mean_time_s'] * 1000:.2f}ms"
            )
            for c in sorted_cands
        ]

        decision_rows.append(
            {
                "dac_tinh": spec["dac_tinh"],
                "dai_luong_do": spec["dai_luong_do"],
                "gia_tri_do": metric_val,
                "config_id": target_id,
                "lua_chon_tot_nhat": best["phuong_an"],
                "so_thuat_toan_so_sanh": len(candidates),
                "bang_chung_so_lieu": " | ".join(evidence_parts),
            }
        )
    return decision_rows


def tao_bang_uu_nhuoc_diem(rows, max_iter=2000):
    """Xay dung bang uu nhuoc diem (B2 - pros_cons.csv) kem so lieu dinh luong."""
    summary = tong_hop_theo_cau_hinh(rows, max_iter=max_iter)
    by_opt = defaultdict(list)
    for (_, opt_name), stats in summary.items():
        by_opt[opt_name].append(stats)

    pros_cons_rows = []
    for opt_name in sorted(by_opt.keys()):
        items = by_opt[opt_name]
        best_case = min(items, key=lambda c: (-c["conv_rate"], c["mean_capped_steps"], c["median_rel_err"]))
        worst_case = max(items, key=lambda c: (-c["conv_rate"], c["mean_capped_steps"], c["median_rel_err"]))

        avg_conv = float(np.mean([c["conv_rate"] for c in items]))
        avg_steps = float(np.mean([c["mean_capped_steps"] for c in items]))
        avg_time_ms = float(np.mean([c["mean_time_s"] for c in items]) * 1000.0)
        avg_mem_kb = float(np.mean([c["mean_mem_byte"] for c in items]) / 1024.0)

        pros_cons_rows.append(
            {
                "phuong_an": opt_name,
                "nguoi_phu_trach": items[0]["nguoi_phu_trach"],
                "so_cau_hinh": len(items),
                "ti_le_hoi_tu_tb": f"{avg_conv:.2%}",
                "vong_lap_co_chan_tb": f"{avg_steps:.1f}",
                "thoi_gian_tb_ms": f"{avg_time_ms:.3f}",
                "bo_nho_dinh_tb_kb": f"{avg_mem_kb:.2f}",
                "truong_hop_manh_nhat": (
                    f"{best_case['config_id']} "
                    f"(conv={best_case['converged']}/{best_case['n_runs']}, "
                    f"steps={best_case['mean_capped_steps']:.1f}, "
                    f"med_err={best_case['median_rel_err']:.2e})"
                ),
                "truong_hop_yeu_nhat": (
                    f"{worst_case['config_id']} "
                    f"(conv={worst_case['converged']}/{worst_case['n_runs']}, "
                    f"steps={worst_case['mean_capped_steps']:.1f}, "
                    f"med_err={worst_case['median_rel_err']:.2e})"
                ),
            }
        )
    return pros_cons_rows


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
    parser = argparse.ArgumentParser(description="Tong hop B2 (pros_cons) va B3 (decision.csv).")
    parser.add_argument("--config", default="config.yaml", help="Duong dan tuong doi toi config.yaml.")
    parser.add_argument("--input", default=None, help="Duong dan tuong doi toi ket_qua.csv.")
    args = parser.parse_args()

    config = doc_cau_hinh(args.config)
    paths_cfg = config.get("paths", {})
    input_csv = args.input or paths_cfg.get("ket_qua_csv", "results/ket_qua.csv")
    tables_dir = REPO_ROOT / paths_cfg.get("tables_dir", "results/tables")
    max_iter = int(config["max_iter"])

    rows = doc_ket_qua_csv(input_csv)
    if not rows:
        print("[WARN] ket_qua.csv dang rong, chua co du lieu de tong hop.")
        return

    decision_rows = tao_bang_quyet_dinh(rows, max_iter=max_iter)
    pros_cons_rows = tao_bang_uu_nhuoc_diem(rows, max_iter=max_iter)

    decision_path = tables_dir / "decision.csv"
    pros_cons_path = tables_dir / "pros_cons.csv"
    ghi_csv(decision_path, decision_rows)
    ghi_csv(pros_cons_path, pros_cons_rows)

    print(f"[OK] Da luu bang quyet dinh ({len(decision_rows)} dong): {decision_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"[OK] Da luu bang uu nhuoc diem ({len(pros_cons_rows)} dong): {pros_cons_path.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
