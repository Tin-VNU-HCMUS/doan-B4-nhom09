"""Hieu chinh buoc hoc RMSProp va khao sat do nhay voi epsilon (H5).

Muc tieu:
- Xep hang cac gia tri lr tren tap hat giong tach roi voi thi nghiem chinh.
- So sanh RMSProp va Adam tren bai toan gradient nho khi thay doi epsilon.
- Giu nguyen diem khoi tao va ngan sach lap cho moi cap (config_id, seed).
"""

from copy import deepcopy

import numpy as np

from src.optimizers.rmsprop import optimize as rmsprop


def calibrate_rmsprop(cases, config, initial_point):
    """Hieu chinh lr cua RMSProp tren cac bai toan dung gradient day du.

    Tra ve ket qua tung lan chay va bang xep hang theo so buoc trung binh
    (lan khong hoi tu tinh la max_iter). Neu bang nhau, uu tien trung vi
    sai so tuong doi nho hon, sau do den lr nho hon. Khi tinh trung vi,
    quy uoc sai so bang duong vo cung neu trang thai la 'numerical_error'.
    Bao loi neu tap hat giong hieu chinh rong hoac trung voi thi nghiem chinh.
    """
    settings = config["rmsprop_calibration"]
    first_seed = config["seed"] + settings["seed_offset"]
    seeds = range(first_seed, first_seed + settings["num_seeds"])
    experiment_seeds = range(config["seed"] + 1000, config["seed"] + 1000 + config["num_seeds"])
    if not seeds or set(seeds).intersection(experiment_seeds):
        raise ValueError("Calibration requires seeds disjoint from the experiment.")

    cfg = deepcopy(config)
    cfg["record_history"] = False
    budget = cfg["max_iter"]
    records = []
    for lr in settings["learning_rates"]:
        cfg["optimizers"]["rmsprop"]["lr"] = lr
        for case in cases:
            if case.get("is_stochastic_ce"):
                continue
            for seed in seeds:
                x0 = initial_point(case["dim"], seed, case["init_scale"], case["rotate_Q"])
                result = rmsprop(case["problem"], x0, cfg, seed)
                records.append({
                    "lr": lr, "config_id": case["config_id"], "seed": seed,
                    "status": result["status"], "rel_err": result["rel_err"],
                    "capped_steps": result["n_iter"] if result["status"] == "converged" else budget,
                })
    scores = []
    for lr in settings["learning_rates"]:
        runs = [record for record in records if record["lr"] == lr]
        errors = [
            record["rel_err"] if record["status"] != "numerical_error" else np.inf
            for record in runs
        ]
        scores.append({
            "lr": lr, "n": len(runs),
            "mean_capped_steps": float(np.mean([record["capped_steps"] for record in runs])),
            "median_rel_err": float(np.median(errors)),
            "converged": sum(record["status"] == "converged" for record in runs),
        })
    scores.sort(key=lambda row: (row["mean_capped_steps"], row["median_rel_err"], row["lr"]))
    return records, scores


def sweep_epsilon(cases, optimizers, config, initial_point):
    """Quet cac gia tri epsilon trong config.yaml cho RMSProp va Adam.

    Giu nguyen lr cua tung thuat toan. Moi dong ket qua ung voi mot bo
    (config_id, phuong_an, epsilon, seed) de tong hop va ve hinh H5.
    """
    cfg = deepcopy(config)
    cfg["record_history"] = False
    results = []
    baseline_config = config["optimizers"]
    for case in cases:
        problem = case["problem"]
        for name in ("rmsprop", "adam"):
            if name not in optimizers:
                continue
            for eps in config["epsilon_sweep"]:
                cfg["optimizers"][name]["eps"] = eps
                for seed in range(config["seed"] + 1000, config["seed"] + 1000 + config["num_seeds"]):
                    x0 = initial_point(case["dim"], seed, case["init_scale"], case["rotate_Q"])
                    result = optimizers[name](problem, x0, cfg, seed)
                    results.append({
                        "config_id": case["config_id"], "delta": problem["delta"],
                        "phuong_an": name, "epsilon": eps, "lr": baseline_config[name]["lr"],
                        "seed": seed, "trang_thai": result["status"], "so_vong_lap": result["n_iter"],
                        "sai_so": result["rel_err"], "thoi_gian_s": result["elapsed_s"],
                    })
    return results
