"""Thống kê mô tả và khoảng tin cậy phân vị cho chênh lệch ghép cặp."""

from collections import defaultdict

import numpy as np


def percentile_ci(differences, n_resamples, confidence, rng):
    differences = np.asarray(differences, dtype=float)
    if differences.ndim != 1 or differences.size < 2 or not np.all(np.isfinite(differences)):
        raise ValueError("Provide at least two finite paired differences.")
    if n_resamples < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid resampling count or confidence level.")
    indices = rng.integers(differences.size, size=(n_resamples, differences.size))
    means = differences[indices].mean(axis=1)
    tail = (1 - confidence) / 2
    return tuple(float(value) for value in np.quantile(means, [tail, 1 - tail]))


def capped_steps(row, budget):
    if row["trang_thai"] == "converged":
        return min(int(row["so_vong_lap"]), budget)
    return budget


def paired_intervals(rows, first, second, budget, n_resamples, confidence, seed):
    """Ghép đúng config_id và seed. Báo các cặp thiếu ngay trong bảng."""
    cases = defaultdict(lambda: {first: {}, second: {}})
    for row in rows:
        name = row["phuong_an"]
        if name not in (first, second):
            continue
        runs = cases[row["config_id"]][name]
        run_seed = int(row["seed"])
        if run_seed in runs:
            raise ValueError(f"Duplicate result for {name}, {row['config_id']}, seed {run_seed}.")
        runs[run_seed] = row

    rng = np.random.default_rng(seed)
    output = []
    for case_id, methods in sorted(cases.items()):
        left, right = methods[first], methods[second]
        paired_seeds = sorted(left.keys() & right.keys())
        differences = [
            capped_steps(left[s], budget) - capped_steps(right[s], budget)
            for s in paired_seeds
        ]
        n_pairs = len(differences)
        all_paired = left.keys() == right.keys()
        low, high = ("", "")
        if n_pairs >= 5 and all_paired:
            low, high = percentile_ci(differences, n_resamples, confidence, rng)
        if not all_paired:
            status = "missing_pairs"
        elif n_pairs < 5:
            status = "insufficient_pairs"
        else:
            status = "ok"
        output.append({
            "config_id": case_id, "first": first, "second": second, "n_pairs": n_pairs,
            "unpaired_first": len(left) - n_pairs, "unpaired_second": len(right) - n_pairs,
            "mean_diff": float(np.mean(differences)) if n_pairs else "",
            "ci_low": low, "ci_high": high, "confidence": confidence,
            "budget": budget, "n_resamples": n_resamples, "status": status,
            "first_convergence_rate": sum(left[s]["trang_thai"] == "converged" for s in paired_seeds) / n_pairs if n_pairs else "",
            "second_convergence_rate": sum(right[s]["trang_thai"] == "converged" for s in paired_seeds) / n_pairs if n_pairs else "",
        })
    return output


def descriptive_summary(rows, budget):
    groups = defaultdict(list)
    for row in rows:
        groups[row["config_id"], row["phuong_an"], row["epsilon"]].append(row)
    output = []
    for (case_id, name, epsilon), runs in sorted(groups.items()):
        n = len(runs)
        statuses = [row["trang_thai"] for row in runs]
        entry = {
            "config_id": case_id, "phuong_an": name, "epsilon": epsilon, "n": n,
            "convergence_rate": statuses.count("converged") / n,
            **{status: statuses.count(status) for status in (
                "converged", "max_iter", "diverged", "numerical_error"
            )},
        }
        measurements = {
            "rel_err": [
                float(row["sai_so"]) for row in runs
                if row["trang_thai"] != "numerical_error" and np.isfinite(float(row["sai_so"]))
            ],
            "capped_steps": [capped_steps(row, budget) for row in runs],
            "time_s": [float(row["thoi_gian_s"]) for row in runs],
        }
        for metric, values in measurements.items():
            entry[f"{metric}_n"] = len(values)
            entry[f"{metric}_mean"] = float(np.mean(values)) if values else ""
            entry[f"{metric}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else ""
            entry[f"{metric}_median"] = float(np.median(values)) if values else ""
            entry[f"{metric}_iqr"] = float(np.quantile(values, 0.75) - np.quantile(values, 0.25)) if values else ""
        output.append(entry)
    return output


def coverage_simulation(sample_sizes, trials, n_resamples, confidence, seed):
    """Kiểm tra độ phủ trên mô hình cặp chuẩn với chênh lệch kỳ vọng bằng 1."""
    rng = np.random.default_rng(seed)
    true_difference = 1.0
    output = []
    for n_pairs in sample_sizes:
        intervals = []
        for _ in range(trials):
            shared = rng.normal(size=n_pairs)
            first = true_difference + shared + rng.normal(size=n_pairs)
            second = shared + rng.normal(size=n_pairs)
            intervals.append(percentile_ci(first - second, n_resamples, confidence, rng))
        low, high = np.array(intervals).T
        coverage = float(np.mean((low <= true_difference) & (true_difference <= high)))
        output.append({
            "model": "paired_normal", "true_difference": true_difference, "n_pairs": n_pairs,
            "trials": trials, "n_resamples": n_resamples, "nominal_confidence": confidence,
            "observed_coverage": coverage, "monte_carlo_se": np.sqrt(coverage * (1 - coverage) / trials),
            "mean_interval_width": float(np.mean(high - low)),
        })
    return output
