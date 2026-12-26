"""Đo sai số tối ưu và độ lệch giữa hai quỹ đạo tại cùng vòng lặp."""

import numpy as np


def compare_precision(history_main, history_compare, reference):
    main_time = np.asarray(history_main["iter"])
    compare_time = np.asarray(history_compare["iter"])
    iterations, main_indices, compare_indices = np.intersect1d(
        main_time, compare_time, assume_unique=True, return_indices=True
    )
    if iterations.size == 0:
        raise ValueError("Trajectories have no common iteration.")
    main = np.asarray(history_main["x"], dtype=np.float64)[main_indices]
    compare = np.asarray(history_compare["x"], dtype=np.float64)[compare_indices]
    return {
        "iteration": int(iterations[-1]),
        "optimization_error": float(np.linalg.norm(main[-1] - reference)),
        "precision_drift": float(np.linalg.norm(compare[-1] - main[-1])),
        "max_precision_drift": float(np.max(np.linalg.norm(compare - main, axis=1))),
        "initial_precision_drift": float(np.linalg.norm(compare[0] - main[0])),
    }
