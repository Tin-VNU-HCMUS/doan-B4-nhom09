"""Ghép gradient trước cập nhật với bước và sai số sau cập nhật."""

import numpy as np


def coordinate_diagnostics(history, problem, epsilon, threshold):
    iterations = np.asarray(history["iter"][1:])
    if not iterations.size:
        return [], []
    grads = np.abs(np.asarray(history["grad"]))
    updates = np.abs(np.diff(np.asarray(history["x"], dtype=np.float64), axis=0))
    error = np.abs(np.asarray(history["x"][1:]) - problem["x_ref"])
    ratio = np.sqrt(np.asarray(history["second_moment"])) / epsilon
    small_gradient = grads <= threshold
    longest = np.zeros(grads.shape[1], dtype=int)
    streak = longest.copy()
    for under_threshold in small_gradient:
        streak = np.where(under_threshold, streak + 1, 0)
        longest = np.maximum(longest, streak)

    small_coordinates = set(problem["small_idx"])
    sampled = set(iterations[:5])
    sampled.update(iterations[9::10])
    sampled.add(iterations[-1])
    rows = []
    stats = []
    for coordinate in range(grads.shape[1]):
        group = "small" if coordinate in small_coordinates else "normal"
        stats.append({
            "coordinate": coordinate, "group": group,
            "gradient_threshold": threshold, "longest_small_gradient_run": longest[coordinate],
            "small_gradient_fraction": np.mean(small_gradient[:, coordinate]),
            "epsilon_dominant_fraction": np.mean(ratio[:, coordinate] < 1),
            "final_abs_error": error[-1, coordinate],
        })
        for i, iteration in enumerate(iterations):
            if iteration in sampled:
                rows.append({
                    "iteration": iteration, "coordinate": coordinate, "group": group,
                    "abs_gradient_before": grads[i, coordinate], "abs_update_realized": updates[i, coordinate],
                    "abs_error_after": error[i, coordinate], "sqrt_v_over_epsilon": ratio[i, coordinate],
                })
    return rows, stats
