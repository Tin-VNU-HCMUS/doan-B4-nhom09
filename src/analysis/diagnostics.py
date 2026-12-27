"""Chan doan gradient nho va anh huong cua epsilon theo tung toa do (H6).

Tai buoc t, ghep gradient tai x_{t-1} voi do dich chuyen |x_t - x_{t-1}|
va sai so |x_t - x_ref|. Truong second_moment luu v_t cua RMSProp hoac
v_hat_t da hieu chinh do chech cua Adam.
"""

import numpy as np


def coordinate_diagnostics(history, problem, epsilon, threshold):
    """Lap bang chan doan va bang thong ke chuoi gradient nho theo toa do.

    Bang chan doan lay 5 buoc dau, moi buoc thu 10 va buoc cuoi cua lich su.
    Bang thong ke dung tat ca cac buoc, tinh rieng cho tung toa do i:
    - longest_small_gradient_run: so buoc lien tiep dai nhat co |g_t[i]| <= threshold.
    - epsilon_dominant_fraction: ti le buoc co sqrt(second_moment_t[i]) < epsilon.
    Hai tieu chi nay co the cho ket qua khac nhau tren cung mot toa do.
    Tra ve hai danh sach rong neu chua co buoc cap nhat.
    """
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
