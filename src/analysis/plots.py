"""Hình H5, H6 và H8 được dựng trực tiếp từ các bảng kết quả."""

import numpy as np


def plot_epsilon(plt, summary, figures_dir):
    groups = sorted({(row["config_id"], row["phuong_an"]) for row in summary})
    figure, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for case_id, name in groups:
        group = sorted(
            (row for row in summary if (row["config_id"], row["phuong_an"]) == (case_id, name)),
            key=lambda row: row["epsilon"],
        )
        eps = [row["epsilon"] for row in group]
        errors = [max(row["rel_err_median"], 1e-16) if row["rel_err_median"] != "" else np.nan for row in group]
        label = f"{name.upper()} · δ={case_id.split('delta')[-1]}"
        axes[0].loglog(eps, errors, marker="o", label=label)
        axes[1].semilogx(eps, [100 * row["convergence_rate"] for row in group], marker="o")
        axes[2].semilogx(eps, [row["capped_steps_mean"] for row in group], marker="o")
    axes[0].set_ylabel("Sai số tương đối cuối · trung vị")
    axes[1].set_ylabel("Tỉ lệ hội tụ (%)")
    axes[2].set_ylabel("Số bước có chặn · trung bình")
    axes[1].set_ylim(-5, 105)
    for ax in axes:
        ax.set_xlabel("ε")
        ax.grid(alpha=0.25)
    axes[0].legend()
    figure.savefig(figures_dir / "H5_epsilon_sensitivity.png", dpi=170)
    plt.close(figure)


def plot_diagnostics(plt, rows, figures_dir):
    cases = sorted({(row["config_id"], row["phuong_an"]) for row in rows})
    figure, axes = plt.subplots(len(cases), 4, figsize=(14, 3 * len(cases)), squeeze=False, layout="constrained")
    metrics = {
        "abs_gradient_before": "|Gradient| trước bước", "abs_update_realized": "|Bước thực tế|",
        "abs_error_after": "|Sai số tọa độ| sau bước", "sqrt_v_over_epsilon": "√v / ε",
    }
    for i, (case, method) in enumerate(cases):
        for j, (metric, title) in enumerate(metrics.items()):
            ax = axes[i, j]
            for key, label in (("normal", "Độ cong 1"), ("small", "Độ cong δ")):
                by_iteration = {}
                for row in rows:
                    if row["config_id"] == case and row["phuong_an"] == method and row["group"] == key:
                        by_iteration.setdefault(row["iteration"], []).append(row[metric])
                iterations = sorted(by_iteration)
                medians = [max(np.median(by_iteration[t]), 1e-20) for t in iterations]
                if iterations:
                    ax.loglog(iterations, medians, label=label, linewidth=1.4)
            ax.set_title(f"{method.upper()} | {title} · δ={case.split('delta')[-1]}", fontsize=10)
            ax.set_xlabel("Vòng lặp")
            ax.grid(alpha=0.25)
        axes[i, 3].axhline(1, color="gray", linestyle=":")
    axes[0, 0].legend(fontsize=8)
    figure.savefig(figures_dir / "H6_tiny_gradient.png", dpi=170)
    plt.close(figure)


def plot_intervals(plt, rows, target):
    valid = [row for row in rows if row["status"] == "ok"]
    if not valid:
        return
    figure, ax = plt.subplots(figsize=(9, 1.6 + 0.37 * len(valid)), layout="constrained")
    indices = np.arange(len(valid))
    ax.hlines(indices, [row["ci_low"] for row in valid], [row["ci_high"] for row in valid], linewidth=2)
    ax.scatter([row["mean_diff"] for row in valid], indices, s=24)
    ax.set_yticks(indices, [row["config_id"] for row in valid])
    ax.invert_yaxis()
    if len(valid) == 1:
        low, high = valid[0]["ci_low"], valid[0]["ci_high"]
        margin = max(1, 0.3 * (high - low))
        ax.set_xlim(low - margin, high + margin)
    if len(valid) > 1 or ax.get_xlim()[0] <= 0 <= ax.get_xlim()[1]:
        ax.axvline(0, color="gray", linestyle="--")
    first, second = valid[0]["first"].upper(), valid[0]["second"].upper()
    ax.set_xlabel(f"Số bước có chặn: {first} − {second}")
    ax.set_title(f"Khoảng tin cậy bootstrap ghép cặp {valid[0]['confidence']:.0%}")
    ax.grid(axis="x", alpha=0.25)
    figure.savefig(target, dpi=170)
    plt.close(figure)
