import csv
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import yaml

from src.analysis.bootstrap import descriptive_summary, paired_intervals
from src.analysis.diagnostics import coordinate_diagnostics
from src.analysis.errors import compare_precision
from src.optimizers.rmsprop import optimize


def test_standard_runner_generates_adam_and_stochastic_sgd_outputs():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    config.update(num_seeds=5, max_iter=5)
    config["bootstrap"].update(n_resamples=20, coverage_trials=0)
    with TemporaryDirectory(dir=root) as temp:
        output = Path(temp)
        config["paths"] = {
            key: str(output.relative_to(root) / Path(value).relative_to("results"))
            for key, value in config["paths"].items()
        }
        config_file = output / "config.yaml"
        config_file.write_text(yaml.safe_dump(config), encoding="utf-8")
        subprocess.run(
            [sys.executable, "scripts/run_all.py", "--config", str(config_file)],
            cwd=root, check=True, timeout=180,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
        )

        def read_csv(path):
            with (output / path).open(encoding="utf-8", newline="") as f:
                return list(csv.DictReader(f))

        runs = read_csv("ket_qua.csv")
        assert {row["phuong_an"] for row in runs} == {"adam", "sgd", "adagrad", "rmsprop"}
        stochastic = {row["config_id"] for row in runs if row["gradient_mode"] == "stochastic"}
        assert len(stochastic) == 1
        h8 = read_csv("tables/bootstrap_adam_sgd.csv")
        assert {row["config_id"] for row in h8} == stochastic
        assert h8[0]["status"] == "ok" and h8[0]["n_pairs"] == "5"
        gd = read_csv("tables/bootstrap_adam_gd.csv")
        assert gd and all(row["second"] == "gd" and row["config_id"] not in stochastic for row in gd)
        assert (output / "figures/H8_bootstrap_adam_sgd.png").is_file()
        for path in ("tables/epsilon_sweep.csv", "tables/tiny_gradient_streaks.csv"):
            assert {row["phuong_an"] for row in read_csv(path)} == {"adam", "rmsprop"}


class RmspropTests(unittest.TestCase):
    def setUp(self):
        self.objective = {"x_ref": np.array([0.0, 0.0]), "grad": lambda x: x.copy()}
        self.config = {
            "optimizers": {"rmsprop": {"lr": 0.1, "eps": 0.5, "rho": 0.75}},
            "max_iter": 2, "tol_rel": 0.0, "diverge_factor": 1e6, "record_history": True,
        }

    def test_first_two_updates_and_history_in_both_dtypes(self):
        for dtype in ("float64", "float32"):
            with self.subTest(dtype=dtype):
                x0 = np.array([2.0, -1.0])
                v1 = 0.25 * x0 ** 2
                x1 = x0 - 0.1 * x0 / (np.sqrt(v1) + 0.5)
                v2 = 0.75 * v1 + 0.25 * x1 ** 2
                x2 = x1 - 0.1 * x1 / (np.sqrt(v2) + 0.5)
                result = optimize(self.objective, x0, dict(self.config, dtype=dtype))
                history = result["history"]
                np.testing.assert_allclose(history["x"][1], x1, rtol=1e-6)
                np.testing.assert_allclose(history["second_moment"][1], v2, rtol=1e-6)
                np.testing.assert_allclose(result["x"], x2, rtol=1e-6)
                np.testing.assert_array_equal(x0, [2.0, -1.0])
                self.assertEqual(result["x"].dtype, np.dtype(dtype))
                self.assertEqual(result["status"], "max_iter")

    def test_batch_indices_are_consumed_in_order(self):
        used = []

        def gradient(x, indices):
            used.append(indices)
            return x.copy()

        objective = dict(self.objective, grad_batch=gradient)
        config = dict(self.config, max_iter=3)
        result = optimize(objective, [2.0, -1.0], config, batch_indices=[3, 1])
        self.assertEqual(used, [3, 1, 3])
        self.assertEqual(result["n_iter"], 3)
        self.assertAlmostEqual(result["final_grad_norm"], np.linalg.norm(result["x"]))

    def test_exact_start_and_nonfinite_gradient(self):
        result = optimize(self.objective, [0.0, 0.0], self.config)
        self.assertEqual((result["status"], result["n_iter"]), ("converged", 0))
        self.assertEqual(result["history"]["iter"], [0])
        broken = dict(self.objective, grad=lambda x: np.array([np.inf, 0]))
        result = optimize(broken, [2.0, -1.0], self.config)
        self.assertEqual((result["status"], result["n_iter"]), ("numerical_error", 0))


class AnalysisTests(unittest.TestCase):
    def test_paired_budget_penalty_and_incomplete_pair_detection(self):
        rows = []
        for seed in range(5):
            for name, status, steps in (("adam", "numerical_error", 1), ("sgd", "converged", 2)):
                rows.append({
                    "phuong_an": name, "config_id": "case", "seed": seed,
                    "trang_thai": status, "so_vong_lap": steps, "epsilon": "",
                    "sai_so": 0.4, "thoi_gian_s": 0.1,
                })
        interval = paired_intervals(rows, "adam", "sgd", 20, 200, 0.95, 42)[0]
        self.assertEqual((interval["ci_low"], interval["ci_high"]), (18, 18))
        self.assertEqual(interval["first_convergence_rate"], 0)
        incomplete = paired_intervals(rows[:-1], "adam", "sgd", 20, 200, 0.95, 42)[0]
        self.assertEqual((incomplete["status"], incomplete["ci_low"]), ("missing_pairs", ""))
        with self.assertRaises(ValueError):
            paired_intervals(rows + rows[:1], "adam", "sgd", 20, 200, 0.95, 42)
        summary = descriptive_summary(rows, 20)[0]
        self.assertEqual(summary["numerical_error"], 5)
        self.assertEqual(summary["rel_err_n"], 0)

    def test_precision_at_last_common_iteration(self):
        first = {"iter": [0, 1, 2], "x": [[4.0], [2.0], [1.0]]}
        second = {"iter": [0, 1], "x": [[4.0], [2.5]]}
        result = compare_precision(first, second, np.array([0.0]))
        self.assertEqual(result["iteration"], 1)
        self.assertEqual(result["optimization_error"], 2.0)
        self.assertEqual(result["precision_drift"], 0.5)

    def test_diagnostics_use_actual_displacement_and_contiguous_streak(self):
        history = {
            "iter": [0, 1, 2, 3, 4], "x": [[3.0], [2.0], [2.0], [2.0], [1.0]],
            "grad": [[0.1], [0.1], [1.0], [0.1]], "second_moment": [[0.01]] * 4,
        }
        problem = {"x_ref": np.array([0.0]), "small_idx": [0]}
        rows, stats = coordinate_diagnostics(history, problem, epsilon=0.2, threshold=0.1)
        self.assertEqual(rows[1]["abs_update_realized"], 0.0)
        self.assertEqual(rows[1]["abs_error_after"], 2.0)
        self.assertEqual(stats[0]["longest_small_gradient_run"], 2)
        self.assertEqual(stats[0]["epsilon_dominant_fraction"], 1.0)
