"""Kiem thu cot loi cho toan bo du an nhom:
- Tinh xac dinh cua 3 bo sinh du lieu (cung hat giong cho cung du lieu).
- Pho Hessian, so dieu kien, do thua va nghiem doi chung.
- Tinh chat ly thuyet cua GD/SGD (he so co q) va AdaGrad.
- Hoi quy do doc log-log (complexity.py) va kiem thu bat loi co y.
- Bang quyet dinh (compare.py) rut ra tu so lieu thuc.
"""

import unittest
import numpy as np

from src.problems.quadratic import (
    tao_bai_toan_bac_hai,
    tao_bai_toan_nghich_sgd,
    tao_chuoi_chi_so_lo,
    tao_diem_khoi_tao_lech_thang,
)
from src.problems.logistic import tao_bai_toan_logistic
from src.problems.tiny_gradient import tao_bai_toan_gradient_nho
from src.optimizers.sgd import (
    gd_contraction_factor,
    gd_optimal_step,
    toi_uu as sgd_optimize,
    gd_max_stable_step
)
from src.optimizers.adagrad import toi_uu as adagrad_optimize
from src.analysis.complexity import fit_loglog_slope
from src.analysis.compare import tao_bang_quyet_dinh, tao_bang_uu_nhuoc_diem
from src.experiments.benchmark import benchmark_optimizer_run
from src.experiments.numerical_analysis import case_config
from src.analysis.memory import (
    estimate_problem_data_bytes,
    measure_optimizer_memory,
    theoretical_optimizer_state_bytes,
)


class TestDataGeneratorsAndReferences(unittest.TestCase):
    def test_quadratic_determinism_and_spectrum(self):
        p1 = tao_bai_toan_bac_hai(dim=16, kappa=100.0, angle_deg=30.0, seed=42)
        p2 = tao_bai_toan_bac_hai(dim=16, kappa=100.0, angle_deg=30.0, seed=42)
        np.testing.assert_array_equal(p1["A"], p2["A"])
        np.testing.assert_array_equal(p1["b"], p2["b"])
        np.testing.assert_array_equal(p1["x_ref"], p2["x_ref"])

        # Kiem tra so dieu kien, phan du doi chung va r_off
        self.assertAlmostEqual(p1["actual_kappa"], 100.0, places=6)
        self.assertLess(p1["ref_residual"], 1e-10)
        self.assertGreater(p1["r_off"], 0.0)

        p_diag = tao_bai_toan_bac_hai(dim=16, kappa=100.0, angle_deg=0.0, seed=42)
        self.assertAlmostEqual(p_diag["r_off"], 0.0, places=12)

    def test_logistic_determinism_and_bounds(self):
        l1 = tao_bai_toan_logistic(n_samples=200, dim=16, sparsity=0.80, l2_reg=0.01, seed=42)
        l2 = tao_bai_toan_logistic(n_samples=200, dim=16, sparsity=0.80, l2_reg=0.01, seed=42)
        np.testing.assert_array_equal(l1["X"], l2["X"])
        np.testing.assert_array_equal(l1["y"], l2["y"])
        np.testing.assert_array_equal(l1["x_ref"], l2["x_ref"])

        self.assertTrue(l1["ref_success"])
        self.assertAlmostEqual(l1["actual_sparsity"], 0.80, delta=0.05)
        self.assertLess(l1["ref_err_bound"], 1e-6)

        # Hessian logistic tai x = 0 dat can tren L = lambda_max(X^T X)/(4n) + lambda.
        cfg = {"optimizers": {"sgd": {"full_batch_lr": "curvature", "lr": 1.0}}}
        settings = case_config({"problem": l1}, cfg)
        X = l1["X"]
        L = np.linalg.eigvalsh(X.T @ X)[-1] / (4 * X.shape[0]) + l1["l2_reg"]
        self.assertAlmostEqual(settings["optimizers"]["sgd"]["lr"], 1.0 / L)
        self.assertEqual(cfg["optimizers"]["sgd"]["lr"], 1.0)

    def test_tiny_gradient_determinism_and_groups(self):
        t1 = tao_bai_toan_gradient_nho(dim=16, delta=1e-6, n_small=8, seed=42)
        t2 = tao_bai_toan_gradient_nho(dim=16, delta=1e-6, n_small=8, seed=42)
        np.testing.assert_array_equal(t1["a"], t2["a"])
        np.testing.assert_array_equal(t1["x_ref"], t2["x_ref"])
        self.assertEqual(len(t1["small_idx"]), 8)
        self.assertAlmostEqual(t1["actual_kappa"], 1e6, places=4)


class TestSGDAndAdaGradProperties(unittest.TestCase):
    def test_sgd_counterexample_exact_contraction_factor(self):
        """Kiem chung he so co ly thuyet 0.1 moi buoc cua SGD (eta = 1) tren ca nghich."""
        cfg = {
            "optimizers": {"sgd": {"lr": 1.0}},
            "max_iter": 10,
            "tol_rel": 1e-3,
            "diverge_factor": 1e6,
            "record_history": True,
        }
        # O buoc 3, sai so ly thuyet bang nguong. Lam tron co the day no sang hai phia.
        for dim, seed in ((16, 1042), (64, 1042), (64, 1046)):
            prob = tao_bai_toan_nghich_sgd(dim=dim, c_values=(0.9, 1.1), seed=42)
            x0 = tao_diem_khoi_tao_lech_thang(prob["x_ref"], 1e-2, 1e2, seed=seed)
            batches = tao_chuoi_chi_so_lo(prob["n_components"], cfg["max_iter"], seed=seed)
            res = sgd_optimize(prob, x0, cfg, seed=seed, batch_indices=batches)
            self.assertAlmostEqual(res["final_grad_norm"], np.linalg.norm(prob["grad"](res["x"])))
            errs = res["history"]["rel_err"]
            self.assertEqual(res["status"], "converged")
            self.assertIn(res["n_iter"], (3, 4))
            self.assertEqual(len(errs), res["n_iter"] + 1)
            self.assertTrue(all(e > cfg["tol_rel"] for e in errs[:-1]))
            self.assertLessEqual(errs[-1], cfg["tol_rel"])
            for k in range(1, len(errs)):
                self.assertAlmostEqual(errs[k] / errs[k - 1], 0.1, places=10)

    def test_gd_optimal_step_matches_theory_on_2d_quadratic(self):
        prob = tao_bai_toan_bac_hai(dim=2, kappa=10.0, angle_deg=0.0, seed=42)
        lr_opt = gd_optimal_step(prob["lambda_min"], prob["lambda_max"])
        q_theory = gd_contraction_factor(prob["actual_kappa"])
        cfg = {
            "optimizers": {"sgd": {"lr": lr_opt}},
            "max_iter": 5,
            "tol_rel": 0.0,
            "diverge_factor": 1e6,
            "record_history": True,
        }
        x0 = prob["x_ref"] + np.array([1.0, 1.0])
        res = sgd_optimize(prob, x0, cfg)
        self.assertAlmostEqual(res["final_grad_norm"], np.linalg.norm(prob["grad"](res["x"])))
        errs = res["history"]["rel_err"]
        for k in range(1, len(errs)):
            self.assertLessEqual(errs[k] / errs[k - 1], q_theory + 1e-12)

    def test_adagrad_monotonic_effective_lr_and_convergence(self):
        prob = tao_bai_toan_bac_hai(dim=4, kappa=10.0, angle_deg=0.0, seed=42)
        x0 = prob["x_ref"] + np.ones(4)
        cfg = {
            "optimizers": {"adagrad": {"lr": 0.5, "eps": 1e-8}},
            "max_iter": 500,
            "tol_rel": 1e-3,
            "diverge_factor": 1e6,
            "record_history": True,
        }
        res = adagrad_optimize(prob, x0, cfg)
        self.assertEqual(res["status"], "converged")
        eff = np.asarray(res["history"]["eff_lr"])
        # Buoc hoc hieu dung cua AdaGrad phai khong tang theo vong lap
        self.assertTrue(np.all(np.diff(eff, axis=0) <= 1e-15))


class TestComplexityAndIntentionalFaultDetection(unittest.TestCase):
    def test_loglog_slope_exact_and_catches_intentional_measurement_bug(self):
        """Kiem tra uoc luong do doc log-log va bat duoc loi do co y (T1 Xuat sac)."""
        dims = [64, 128, 256, 512]
        y_quadratic = [3.0 * (d ** 2) for d in dims]
        fit = fit_loglog_slope(dims, y_quadratic, theoretical_order=2.0)
        self.assertTrue(fit["meets_min_4_dims"])
        self.assertAlmostEqual(fit["slope"], 2.0, places=10)
        self.assertAlmostEqual(fit["r2"], 1.0, places=10)

        y_corrupted = [3.0 * d for d in dims]
        bad_fit = fit_loglog_slope(dims, y_corrupted, theoretical_order=2.0)
        self.assertGreater(abs(bad_fit["slope_diff"]), 0.5)

    def test_compare_decision_table_is_data_driven(self):
        """Kiem tra compare.py chon thuat toan dua tren so lieu do duoc, khong hardcode."""
        def _row(cid, opt, steps, err, note):
            return {
                "phuong_an": opt,
                "bai_toan": cid,
                "kich_co": "64",
                "sai_so": f"{err:.3e}",
                "thoi_gian_s": "0.005",
                "bo_nho_byte": "4096",
                "ghi_chu": note,
                "seed": "1042",
                "so_vong_lap": str(steps),
                "trang_thai": "converged",
                "nguoi_phu_trach": "Test",
                "config_id": cid,
                "epsilon": "1e-8",
            }

        rows = [
            _row("quad_d64_k1000_ang0", "adam", 100, 9e-4, "kappa=1000;r_off=0.0"),
            _row("quad_d64_k1000_ang0", "sgd", 1500, 9e-4, "kappa=1000;r_off=0.0"),
            _row("quad_d64_k1000_ang45", "adam", 900, 9e-4, "kappa=1000;r_off=0.7;angle=45"),
            _row("quad_d64_k1000_ang45", "rmsprop", 400, 9e-4, "kappa=1000;r_off=0.7;angle=45"),
            _row("logit_n1000_d64_sp95", "adagrad", 120, 9e-4, "actual_sp=0.95"),
            _row("tiny_d64_delta1e-08", "adam", 300, 9e-4, "delta=1e-08"),
            _row("sgd_ce_d64", "sgd", 3, 1e-3, "mode=stochastic"),
            _row("sgd_ce_d64", "adam", 950, 9.9e-4, "mode=stochastic"),
        ]
        dec = tao_bang_quyet_dinh(rows, max_iter=2000)
        self.assertGreaterEqual(len(dec), 4)
        winners = {r["config_id"]: r["lua_chon_tot_nhat"] for r in dec}
        self.assertEqual(winners["quad_d64_k1000_ang0"], "adam")
        self.assertEqual(winners["quad_d64_k1000_ang45"], "rmsprop")
        self.assertEqual(winners["sgd_ce_d64"], "sgd")

        pc = tao_bang_uu_nhuoc_diem(rows, max_iter=2000)
        self.assertEqual(len(pc), 4)


class TestGDTheoryAndCostMeasurement(unittest.TestCase):
    def test_gd_diverges_above_stability_limit_and_is_rotation_invariant(self):
        """Kiem chung 2 tinh chat ly thuyet GD: phan ky khi lr > 2/L va bat bien xoay truc giao."""
        p0 = tao_bai_toan_bac_hai(dim=8, kappa=50.0, angle_deg=0.0, seed=42)
        p45 = tao_bai_toan_bac_hai(
            dim=8, kappa=50.0, angle_deg=45.0, seed=42, x_true=p0["x_true"], rotate_x_true=True
        )

        # 1. Vuot nguong on dinh 2 / lambda_max => phan ky
        div_cfg = {
            "optimizers": {"sgd": {"lr": 1.5 * gd_max_stable_step(p0["lambda_max"])}},
            "max_iter": 100,
            "tol_rel": 1e-3,
            "diverge_factor": 1e4,
        }
        res_div = sgd_optimize(p0, p0["x_ref"] + np.ones(8), div_cfg)
        self.assertEqual(res_div["status"], "diverged")

        # 2. Bat bien duoi phep xoay truc giao: sai so tai moi buoc giong nhau o 0 va 45 do
        x0_base = np.random.default_rng(1042).standard_normal(8)
        x0_rot = p45["Q"].T @ x0_base
        rot_cfg = {
            "optimizers": {"sgd": {"lr": gd_optimal_step(p0["lambda_min"], p0["lambda_max"])}},
            "max_iter": 15,
            "tol_rel": 0.0,
            "diverge_factor": 1e6,
            "record_history": True,
        }
        r0 = sgd_optimize(p0, x0_base, rot_cfg)
        r45 = sgd_optimize(p45, x0_rot, rot_cfg)
        np.testing.assert_allclose(r0["history"]["rel_err"], r45["history"]["rel_err"], rtol=1e-10, atol=1e-12)

    def test_memory_theory_alias_dedup_and_benchmark_fixed_steps(self):
        """Kiem tra bo nho ly thuyet 1:2:2:3, khu trung alias du lieu va do fixed_steps."""
        # Ti le 1 : 2 : 2 : 3 giua SGD, AdaGrad, RMSProp, Adam va float64 = 2 * float32
        b_sgd = theoretical_optimizer_state_bytes("sgd", 64, "float64")
        self.assertEqual(b_sgd, 64 * 8)
        self.assertEqual(theoretical_optimizer_state_bytes("adagrad", 64, "float64"), 2 * b_sgd)
        self.assertEqual(theoretical_optimizer_state_bytes("rmsprop", 64, "float64"), 2 * b_sgd)
        self.assertEqual(theoretical_optimizer_state_bytes("adam", 64, "float64"), 3 * b_sgd)
        self.assertEqual(theoretical_optimizer_state_bytes("adam", 64, "float32") * 2, 3 * b_sgd)

        # Khu trung alias: x_true va x_ref tro cung mang trong tiny_gradient khong bi dem 2 lan
        tg = tao_bai_toan_gradient_nho(dim=16, delta=1e-6, n_small=8, seed=42)
        mem_info = estimate_problem_data_bytes(tg)
        self.assertEqual(mem_info["core_data_bytes"], tg["a"].nbytes + tg["x_ref"].nbytes)

        # Chay benchmark & memory che do fixed_steps khop voi ca sgd va adagrad, khong sua x0
        prob = tao_bai_toan_bac_hai(dim=16, kappa=10.0, angle_deg=0.0, seed=42)
        x0 = prob["x_ref"] + np.ones(16)
        x0_orig = x0.copy()
        cfg = {
            "dtype_main": "float64",
            "max_iter": 50,
            "tol_rel": 1e-3,
            "diverge_factor": 1e6,
            "optimizers": {"sgd": {"lr": 0.05}, "adagrad": {"lr": 0.1, "eps": 1e-8}},
        }
        for name, fn in (("sgd", sgd_optimize), ("adagrad", adagrad_optimize)):
            b_res = benchmark_optimizer_run(
                fn, prob, x0, cfg, opt_name=name, mode="fixed_steps", fixed_steps=10, n_warmup=0, n_repeats=2
            )
            m_res = measure_optimizer_memory(
                fn, prob, x0, cfg, opt_name=name, mode="fixed_steps", fixed_steps=10, n_warmup=0, n_repeats=1
            )
            self.assertEqual(b_res["n_iter"], 10)
            self.assertGreater(b_res["median_s"], 0.0)
            self.assertEqual(m_res["n_iter"], 10)
            self.assertGreater(m_res["algo_peak_bytes"], 0)
        np.testing.assert_array_equal(x0, x0_orig)
        

if __name__ == "__main__":
    unittest.main()
