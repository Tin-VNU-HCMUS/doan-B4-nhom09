"""Kiem thu cho thuat toan Adam (tinh tay 2 buoc + tinh chat co ban).

Phu trach: Bui Thanh Tin (Nhom 09 - De tai B4).
"""

import unittest
import numpy as np

from src.optimizers.adam import optimize, toi_uu
from src.problems.quadratic import tao_bai_toan_bac_hai


class TestAdam(unittest.TestCase):
    def setUp(self):
        # Bai toan bac hai 2D don gian: f(x1, x2) = 0.5 * (x1^2 + 4 * x2^2)
        # Gradient: grad f(x) = [x1, 4 * x2], nghiem dung x* = [0, 0]
        self.objective = {
            "x_ref": np.array([0.0, 0.0], dtype=np.float64),
            "grad": lambda x: np.array([x[0], 4.0 * x[1]], dtype=x.dtype),
        }
        self.config = {
            "optimizers": {
                "adam": {
                    "lr": 0.1,
                    "beta1": 0.5,
                    "beta2": 0.75,
                    "eps": 0.5,
                }
            },
            "max_iter": 2,
            "tol_rel": 0.0,
            "diverge_factor": 1.0e6,
            "record_history": True,
        }

    def test_hand_calculated_two_steps_float64_and_float32(self):
        """Kiem chung 2 buoc cap nhat Adam bang phep tinh tay (STT 02 - muc 2.3).

        Voi x0 = [2.0, -1.0], lr = 0.1, beta1 = 0.5, beta2 = 0.75, eps = 0.5:
        Buoc t = 1:
            g1     = [2.0, -4.0]
            m1     = 0.5 * [0, 0] + 0.5 * [2, -4]     = [1.0, -2.0]
            v1     = 0.75 * [0, 0] + 0.25 * [4, 16]   = [1.0, 4.0]
            m_hat1 = m1 / (1 - 0.5^1)                 = [2.0, -4.0]
            v_hat1 = v1 / (1 - 0.75^1)                = [4.0, 16.0]
            denom1 = sqrt(v_hat1) + 0.5               = [2.5, 4.5]
            x1     = x0 - 0.1 * m_hat1 / denom1       = [1.92, -41/45]

        Buoc t = 2:
            g2     = [x1[0], 4 * x1[1]]
            m2     = 0.5 * m1 + 0.5 * g2
            v2     = 0.75 * v1 + 0.25 * g2^2
            m_hat2 = m2 / (1 - 0.5^2)
            v_hat2 = v2 / (1 - 0.75^2)
            x2     = x1 - 0.1 * m_hat2 / (sqrt(v_hat2) + 0.5)
        """
        x0 = np.array([2.0, -1.0], dtype=np.float64)

        # Tinh tay buoc 1
        m1 = np.array([1.0, -2.0])
        v1 = np.array([1.0, 4.0])
        m_hat1 = np.array([2.0, -4.0])
        v_hat1 = np.array([4.0, 16.0])
        x1_expected = np.array([1.92, -41.0 / 45.0])

        # Tinh tay buoc 2
        g2 = np.array([x1_expected[0], 4.0 * x1_expected[1]])
        m2 = 0.5 * m1 + 0.5 * g2
        v2 = 0.75 * v1 + 0.25 * (g2 ** 2)
        m_hat2 = m2 / (1.0 - 0.5 ** 2)
        v_hat2 = v2 / (1.0 - 0.75 ** 2)
        x2_expected = x1_expected - 0.1 * m_hat2 / (np.sqrt(v_hat2) + 0.5)

        for dtype_name in ("float64", "float32"):
            with self.subTest(dtype=dtype_name):
                cfg = dict(self.config, dtype=dtype_name)
                x0_copy = x0.copy()
                res = toi_uu(self.objective, x0_copy, cfg)

                rtol = 1e-12 if dtype_name == "float64" else 1e-6
                hist = res["history"]

                np.testing.assert_allclose(hist["m_hat"][0], m_hat1, rtol=rtol)
                np.testing.assert_allclose(hist["v_hat"][0], v_hat1, rtol=rtol)
                np.testing.assert_allclose(hist["second_moment"][0], v_hat1, rtol=rtol)
                np.testing.assert_allclose(hist["x"][1], x1_expected, rtol=rtol)

                np.testing.assert_allclose(hist["m_hat"][1], m_hat2, rtol=rtol)
                np.testing.assert_allclose(hist["v_hat"][1], v_hat2, rtol=rtol)
                np.testing.assert_allclose(res["x"], x2_expected, rtol=rtol)

                # Khong sua x0 tai cho
                np.testing.assert_array_equal(x0_copy, x0)
                self.assertEqual(res["optimizer"], "adam")
                self.assertEqual(res["x"].dtype, np.dtype(dtype_name))
                self.assertEqual(res["n_iter"], 2)
                self.assertEqual(res["status"], "max_iter")

    def test_optimize_alias_and_determinism(self):
        """Kiem tra alias optimize va tinh xac dinh khi chay lap."""
        x0 = np.array([3.0, -2.0])
        res1 = toi_uu(self.objective, x0, self.config, seed=42)
        res2 = optimize(self.objective, x0, self.config, seed=42)
        np.testing.assert_array_equal(res1["x"], res2["x"])
        self.assertEqual(res1["n_iter"], res2["n_iter"])
        self.assertEqual(res1["status"], res2["status"])
        self.assertEqual(res1["rel_err"], res2["rel_err"])

    def test_batch_indices_order(self):
        """Kiem tra Adam dung dung thu tu batch_indices khi chay lo ngau nhien."""
        seen = []

        def grad_batch(x, idx):
            seen.append(idx)
            return np.array([x[0], 4.0 * x[1]], dtype=x.dtype)

        obj = dict(self.objective, grad_batch=grad_batch)
        cfg = dict(self.config, max_iter=5)
        res = optimize(obj, [2.0, -1.0], cfg, batch_indices=[0, 1, 0])
        self.assertEqual(seen, [0, 1, 0, 0, 1])
        self.assertEqual(res["n_iter"], 5)

    def test_edge_cases(self):
        """Kiem tra diem bat dau trung nghiem, gradient khong huu han va phan ky."""
        # Bat dau ngay tai x_ref
        res0 = optimize(self.objective, [0.0, 0.0], self.config)
        self.assertEqual(res0["status"], "converged")
        self.assertEqual(res0["n_iter"], 0)
        self.assertEqual(res0["rel_err"], 0.0)
        self.assertEqual(res0["history"]["iter"], [0])

        # Gradient chua inf -> numerical_error
        bad_obj = dict(self.objective, grad=lambda x: np.array([np.inf, 0.0]))
        res_bad = optimize(bad_obj, [2.0, -1.0], self.config)
        self.assertEqual(res_bad["status"], "numerical_error")
        self.assertEqual(res_bad["n_iter"], 0)

        # Buoc hoc qua lon -> diverged
        div_cfg = {
            "optimizers": {"adam": {"lr": 1e9, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8}},
            "max_iter": 10,
            "tol_rel": 1e-3,
            "diverge_factor": 1e3,
            "record_history": False,
        }
        res_div = optimize(self.objective, [1.0, 1.0], div_cfg)
        self.assertEqual(res_div["status"], "diverged")

    def test_adaptive_per_coordinate_step_on_ill_conditioned_diagonal(self):
        """Tinh chat cot loi cua Adam: tren Hessian cheo kappa lon,
        buoc hoc hieu dung o toa do co do cong nho phai lon hon toa do co do cong lon,
        va Adam hoi tu tot.
        """
        prob = tao_bai_toan_bac_hai(dim=2, kappa=1000.0, angle_deg=0.0, seed=42)
        x0 = prob["x_ref"] + np.array([2.0, 2.0])
        cfg = {
            "optimizers": {"adam": {"lr": 0.1, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8}},
            "max_iter": 1000,
            "tol_rel": 1e-3,
            "diverge_factor": 1e6,
            "record_history": True,
        }
        res = optimize(prob, x0, cfg)
        self.assertEqual(res["status"], "converged")
        # O buoc dau, toa do 0 (lambda=1) co eff_lr lon hon nhieu so voi toa do 1 (lambda=1000)
        eff_lr_step1 = res["history"]["eff_lr"][0]
        self.assertGreater(eff_lr_step1[0], eff_lr_step1[1] * 100.0)


if __name__ == "__main__":
    unittest.main()
