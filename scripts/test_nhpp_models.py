import unittest

import numpy as np

from models.registry import get_model, list_models
from estimation.likelihood import estimate_nhpp, joint_log_likelihood
from models.type1.meanValueFunctions import exp as type1_exp


class TestAllNHPPModels(unittest.TestCase):
    def test_all_22_models_are_monotone_and_valid(self):
        times = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0])
        self.assertEqual(len(list_models("type1")), 11)
        self.assertEqual(len(list_models("type2")), 11)
        for kind in ("type1", "type2"):
            for name in list_models(kind):
                spec = get_model(kind, name)
                values = {"a": 80.0, "b": 1.5, "c": 2.0}
                params = {key: values[key] for key in spec.parameter_names}
                result = np.asarray(spec.function(times, **params), dtype=float)
                self.assertEqual(result.shape, times.shape, (kind, name))
                self.assertTrue(np.all(np.isfinite(result)), (kind, name))
                self.assertTrue(np.all(np.diff(result) >= -1e-10), (kind, name))
                self.assertAlmostEqual(float(result[0]), 0.0, places=8)
                if kind == "type1":
                    self.assertLessEqual(float(result[-1]), params["a"] + 1e-7)
                else:
                    self.assertGreater(float(result[-1]), 0.0)

    def test_known_type2_special_cases(self):
        t = np.array([0.0, 1.0, 3.0])
        hpp = get_model("type2", "exp").function(t, a=0.4)
        np.testing.assert_allclose(hpp, 0.4 * t)
        pareto = get_model("type2", "pareto").function(t, b=2.0, c=4.0)
        np.testing.assert_allclose(pareto, 2.0 * np.log1p(t / 4.0))
        power = get_model("type2", "lxvmin").function(t, b=0.7, c=2.0)
        np.testing.assert_allclose(power[1:], np.exp(0.7 / 2.0) * t[1:] ** 0.5)
        cox_lewis = get_model("type2", "txvmin").function(t, b=0.7, c=2.0)
        np.testing.assert_allclose(
            cox_lewis, np.exp(0.7 / 2.0) * (np.exp(t / 2.0) - 1.0)
        )
        log_logistic = get_model("type2", "llogist").function(t, b=0.7, c=2.0)
        expected = np.logaddexp(0.0, (np.log(t[1:]) - 0.7) / 2.0)
        np.testing.assert_allclose(log_logistic[1:], expected)

    def test_joint_mle_accepts_version_specific_and_shared_parameters(self):
        data = {
            "v1": ([0, 2, 4, 6, 8], [0, 7, 13, 17, 21]),
            "v2": ([0, 2, 4, 6, 8], [0, 8, 15, 20, 25]),
        }
        initial = [30.0, 35.0, 0.2]
        bounds = [(1e-8, None)] * 3
        llf = joint_log_likelihood(initial, data, type1_exp, ["a"], ["b"])
        self.assertTrue(np.isfinite(llf))
        result = estimate_nhpp(data, type1_exp, initial, bounds, ["a"], ["b"])
        self.assertEqual(len(result.parameters), 3)
        self.assertTrue(np.isfinite(result.log_likelihood))


if __name__ == "__main__":
    unittest.main()
