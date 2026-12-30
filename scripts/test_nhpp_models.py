import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import main as main_script
from models.registry import get_model, list_models
from estimation.likelihood import estimate_nhpp, joint_log_likelihood
from models.type1.meanValueFunctions import exp as type1_exp


class TestAllNHPPModels(unittest.TestCase):
    def test_selected_versions_are_sampled_monthly_on_a_shared_time_origin(self):
        source_data = {
            "version_1": [
                "2020-01-31T00:00:00",
                "2020-02-28T00:00:00",
                "2020-03-31T00:00:00",
                "2020-04-15T00:00:00",
            ],
            "version_2": [
                "2019-12-15T00:00:00",
                "2020-01-15T00:00:00",
                "2020-02-15T00:00:00",
                "2020-03-15T00:00:00",
            ],
        }

        training_data, test_data, time_origin = (
            main_script.prepare_selected_version_data(
                source_data,
                training_versions=["version_1"],
                test_version="version_2",
            )
        )

        self.assertEqual(time_origin.isoformat(), "2019-12-15T00:00:00")
        self.assertEqual(
            training_data["version_1"]["times"],
            [47.0, 76.0, 107.0, 122.0],
        )
        self.assertEqual(training_data["version_1"]["counts"], [0, 1, 2, 3])
        self.assertEqual(test_data["version_2"]["times"], [0.0, 31.0, 62.0, 91.0])
        self.assertEqual(test_data["version_2"]["counts"], [0, 1, 2, 3])

    def test_selected_versions_must_be_disjoint_and_available(self):
        source_data = {"version_1": ["2020-01-01T00:00:00"]}
        with self.assertRaisesRegex(ValueError, "cannot also be a training"):
            main_script.prepare_selected_version_data(
                source_data,
                training_versions=["version_1"],
                test_version="version_1",
            )
        with self.assertRaisesRegex(KeyError, "not present"):
            main_script.prepare_selected_version_data(
                source_data,
                training_versions=["version_2"],
                test_version="version_1",
            )

    def test_training_sweep_uses_all_suffixes_through_version_before_test(self):
        source_data = {
            f"version_{version}": []
            for version in range(29, 35)
        }

        cases = main_script.make_training_version_cases(
            source_data,
            first_training_version=29,
            test_version=34,
        )

        self.assertEqual(
            cases,
            [
                ["version_29", "version_30", "version_31", "version_32", "version_33"],
                ["version_30", "version_31", "version_32", "version_33"],
                ["version_31", "version_32", "version_33"],
                ["version_32", "version_33"],
                ["version_33"],
            ],
        )

    def test_sweep_output_ranks_combinations_and_reports_minimum_aic(self):
        combinations = [
            {
                "training_versions": ["version_29", "version_30"],
                "test_version": "version_31",
                "time_origin": "2020-01-01T00:00:00",
                "best_aic": 21.0,
                "best_model": {"kind": "type1", "model": "exp", "AIC": 21.0},
                "results": {},
            },
            {
                "training_versions": ["version_30"],
                "test_version": "version_31",
                "time_origin": "2020-01-01T00:00:00",
                "best_aic": 18.0,
                "best_model": {"kind": "type2", "model": "gamma", "AIC": 18.0},
                "results": {},
            },
        ]

        output = main_script._sweep_output({"test_version": "version_31"}, combinations)

        self.assertEqual(
            output["dataset_combinations"][0]["training_versions"],
            ["version_30"],
        )
        self.assertEqual(
            output["minimum_aic_dataset"]["AIC"],
            18.0,
        )

    def test_combination_best_aic_ignores_failed_optimizations(self):
        combination = {
            "results": {
                "type1": {
                    "failed": {
                        "optimization": {"success": False},
                        "evaluation": {"AIC": 1.0},
                    },
                    "successful": {
                        "optimization": {"success": True},
                        "evaluation": {"AIC": 2.0},
                    },
                },
            },
        }

        main_script._update_combination_best_model(combination)

        self.assertEqual(combination["best_aic"], 2.0)
        self.assertEqual(combination["best_model"]["model"], "successful")

    def test_runner_includes_all_type1_models_and_uses_unique_timestamped_results(self):
        self.assertEqual(len(main_script.TYPE1_MODELS), 11)
        self.assertIn("exp", main_script.TYPE1_MODELS)

        timestamp = datetime(2026, 12, 22, 11, 46, 43, 123456)
        with TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            first_path = main_script.make_result_path(output_dir, timestamp)
            self.assertIn("2026-12-22_11-46-43-123456", first_path.name)

            first_path.touch()
            second_path = main_script.make_result_path(output_dir, timestamp)
            self.assertNotEqual(first_path, second_path)
            self.assertTrue(second_path.name.endswith("_1.json"))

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
