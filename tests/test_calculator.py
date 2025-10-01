import unittest
import tempfile
import os
import csv
import io
from contextlib import redirect_stdout

from src.calculator import bayesian_survival, load_data, display_results


class TestBayesianCalculator(unittest.TestCase):

    # ---------- Data Loading ----------
    def test_load_data_empty_file(self):
        temp_file = tempfile.NamedTemporaryFile(delete=False, mode="w", newline="")
        temp_file.close()
        results = load_data(temp_file.name)
        os.unlink(temp_file.name)
        self.assertEqual(results, [])

    def test_load_data_malformed(self):
        temp_file = tempfile.NamedTemporaryFile(delete=False, mode="w", newline="")
        temp_file.write("prior,sensitivity,specificity\n0.5,abc,0.5\n")
        temp_file.close()
        with self.assertRaises(Exception):
            load_data(temp_file.name)
        os.unlink(temp_file.name)

    def test_load_data_large_file(self):
        temp_file = tempfile.NamedTemporaryFile(delete=False, mode="w", newline="")
        writer = csv.DictWriter(temp_file, fieldnames=["prior", "sensitivity", "specificity"])
        writer.writeheader()
        for i in range(100):
            writer.writerow({"prior": 0.1 * (i % 10), "sensitivity": 0.5, "specificity": 0.5})
        temp_file.close()

        results = load_data(temp_file.name)
        os.unlink(temp_file.name)

        self.assertEqual(len(results), 100)

    def test_load_data_valid(self):
        temp_file = tempfile.NamedTemporaryFile(delete=False, mode="w", newline="")
        writer = csv.DictWriter(temp_file, fieldnames=["prior", "sensitivity", "specificity"])
        writer.writeheader()
        writer.writerow({"prior": 0.5, "sensitivity": 0.5, "specificity": 0.5})
        writer.writerow({"prior": 0.2, "sensitivity": 0.8, "specificity": 0.9})
        temp_file.close()

        results = load_data(temp_file.name)
        os.unlink(temp_file.name)

        self.assertEqual(len(results), 2)
        self.assertAlmostEqual(results[0]["posterior"], 0.5, places=4)
        self.assertAlmostEqual(
            results[1]["posterior"], bayesian_survival(0.2, 0.8, 0.9), places=4
        )

    # ---------- Display ----------
    def test_display_results_empty(self):
        f = io.StringIO()
        with redirect_stdout(f):
            display_results([])
        self.assertEqual(f.getvalue(), "")

    def test_display_results_valid(self):
        results = [
            {"prior": 0.5, "sensitivity": 0.5, "specificity": 0.5, "posterior": 0.5},
            {
                "prior": 0.2,
                "sensitivity": 0.8,
                "specificity": 0.9,
                "posterior": bayesian_survival(0.2, 0.8, 0.9),
            },
        ]
        f = io.StringIO()
        with redirect_stdout(f):
            display_results(results)
        output = f.getvalue()
        self.assertIn("Prior: 0.5", output)
        self.assertIn("Specificity: 0.9", output)

    # ---------- Bayesian Survival ----------
    def test_mid_range_probabilities(self):
        self.assertAlmostEqual(bayesian_survival(0.5, 0.5, 0.5), 0.5, places=4)
        self.assertAlmostEqual(bayesian_survival(0.3, 0.7, 0.6), 0.5385, places=4)

    def test_low_probabilities(self):
        self.assertAlmostEqual(bayesian_survival(0.01, 0.01, 0.01), 0.0099, places=4)
        self.assertAlmostEqual(bayesian_survival(0.05, 0.05, 0.05), 0.0526, places=4)

    def test_high_probabilities(self):
        self.assertAlmostEqual(bayesian_survival(0.99, 0.99, 0.99), 0.99, places=4)
        self.assertAlmostEqual(bayesian_survival(0.95, 0.95, 0.95), 0.95, places=4)

    def test_typical_cases(self):
        self.assertAlmostEqual(bayesian_survival(0.01, 0.99, 0.95), 0.1664, places=4)
        self.assertAlmostEqual(bayesian_survival(0.10, 0.90, 0.90), 0.5, places=4)
        self.assertAlmostEqual(bayesian_survival(0.20, 0.85, 0.80), 0.5313, places=4)

    def test_high_specificity(self):
        self.assertAlmostEqual(bayesian_survival(0.15, 0.75, 0.99), 0.9195, places=4)

    def test_high_sensitivity(self):
        self.assertAlmostEqual(bayesian_survival(0.15, 0.99, 0.75), 0.3951, places=4)

    def test_various_cases(self):
        cases = [
            (0.95, 0.90, 0.85, 0.9811),
            (0.80, 0.85, 0.90, 0.9444),
            (0.60, 0.75, 0.80, 0.7500),
            (0.25, 0.5, 0.75, 0.3636),
            (0.33, 0.67, 0.89, 0.6872),
            (0.1234, 0.5678, 0.9101, 0.4412),
        ]
        for prior, sens, spec, expected in cases:
            with self.subTest(prior=prior, sens=sens, spec=spec):
                self.assertAlmostEqual(
                    bayesian_survival(prior, sens, spec), expected, places=4
                )

    # ---------- Edge & Boundary ----------
    def test_boundary_conditions(self):
        self.assertAlmostEqual(bayesian_survival(0, 0.5, 0.5), 0.0, places=4)
        self.assertAlmostEqual(bayesian_survival(1, 0.5, 0.5), 1.0, places=4)
        self.assertAlmostEqual(bayesian_survival(0.5, 0, 0.5), 0.0, places=4)
        self.assertAlmostEqual(bayesian_survival(0.5, 1, 0.5), 0.6667, places=4)
        self.assertAlmostEqual(bayesian_survival(0.5, 0.5, 0), 0.5, places=4)
        self.assertAlmostEqual(bayesian_survival(0.5, 0.5, 1), 0.5, places=4)

    def test_edge_cases(self):
        self.assertAlmostEqual(bayesian_survival(0, 0, 0), 0.0, places=4)
        self.assertAlmostEqual(bayesian_survival(1, 1, 1), 1.0, places=4)
        self.assertAlmostEqual(bayesian_survival(0, 1, 1), 0.0, places=4)
        self.assertAlmostEqual(bayesian_survival(1, 0, 0), 0.0, places=4)

    def test_invalid_values(self):
        invalid_cases = [
            (-0.1, 0.9, 0.9),
            (0.5, -0.1, 0.9),
            (0.5, 0.9, -0.1),
            (1.1, 0.9, 0.9),
            (0.5, 1.1, 0.9),
            (0.5, 0.9, 1.1),
        ]
        for prior, sens, spec in invalid_cases:
            with self.subTest(prior=prior, sens=sens, spec=spec):
                with self.assertRaises(Exception):
                    bayesian_survival(prior, sens, spec)

    def test_invalid_types(self):
        invalid_inputs = [
            ("0.5", 0.9, 0.9),
            (0.5, "0.9", 0.9),
            (0.5, 0.9, "0.9"),
            (None, 0.9, 0.9),
            (0.5, None, 0.9),
            (0.5, 0.9, None),
        ]
        for prior, sens, spec in invalid_inputs:
            with self.subTest(prior=prior, sens=sens, spec=spec):
                with self.assertRaises(Exception):
                    bayesian_survival(prior, sens, spec)


if __name__ == "__main__":
    unittest.main()
