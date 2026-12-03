"""Unit tests for the pipeline logic. Run from the repo root:

    python -m unittest discover -s tests -v

No Airflow or GCP access is needed.
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "dags"))

import pm_tasks  # noqa: E402


def synthetic_ai4i(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    air = rng.normal(300, 2, n)
    df = pd.DataFrame({
        "Type": rng.choice(["L", "M", "H"], n, p=[0.6, 0.3, 0.1]),
        "Air temperature [K]": air,
        "Process temperature [K]": air + 10 + rng.normal(0, 1, n),
        "Rotational speed [rpm]": rng.normal(1540, 180, n).clip(1100, 2900),
        "Torque [Nm]": rng.normal(40, 10, n).clip(3, 77),
        "Tool wear [min]": rng.uniform(0, 250, n),
    })
    power = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * np.pi / 60
    strain = df["Torque [Nm]"] * df["Tool wear [min]"]
    df["Machine failure"] = ((power > 9000) | (power < 3500) | (strain > 11000)).astype(int)
    return df


class TestValidation(unittest.TestCase):
    def test_clean_data_passes(self):
        report = pm_tasks.validate_dataframe(synthetic_ai4i())
        self.assertTrue(report["passed"])

    def test_missing_column_fails(self):
        df = synthetic_ai4i().drop(columns=["Torque [Nm]"])
        with self.assertRaises(pm_tasks.DataValidationError):
            pm_tasks.validate_dataframe(df)

    def test_nulls_and_ranges_fail(self):
        df = synthetic_ai4i()
        df.loc[:9, "Tool wear [min]"] = np.nan
        df.loc[10:19, "Air temperature [K]"] = 1000.0
        with self.assertRaises(pm_tasks.DataValidationError) as ctx:
            pm_tasks.validate_dataframe(df)
        self.assertIn("Null values", str(ctx.exception))
        self.assertIn("outside expected ranges", str(ctx.exception))

    def test_too_few_rows_fails(self):
        with self.assertRaises(pm_tasks.DataValidationError):
            pm_tasks.validate_dataframe(synthetic_ai4i(n=1000))


class TestTrainingAndGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.metrics = pm_tasks.train_and_evaluate(synthetic_ai4i(), n_estimators=50)

    def test_metrics_present(self):
        for key in ["precision", "recall", "f1", "accuracy", "sklearn_version"]:
            self.assertIn(key, self.metrics)
        self.assertGreater(self.metrics["f1"], 0.5)

    def test_gate_passes_without_champion(self):
        passed, reasons = pm_tasks.gate_decision(self.metrics, None, 0.5, 0.5, 0.02)
        self.assertTrue(passed, reasons)

    def test_gate_rejects_high_threshold(self):
        passed, reasons = pm_tasks.gate_decision(self.metrics, None, 1.01, 0.5, 0.02)
        self.assertFalse(passed)
        self.assertTrue(any("F1" in r for r in reasons))

    def test_gate_rejects_regression_vs_champion(self):
        champion = {"f1": self.metrics["f1"] + 0.10}
        passed, reasons = pm_tasks.gate_decision(self.metrics, champion, 0.0, 0.0, 0.02)
        self.assertFalse(passed)
        self.assertTrue(any("dropped" in r for r in reasons))


if __name__ == "__main__":
    unittest.main()
