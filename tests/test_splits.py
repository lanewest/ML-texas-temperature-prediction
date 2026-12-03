"""Fixed-date, station-independent population contracts."""

import copy
import unittest
from pathlib import Path
import pandas as pd
from scripts.forecasting.artifacts import load_config, WorkflowError
from scripts.forecasting.splits import validate_folds, fold_masks

ROOT = Path(__file__).resolve().parents[1]


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "configs/model_comparison.json")

    def test_fixed_boundary_with_missing_first_day(self):
        df = pd.DataFrame(
            {
                "STATION": ["A", "B", "A", "B", "A"],
                "target_date": pd.to_datetime(
                    [
                        "1999-12-30",
                        "1999-12-31",
                        "2000-01-02",
                        "2000-01-02",
                        "2021-01-01",
                    ]
                ),
                "target_tmax": [1.0, 2.0, 3.0, 4.0, 5.0],
                "TMAX": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        train, val = fold_masks(df, self.cfg["folds"][0])
        self.assertEqual(
            df.loc[train, "target_date"].dt.strftime("%Y-%m-%d").tolist(),
            ["1999-12-30"],
        )
        self.assertEqual(df.loc[val, "STATION"].tolist(), ["A", "B"])

    def test_invalid_fold_and_empty_population(self):
        bad = copy.deepcopy(self.cfg["folds"])
        bad[0]["evaluation_end"] = "2021-12-31"
        with self.assertRaises(WorkflowError):
            validate_folds(bad)
        df = pd.DataFrame(
            {
                "target_date": pd.to_datetime(["2000-01-01"]),
                "TMAX": [1.0],
                "target_tmax": [1.0],
            }
        )
        with self.assertRaises(WorkflowError):
            fold_masks(df, self.cfg["folds"][0])

    def test_reconciled_training_boundary_and_evaluation_exclusions(self):
        from scripts.forecasting.splits import population_accounting

        df = pd.DataFrame(
            {
                "target_date": pd.to_datetime(
                    [
                        "1999-12-29",
                        "1999-12-30",
                        "1999-12-31",
                        "2000-01-02",
                        "2000-01-03",
                    ]
                ),
                "target_tmax": [1.0, 2.0, 3.0, 4.0, 5.0],
                "TMAX": [1.0, float("nan"), 3.0, 4.0, float("nan")],
            }
        )
        train, val = fold_masks(df, self.cfg["folds"][0])
        result = population_accounting(df, self.cfg["folds"][0], train, val)
        self.assertEqual(result["training"]["candidate_rows"], 3)
        self.assertEqual(result["training"]["selected_rows"], 1)
        self.assertEqual(result["training"]["excluded_missing_current_tmax"], 1)
        self.assertEqual(result["training"]["excluded_boundary_buffer"], 1)
        self.assertEqual(result["evaluation"]["selected_rows"], 1)
        self.assertEqual(result["evaluation"]["excluded_missing_current_tmax"], 1)
        without_buffer = df[df.target_date != pd.Timestamp("1999-12-31")]
        train, val = fold_masks(without_buffer, self.cfg["folds"][0])
        self.assertEqual(
            population_accounting(without_buffer, self.cfg["folds"][0], train, val)[
                "training"
            ]["excluded_boundary_buffer"],
            0,
        )
