"""Literal scientific expectations for grouped, paired calendar statistics."""

import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from tests.test_final import config
from scripts.forecasting.artifacts import WorkflowError


def predictions():

    # Keep paired predictions on known dates so grouped totals are checkable.
    dates = pd.to_datetime(
        ["2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01", "2021-01-01"]
    )
    f = pd.DataFrame(
        {
            "STATION": ["A", "A", "A", "B", "B"],
            "target_date": dates,
            "target_tmax": [10.0, 20.0, 30.0, 40.0, 11.0],
            "current_tmax": [9.0, 19.0, 29.0, 39.0, 10.0],
            "selected_prediction": [11.0, 18.0, 33.0, 36.0, 21.0],
        }
    )
    f["DATE"] = f.target_date - pd.Timedelta(days=1)
    f["persistence_prediction"] = f.current_tmax
    for method in ["selected", "persistence"]:
        f[method + "_signed_error"] = f[method + "_prediction"] - f.target_tmax
    return f.sort_values(["STATION", "target_date"]).reset_index(drop=True)


def thresholds():
    return {
        "q05_c": 10.0,
        "q95_c": 40.0,
        "training_rows": 20,
        "training_key_sha256": "train",
        "declared_training_target_end": "2020-12-30",
        "units": "degrees Celsius",
    }


class FinalGroupedTests(unittest.TestCase):
    def test_literal_metrics_station_weights_and_absent_groups(self):
        from scripts.forecasting.final_statistics import paired_summary

        r = paired_summary(predictions(), config(), ["A", "B", "ABSENT"], thresholds())
        self.assertEqual(r["overall"]["methods"]["selected"]["mae_c"], 4.0)
        self.assertEqual(r["mean_station_mae_c"]["selected"], 4.5)
        self.assertEqual(r["overall"]["methods"]["selected"]["mae_skill"], -3.0)
        self.assertAlmostEqual(
            r["overall"]["methods"]["selected"]["rmse_c"], np.sqrt(130 / 5)
        )
        self.assertEqual(r["overall"]["methods"]["selected"]["bias_c"], 1.6)
        absent = next(x for x in r["stations"] if x["STATION"] == "ABSENT")
        self.assertEqual(absent["status"], "absent")
        self.assertIsNone(absent["methods"]["selected"]["mae_c"])
        self.assertEqual(
            [x["year"] for x in r["years"] if not x["n"]], [2022, 2023, 2024, 2025]
        )
        self.assertEqual(sum(x["n"] for x in r["seasons"]), 5)

    def test_extremes_overlap_and_group_specific_skill(self):
        from scripts.forecasting.final_statistics import paired_summary

        cut = thresholds()
        cut.update(q05_c=20.0, q95_c=20.0)
        r = paired_summary(predictions(), config(), thresholds=cut)
        self.assertEqual(r["extremes"]["intersection_rows"], 1)
        self.assertEqual(r["extremes"]["cold"]["n"] + r["extremes"]["hot"]["n"], 6)
        self.assertEqual(
            r["extremes"]["cold"]["methods"]["selected"]["mae_skill"], 1 - 13 / 3
        )

    def test_zero_baseline_and_corruption(self):
        from scripts.forecasting.final_statistics import (
            paired_summary,
            compare_evidence,
        )

        f = predictions()
        f["current_tmax"] = f.target_tmax
        f["persistence_prediction"] = f.target_tmax
        f["persistence_signed_error"] = 0.0
        r = paired_summary(f, config())
        self.assertIsNone(r["overall"]["methods"]["selected"]["mae_skill"])
        self.assertEqual(
            r["overall"]["methods"]["selected"]["skill_undefined_reason"],
            "zero_persistence_mae",
        )
        bad = copy.deepcopy(r)
        bad["overall"]["methods"]["selected"]["rmse_c"] += 1
        with self.assertRaises(WorkflowError):
            compare_evidence(bad, r)
        bad = copy.deepcopy(r)
        bad["seasons"] = bad["seasons"][:-1]
        with self.assertRaises(WorkflowError):
            compare_evidence(bad, r)
        f.loc[0, "selected_signed_error"] += 1
        with self.assertRaises(WorkflowError):
            paired_summary(f, config())

    def test_one_pure_formatter_and_probability_units(self):
        from scripts.forecasting.final_statistics import (
            format_scientific_value,
            quantile_interval,
        )

        p = config()["reporting"]
        self.assertEqual(
            format_scientific_value(1.2345678, "temperature", p), "1.234568"
        )
        self.assertEqual(format_scientific_value(0.108076, "percentage", p), "10.81%")
        self.assertEqual(format_scientific_value(0.108076, "fraction", p), "0.108076")
        self.assertEqual(format_scientific_value(None, "temperature", p), "N/A")
        self.assertEqual(format_scientific_value(3, "count", p), "3")
        for v in [float("nan"), float("inf")]:
            with self.assertRaises(WorkflowError):
                format_scientific_value(v, "temperature", p)
        low, high = quantile_interval(np.arange(1000), config()["bootstrap"])
        self.assertAlmostEqual(low, 24.975)
        self.assertAlmostEqual(high, 974.025)


class FinalBootstrapTests(unittest.TestCase):
    def test_calendar_draws_are_contiguous_without_wrap(self):
        from scripts.forecasting.final_statistics import draw_calendar_indices

        rng = np.random.Generator(np.random.PCG64(151))
        indices = draw_calendar_indices(rng, 1826, 30)
        self.assertEqual(len(indices), 1826)
        self.assertGreaterEqual(indices.min(), 0)
        self.assertLess(indices.max(), 1826)
        for lo in range(0, len(indices), 30):
            self.assertTrue((np.diff(indices[lo : lo + 30]) == 1).all())

    def test_daily_sums_match_all_station_row_duplication(self):
        from scripts.forecasting.final_statistics import (
            daily_sufficient_statistics,
            bootstrap_estimate,
        )

        f = predictions()
        daily = daily_sufficient_statistics(f, config())
        self.assertEqual(len(daily), 1826)
        self.assertEqual(daily.n.sum(), 5)
        self.assertEqual(daily.iloc[0].n, 2)
        indices = np.array([0, 0, 90, 181, 273])
        r = bootstrap_estimate(daily, indices)
        duplicated = pd.concat(
            [f[f.target_date == daily.iloc[i].target_date] for i in indices]
        )
        selected = float(
            np.abs(duplicated.selected_prediction - duplicated.target_tmax).mean()
        )
        baseline = float(
            np.abs(duplicated.persistence_prediction - duplicated.target_tmax).mean()
        )
        self.assertAlmostEqual(r["selected_mae_c"], selected)
        self.assertAlmostEqual(r["mae_skill"], 1 - selected / baseline)
        empty = bootstrap_estimate(daily, np.array([1, 2, 3]))
        self.assertTrue(all(v is None for v in empty.values()))

    def test_checkpoint_resume_matches_uninterrupted_draws(self):
        from scripts.forecasting.final_statistics import (
            daily_sufficient_statistics,
            bootstrap_statistics,
        )

        c = config()
        c["fixture"] = True
        daily = daily_sufficient_statistics(predictions(), c)
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "checkpoint.json"
            partial = bootstrap_statistics(daily, c, checkpoint=p, stop_after=100)
            self.assertEqual(partial["status"], "partial")
            self.assertEqual(partial["completed_replicates"], 100)
            resumed = bootstrap_statistics(daily, c, checkpoint=p)
            direct = bootstrap_statistics(daily, c)
            self.assertEqual(resumed["status"], "completed")
            self.assertEqual(resumed["date_draw_sha256"], direct["date_draw_sha256"])
            self.assertEqual(resumed["replicate_values"], direct["replicate_values"])
            self.assertEqual(resumed["intervals"], direct["intervals"])
            bad = daily.copy()
            bad.loc[0, "n"] += 1
            with self.assertRaises(WorkflowError):
                bootstrap_statistics(bad, c, checkpoint=p)

    def test_resource_disposition_and_undefined_skill(self):
        from scripts.forecasting.final_statistics import (
            daily_sufficient_statistics,
            bootstrap_statistics,
        )

        c = config()
        daily = daily_sufficient_statistics(predictions(), c)
        ticks = iter(range(0, 100000, 1000))
        blocked = bootstrap_statistics(daily, c, clock=lambda: next(ticks))
        self.assertEqual(blocked["status"], "not_feasible")
        self.assertEqual(blocked["completed_replicates"], 100)
        f = predictions()
        f["persistence_prediction"] = f.target_tmax
        f["current_tmax"] = f.target_tmax
        f["persistence_signed_error"] = 0.0
        result = bootstrap_statistics(daily_sufficient_statistics(f, c), c)
        self.assertIsNone(result["intervals"]["mae_skill"]["lower"])
        self.assertEqual(result["valid_replicates"]["mae_skill"], 0)


class FinalCaseTests(unittest.TestCase):
    def test_fixed_station_dates_gaps_worst_case_order_and_missingness(self):
        from scripts.forecasting.final_statistics import diagnostic_cases

        f = predictions()
        f.loc[0, "target_date"] = pd.Timestamp("2023-01-02")
        f.loc[0, "DATE"] = pd.Timestamp("2023-01-01")
        raw = f[["STATION", "DATE"]].assign(f0=np.nan, f1=1.0)
        reps = {"stations": ["A", "B", "ABSENT"], "selected": [], "training_only": True}
        result = diagnostic_cases(
            f, config(), reps, features=["f0", "f1"], feature_frame=raw
        )
        self.assertEqual(result["worst_errors"][0]["STATION"], "B")
        self.assertEqual(result["worst_errors"][0]["selected_absolute_error_c"], 10.0)
        self.assertEqual(result["worst_errors"][0]["missing_predictor_count"], 1)
        self.assertEqual(len(result["representative_series"]), 3)
        a = result["representative_series"][0]
        self.assertEqual(a["n"], 1)
        self.assertEqual(a["missing_dates"], 364)
        self.assertEqual(len(a["rows"]), 365)
        self.assertIsNone(a["rows"][0]["observed_c"])
        self.assertEqual(result["representative_series"][2]["status"], "absent")
