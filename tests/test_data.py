"""Preparation quality, same-station calendar alignment and immutable source tests."""

import copy
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.forecasting.artifacts import load_config, WorkflowError, file_hash
from scripts.forecasting.data import parse_attributes, clean_observation, prepare_data

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    "STATION",
    "NAME",
    "LATITUDE",
    "LONGITUDE",
    "ELEVATION",
    "DATE",
    "TMIN",
    "TMAX",
    "TMIN_ATTRIBUTES",
    "TMAX_ATTRIBUTES",
]


def row(station, date, tmin="5", tmax="15", **extra):
    return {
        "STATION": station,
        "NAME": "fixture",
        "LATITUDE": "31",
        "LONGITUDE": "-96",
        "ELEVATION": "100",
        "DATE": date,
        "TMIN": tmin,
        "TMAX": tmax,
        "TMIN_ATTRIBUTES": ",,0",
        "TMAX_ATTRIBUTES": ",,0",
        **extra,
    }


def fixture(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "configs/model_comparison.json")

    def test_metadata_and_quality(self):
        self.assertEqual(parse_attributes(",,0")["time_class"], "missing")
        self.assertEqual(parse_attributes(",,0,0700")["time_token"], "0700")
        self.assertEqual(parse_attributes(",,0,2400")["time_class"], "end_of_day_2400")
        self.assertEqual(parse_attributes(",,0,9999")["time_class"], "malformed")
        r = clean_observation(row("A", "2000-01-01", "20", "10"), self.cfg)
        self.assertTrue(np.isnan(r["TMIN"]) and np.isnan(r["TMAX"]))
        self.assertTrue(r["pair_invalidated"])
        self.assertEqual(r["STATION"], "A")
        r = clean_observation(row("A", "2000-01-01", TMIN_ATTRIBUTES=",X,0"), self.cfg)
        self.assertTrue(np.isnan(r["TMIN"]))
        self.assertEqual(r["TMAX"], 15.0)
        r = clean_observation(row("A", "2000-01-01", TMIN_ATTRIBUTES="T,,0"), self.cfg)
        self.assertEqual(r["TMIN"], 5.0)
        with self.assertRaises(WorkflowError):
            clean_observation(row("A", "2000-01-01", TMIN_ATTRIBUTES=""), self.cfg)
        with self.assertRaises(WorkflowError):
            clean_observation(row("A", "bad"), self.cfg)
        with self.assertRaises(WorkflowError):
            clean_observation(row("A", "2000-01-01", LATITUDE="80"), self.cfg)

    def test_duplicates_calendar_gaps_and_pair_masking(self):
        rows = [
            row("A", "2000-02-27", "1", "10"),
            row("A", "2000-02-27", "1", "10"),
            row("A", "2000-02-27", "4", "99"),
            row("A", "2000-02-29", "2", "11"),
            row("A", "2000-03-01", "3", "12"),
            row("A", "2000-03-02", "30", "5"),
            row("A", "2000-03-03", "4", "13"),
            row("B", "2000-02-29", "5", "40"),
            row("B", "2000-03-01", "6", "41"),
        ]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "source.csv"
            fixture(p, rows)
            original = p.read_bytes()
            cfg = copy.deepcopy(self.cfg)
            cfg["source"]["expected_sha256"] = file_hash(p)
            out = Path(d) / "out"
            out.mkdir()
            audit = prepare_data(p, out, cfg, audit_only=False)
            examples = pd.read_parquet(out / "forecast_examples.parquet")
            a = examples[
                (examples.STATION == "A")
                & (examples.DATE == pd.Timestamp("2000-02-29"))
            ].iloc[0]
            self.assertEqual(a.tmax_lag_2d, 10.0)
            self.assertTrue(np.isnan(a.tmax_lag_1d))
            self.assertEqual(a.target_tmax, 12.0)
            self.assertFalse(
                (
                    (examples.STATION == "A")
                    & (examples.target_date == pd.Timestamp("2000-03-02"))
                ).any()
            )
            self.assertEqual(audit["duplicate_identical_rows"], 1)
            self.assertEqual(audit["duplicate_conflicting_rows"], 1)
            self.assertEqual(audit["station_days_with_tmin_above_tmax"], 1)
            self.assertEqual(audit["pair_invalidated_measurements"], 2)
            target_audit = pd.read_parquet(
                out / "audit/target_eligibility_by_date.parquet"
            )
            self.assertEqual(
                int(target_audit.candidate_issue_rows.sum()), audit["retained_rows"]
            )
            self.assertEqual(
                int(target_audit.usable_target_rows.sum()), audit["forecast_examples"]
            )
            self.assertGreater(int(target_audit.missing_target_observation.sum()), 0)
            self.assertGreater(int(target_audit.unusable_target_measurement.sum()), 0)
            self.assertEqual(p.read_bytes(), original)
            retained = pd.read_parquet(out / "audit/observations.parquet")
            bad = retained[
                (retained.STATION == "A")
                & (retained.DATE == pd.Timestamp("2000-03-02"))
            ].iloc[0]
            self.assertTrue(np.isnan(bad.TMIN))
            self.assertEqual(bad.NAME, "fixture")
            self.assertEqual(bad.TMIN_rejection_reason, "inconsistent_extrema")
            self.assertEqual(bad.TMAX_time_class, "missing")
