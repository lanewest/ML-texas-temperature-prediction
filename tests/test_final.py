"""Final-only scientific boundaries, schema and legacy input contracts."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def config():
    return json.loads((ROOT / "configs/final_evaluation.json").read_text())


class FinalContractTests(unittest.TestCase):
    def test_strict_policy_and_probability_units(self):
        from scripts.forecasting.final_config import validate_final_config
        from scripts.forecasting.artifacts import WorkflowError

        c = config()
        self.assertEqual(validate_final_config(c), c)
        changes = [
            lambda x: x["bootstrap"].update(percentiles=[2.5, 97.5]),
            lambda x: x["bootstrap"].update(quantile_probabilities=[2.5, 97.5]),
            lambda x: x["bootstrap"].update(seed=152),
            lambda x: x["split"].update(training_target_end="2021-01-01"),
            lambda x: x["eligibility"].update(drop_for_other_missing_predictors=True),
            lambda x: x["accepted_selection"].update(candidate_id="compact_1950"),
            lambda x: x.update(seed=float("nan")),
        ]
        for change in changes:
            bad = copy.deepcopy(c)
            change(bad)
            with self.subTest(change=change), self.assertRaises(WorkflowError):
                validate_final_config(bad)

    def test_reporting_is_not_scientific_identity(self):
        from scripts.forecasting.final_config import (
            scientific_policy,
            validate_final_config,
        )

        a = config()
        b = copy.deepcopy(a)
        b["reporting"]["figure_dpi"] = 180
        b["reporting"]["temperature_and_error_decimals"] = 5
        validate_final_config(b)
        self.assertEqual(scientific_policy(a), scientific_policy(b))
        b["bootstrap"]["block_days"] = 14
        self.assertNotEqual(scientific_policy(a), scientific_policy(b))

    def test_fixture_overrides_are_explicit(self):
        from scripts.forecasting.final_config import validate_final_config, require_real
        from scripts.forecasting.artifacts import WorkflowError

        c = config()
        c["resources"]["min_available_memory_bytes"] = 1
        with self.assertRaises(WorkflowError):
            validate_final_config(c)
        c["fixture"] = True
        validate_final_config(c)
        with self.assertRaises(WorkflowError):
            require_real(c)

    def test_relocation_requires_exact_bytes(self):
        from scripts.forecasting.final_inputs import resolve_bound_path
        from scripts.forecasting.artifacts import file_hash, WorkflowError

        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "accepted.json"
            p.write_text('{"accepted":true}')
            digest = file_hash(p)
            self.assertEqual(
                resolve_bound_path(
                    "/old/accepted.json", digest, {"/old/accepted.json": str(p)}
                ),
                p.resolve(),
            )
            p.write_text('{"accepted":false}')
            with self.assertRaises(WorkflowError):
                resolve_bound_path(
                    "/old/accepted.json", digest, {"/old/accepted.json": str(p)}
                )

    def test_scientific_file_scope_excludes_renderer(self):
        from scripts.forecasting.final_inputs import (
            SCIENTIFIC_FILES,
            scientific_code_identity,
        )
        from scripts.forecasting.artifacts import WorkflowError

        self.assertIn("scripts/forecasting/final_statistics.py", SCIENTIFIC_FILES)
        self.assertNotIn("scripts/forecasting/final_reporting.py", SCIENTIFIC_FILES)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(WorkflowError):
                scientific_code_identity(root)
            for name in SCIENTIFIC_FILES:
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("")
            before = scientific_code_identity(root)
            p = root / "scripts/forecasting/final_reporting.py"
            p.write_text("changed renderer")
            self.assertEqual(scientific_code_identity(root), before)
            p = root / "scripts/forecasting/final_statistics.py"
            p.write_text("VALUE = 'changed science'\n")
            self.assertNotEqual(scientific_code_identity(root), before)


class FinalTemporalTests(unittest.TestCase):
    def frame(self):
        import pandas as pd
        import numpy as np

        days = pd.to_datetime(
            [
                "2016-01-01",
                "2020-12-28",
                "2020-12-29",
                "2020-12-30",
                "2020-12-31",
                "2021-01-01",
            ]
        )
        return pd.concat(
            [
                pd.DataFrame(
                    {
                        "STATION": sid,
                        "DATE": days,
                        "target_date": days + pd.Timedelta(days=1),
                        "TMAX": np.arange(len(days), dtype="float32") + offset,
                        "target_tmax": np.arange(len(days), dtype="float32")
                        + offset
                        + 1,
                        "LATITUDE": 31.0 + offset,
                        "LONGITUDE": -96.0 + offset,
                        "ELEVATION": 100.0,
                    }
                )
                for sid, offset in [("A", 0), ("B", 1)]
            ],
            ignore_index=True,
        )

    def test_training_filter_and_future_mutation(self):
        import pandas as pd
        from scripts.forecasting.final_splits import read_training, population_record
        from scripts.forecasting.final_statistics import training_statistics

        c = config()
        c["fixture"] = True
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "history.parquet"
            frame = self.frame()
            frame.to_parquet(p, index=False)
            a = read_training(p, c)
            sa = training_statistics(a, c)
            self.assertLess(str(a.target_date.max().date()), "2020-12-31")
            record = population_record(a, c, training=True)
            self.assertEqual(record["n"], 6)
            self.assertEqual(record["actual_max"], "2020-12-30")
            frame.loc[
                frame.target_date > pd.Timestamp("2020-12-30"),
                ["TMAX", "target_tmax", "LATITUDE"],
            ] = 9999
            frame.to_parquet(p, index=False)
            b = read_training(p, c)
            pd.testing.assert_frame_equal(a, b)
            self.assertEqual(sa, training_statistics(b, c))

    def test_training_statistics_ties_coordinates_and_empty_columns(self):
        import pandas as pd
        import numpy as np
        from scripts.forecasting.final_statistics import training_statistics
        from scripts.forecasting.transformations import RepresentationTransform
        from scripts.forecasting.history_config import EXPANDED

        c = config()
        f = self.frame()
        f = f[f.target_date <= pd.Timestamp("2020-12-30")].copy()
        f["target_tmax"] = 10.0
        s = training_statistics(f, c)
        self.assertEqual(s["thresholds"]["q05_c"], 10.0)
        self.assertEqual(s["thresholds"]["q95_c"], 10.0)
        self.assertEqual(set(s["representatives"]["stations"]), {"A", "B"})
        f["LATITUDE"] = np.nan
        self.assertEqual(training_statistics(f, c)["representatives"]["stations"], [])
        x = np.ones((30, 88), dtype="float32")
        x[:, 0] = np.nan
        transform = RepresentationTransform("expanded").fit(x, EXPANDED)
        held = x.copy()
        held[:, 0] = 100.0
        held[0, 1] = np.nan
        got = transform.transform(held)
        self.assertTrue((got[:, 0] == 0).all())
        self.assertTrue(np.isnan(got[0, 1]))

    def test_invalid_horizon_and_nonfinite_target_fail(self):
        import pandas as pd
        from scripts.forecasting.final_splits import read_training
        from scripts.forecasting.artifacts import WorkflowError

        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "history.parquet"
            f = self.frame()
            f.loc[0, "DATE"] += pd.Timedelta(days=1)
            f.to_parquet(p, index=False)
            with self.assertRaises(WorkflowError):
                read_training(p, config())
            f = self.frame()
            f.loc[0, "target_tmax"] = float("nan")
            f.to_parquet(p, index=False)
            with self.assertRaises(WorkflowError):
                read_training(p, config())
