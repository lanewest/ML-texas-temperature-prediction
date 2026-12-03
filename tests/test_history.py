"""Feature002 scientific schema, history and input identity checks."""

import copy, json, tempfile, unittest
import numpy as np
from pathlib import Path
from scripts.forecasting.artifacts import WorkflowError

ROOT = Path(__file__).resolve().parents[1]


class HistoryContractTests(unittest.TestCase):
    def test_strict_config(self):
        from scripts.forecasting.history_config import (
            load_history_config,
            EXPANDED,
            TEMPERATURE,
            COVERAGE,
            CONTEXT,
        )

        cfg = load_history_config(ROOT / "configs/history_experiments.json")
        self.assertEqual(
            (len(TEMPERATURE), len(COVERAGE), len(CONTEXT), len(EXPANDED)),
            (77, 6, 5, 88),
        )
        mutations = [
            lambda c: c["history"].update(std_ddof=1),
            lambda c: c["history"].update(windows=[7, 14, 31]),
            lambda c: c["pca"].update(unknown=True),
            lambda c: c["boosting"].update(max_iter=1),
            lambda c: c["confirmation"].update(final_test_access=True),
            lambda c: c["tuning_folds"][0].update(evaluation_end="2025-12-31"),
        ]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            for i, mutate in enumerate(mutations):
                c = copy.deepcopy(cfg)
                mutate(c)
                p.write_text(json.dumps(c))
                with self.subTest(case=i), self.assertRaises(WorkflowError):
                    load_history_config(p)
            c = copy.deepcopy(cfg)
            c["resources"].update(
                min_available_memory_bytes=1, min_free_staging_bytes=1
            )
            p.write_text(json.dumps(c))
            load_history_config(p)


class HistoryCalendarTests(unittest.TestCase):
    def test_all_offsets_windows_and_parent_equivalence(self):
        import pandas as pd, numpy as np
        from scripts.forecasting.history import history_features
        from scripts.forecasting.data import station_features
        from scripts.forecasting.history_config import EXPANDED, COMPACT

        days = pd.date_range("2000-02-01", "2000-04-10")
        days = days.delete(10)
        frame = pd.DataFrame(
            {
                "STATION": "A",
                "DATE": days,
                "TMIN": np.arange(len(days), dtype="float32"),
                "TMAX": np.arange(len(days), dtype="float32") + 10,
                "LATITUDE": 31.0,
                "LONGITUDE": -96.0,
                "ELEVATION": 100.0,
            }
        )
        got = history_features(frame)
        parent = station_features(
            frame.assign(DATE=frame.DATE.dt.strftime("%Y-%m-%d")).to_dict("records")
        )
        pd.testing.assert_frame_equal(
            got[
                ["STATION", "DATE", "target_date", "target_tmax", *COMPACT]
            ].reset_index(drop=True),
            parent[
                ["STATION", "DATE", "target_date", "target_tmax", *COMPACT]
            ].reset_index(drop=True),
        )
        self.assertEqual(len(EXPANDED), 88)
        for _, row in got.iterrows():
            for n in range(1, 31):
                old = frame[frame.DATE == row.DATE - pd.Timedelta(days=n)]
                for t in ["tmin", "tmax"]:
                    expected = old[t.upper()].iloc[0] if len(old) else np.nan
                    np.testing.assert_allclose(
                        row[f"{t}_lag_{n}d"], expected, equal_nan=True
                    )
            for w, minimum in [(7, 6), (14, 12), (30, 24)]:
                window = frame[
                    frame.DATE.between(row.DATE - pd.Timedelta(days=w - 1), row.DATE)
                ]
                for t in ["tmin", "tmax"]:
                    vals = window[t.upper()].dropna()
                    self.assertEqual(row[f"{t}_rolling_{w}d_count"], len(vals))
                    for stat, value in [
                        ("mean", vals.mean()),
                        ("std", vals.std(ddof=0)),
                    ]:
                        np.testing.assert_allclose(
                            row[f"{t}_rolling_{w}d_{stat}"],
                            value if len(vals) >= minimum else np.nan,
                            rtol=1e-6,
                            equal_nan=True,
                        )
        with self.assertRaises(WorkflowError):
            history_features(pd.concat([frame, frame.assign(STATION="B")]))

    def test_missing_operands_and_zero_counts(self):
        import pandas as pd, numpy as np
        from scripts.forecasting.history import history_features

        df = pd.DataFrame(
            {
                "STATION": ["A"] * 2,
                "DATE": pd.to_datetime(["2000-01-01", "2000-01-02"]),
                "TMIN": [np.nan, np.nan],
                "TMAX": [10.0, 11.0],
                "LATITUDE": [31.0] * 2,
                "LONGITUDE": [-96.0] * 2,
                "ELEVATION": [np.nan] * 2,
            }
        )
        row = history_features(df).iloc[0]
        self.assertEqual(row.tmin_rolling_7d_count, 0)
        self.assertTrue(np.isnan(row.temperature_range))
        self.assertTrue(np.isnan(row.tmax_rolling_7d_mean))


class HistoryPopulationTests(unittest.TestCase):
    def test_both_training_histories_share_keys(self):
        import tempfile
        from tests.test_history_cli import history_fixture
        from scripts.forecasting.history_splits import materialize_history_populations

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            cfg, _, _, reference, history, _ = history_fixture(p, self)
            populations = materialize_history_populations(
                history / "history_manifest.json", reference, cfg, p / "pop"
            )
            self.assertEqual(len(populations), 6)
            for i in range(0, 6, 2):
                a, b = populations[i : i + 2]
                self.assertEqual(a["key_sha256"], b["key_sha256"])
                self.assertEqual(a["scored_rows"], b["scored_rows"])
                self.assertLess(a["training_rows"], b["training_rows"] + 10000)
                self.assertGreater(a["training_rows"], b["training_rows"])
                self.assertNotEqual(a["training_key_sha256"], b["training_key_sha256"])
                self.assertGreaterEqual(b["actual_training_min"], "1980-01-01")
                self.assertLess(b["actual_training_max"], b["fold"]["first_issue_day"])


import pandas as pd


class ContextTests(unittest.TestCase):
    def test_groups_timing_and_unknowns(self):
        from scripts.forecasting.history_experiments import (
            contextual_metrics,
            timing_subset,
        )
        from scripts.forecasting.artifacts import WorkflowError

        f = pd.DataFrame(
            {
                "STATION": ["A", "A", "B", "B"],
                "target_date": pd.to_datetime(
                    ["2000-01-01", "2000-04-01", "2000-07-01", "2000-10-01"]
                ),
                "target_tmax": [1.0, 2.0, 3.0, 4.0],
                "prediction": [0.0, 3.0, 4.0, 3.0],
            }
        )
        r = contextual_metrics(f)
        self.assertEqual(sum(x["n"] for x in r["seasons"]), 4)
        self.assertEqual(sum(x["n"] for x in r["stations"]), 4)
        absent = contextual_metrics(f.iloc[:1])
        self.assertEqual(
            [x["season"] for x in absent["seasons"] if x["n"] == 0],
            ["MAM", "JJA", "SON"],
        )
        clocks = pd.DataFrame(
            {
                "STATION": ["A", "B"],
                "TMIN_time_token": ["0700", "9999"],
                "TMAX_time_token": ["0700", "0700"],
            }
        )
        counts = [
            {
                "fold_id": "fold1",
                "primary_rows": 100,
                "subset_rows": 79,
                "subset_stations": 30,
            }
        ]
        self.assertFalse(
            timing_subset(clocks, counts, availability_established=True)["feasible"]
        )
        counts[0]["subset_rows"] = 80
        self.assertFalse(
            timing_subset(clocks, counts, availability_established=False)["feasible"]
        )
        good = pd.DataFrame(
            {
                "STATION": [str(i) for i in range(30)],
                "TMIN_time_token": ["0700"] * 30,
                "TMAX_time_token": ["0700"] * 30,
            }
        )
        self.assertTrue(
            timing_subset(good, counts, availability_established=True)["feasible"]
        )
        self.assertFalse(
            timing_subset(clocks, counts, availability_established=True)["feasible"]
        )


class HistoryReadGuardTests(unittest.TestCase):
    def test_future_targets_refused_before_any_data_read(self):
        from scripts.forecasting.history_experiments import fit_history_cell
        from scripts.forecasting.history_config import load_history_config
        from scripts.forecasting.artifacts import WorkflowError

        cfg = load_history_config(ROOT / "configs/history_experiments.json")
        fold = {**cfg["tuning_folds"][-1], "evaluation_end": "2025-12-31"}
        with self.assertRaises(WorkflowError):
            fit_history_cell(
                {
                    "config": cfg,
                    "fold": fold,
                    "representation": "expanded",
                    "attempt": "never-created",
                    "candidate_id": "expanded_1950",
                    "table": "must-not-be-read",
                }
            )

    def test_future_observations_do_not_change_issue_features(self):
        from scripts.forecasting.history import history_features
        from scripts.forecasting.history_config import EXPANDED

        f = pd.DataFrame(
            {
                "STATION": ["A"] * 65,
                "DATE": pd.date_range("2000-12-01", periods=65),
                "TMIN": np.arange(65, dtype=float),
                "TMAX": np.arange(65, dtype=float) + 10,
                "LATITUDE": [31.0] * 65,
                "LONGITUDE": [-96.0] * 65,
                "ELEVATION": [100.0] * 65,
            }
        )
        a = history_features(f)
        f.loc[40:, ["TMIN", "TMAX"]] += 500
        b = history_features(f)
        pd.testing.assert_frame_equal(
            a.loc[a.DATE < "2001-01-10", EXPANDED],
            b.loc[b.DATE < "2001-01-10", EXPANDED],
        )


class TimingSensitivityTests(unittest.TestCase):
    def test_saved_prediction_subsets_without_fitting(self):
        from scripts.forecasting.history_experiments import saved_timing_sensitivity
        from scripts.forecasting.artifacts import key_hash

        with tempfile.TemporaryDirectory() as d:
            cells = []
            subsets = {}
            for fold in ["fold1", "fold2", "fold3"]:
                f = pd.DataFrame(
                    {
                        "STATION": [str(j) for j in range(30)],
                        "target_date": pd.to_datetime(["2000-01-01"] * 30),
                        "target_tmax": [10.0] * 30,
                        "TMAX": [9.0] * 30,
                        "prediction": [10.5] * 30,
                    }
                )
                subsets[fold] = f[["STATION", "target_date"]]
                for rep in ["compact", "expanded"]:
                    p = Path(d) / (fold + rep)
                    p.mkdir()
                    f.to_parquet(p / "predictions.parquet", index=False)
                    cells.append(
                        {
                            "metrics": {"candidate_id": rep + "_1950", "fold_id": fold},
                            "attempt": str(p),
                        }
                    )
            result = saved_timing_sensitivity(cells, subsets, {"feasible": True})
            self.assertEqual(len(result), 6)
            self.assertTrue(
                all(
                    r["metrics"]["n"] == 30 and r["metrics"]["mae_c"] == 0.5
                    for r in result
                )
            )
            self.assertTrue(all(r["additional_fits"] == 0 for r in result))
            self.assertEqual(
                saved_timing_sensitivity(cells, subsets, {"feasible": False}), []
            )


class ReporterIdentityTests(unittest.TestCase):
    def test_saved_report_retains_original_producer(self):
        from scripts.forecasting.history_experiments import history_runtime_provenance
        from scripts.forecasting.history_config import load_history_config
        from scripts.forecasting.artifacts import hash_object

        cfg = load_history_config(ROOT / "configs/history_experiments.json")
        old = {"implementation_sha256": "old"}
        new = {"implementation_sha256": "new"}
        m = {
            "source_sha256": cfg["parent_source_sha256"],
            "config_sha256": hash_object(cfg),
            "producer": {"provenance": old},
        }
        self.assertEqual(history_runtime_provenance(m, cfg, new, "summarize"), old)
        for stage in ["pilot", "full", "freeze", "confirm"]:
            with self.assertRaises(WorkflowError):
                history_runtime_provenance(m, cfg, new, stage)
        self.assertEqual(history_runtime_provenance(m, cfg, old, "pilot"), old)


class SavedMetricVerificationTests(unittest.TestCase):
    def fixture(self):
        from scripts.forecasting.history_config import load_history_config
        from scripts.forecasting.experiments import prediction_metrics

        cfg = load_history_config(ROOT / "configs/history_experiments.json")
        frame = pd.DataFrame(
            {
                "STATION": ["A", "B", "C", "D"],
                "target_date": pd.to_datetime(
                    ["2000-01-01", "2000-04-01", "2000-07-01", "2000-10-01"]
                ),
                "target_tmax": [10.0, 20.0, 30.0, 40.0],
                "TMAX": [9.0, 19.0, 29.0, 39.0],
                "prediction": [10.5, 19.5, 31.0, 39.0],
            }
        )
        frame["DATE"] = frame.target_date - pd.Timedelta(days=1)
        frame["signed_error"] = frame.prediction - frame.target_tmax
        keys = frame[["STATION", "target_date"]].copy()
        metrics, stations, seasons = prediction_metrics(frame, frame.prediction, keys)
        metrics.update(
            candidate_id="expanded_1950",
            representation="expanded",
            fold_id="fold1",
            history_start="1950-01-01",
            training_key_sha256="train",
            actual_training_max="1999-12-30",
            raw_feature_count=88,
            transformed_feature_count=88,
            key_sha256="score",
        )
        population = {
            "fold": cfg["tuning_folds"][0],
            "scored_rows": 4,
            "training_rows": 20,
            "training_key_sha256": "train",
        }
        fit = {
            "training_rows": 20,
            "training_key_sha256": "train",
            "training_only": True,
            "transformed_features": list(range(88)),
        }
        resource = {
            "termination_reason": None,
            "sampled_peak_rss_bytes": 1,
            "elapsed_seconds": 1,
            "preflight": {
                "available_memory_bytes": 10**12,
                "free_staging_bytes": 10**12,
            },
        }
        return cfg, frame, keys, metrics, stations, seasons, population, fit, resource

    def verify(self, mutation=None):
        from unittest.mock import patch
        from scripts.forecasting import history_experiments as h

        cfg, frame, keys, m, stations, seasons, pop, fit, resource = self.fixture()
        pooled = {k: m[k] for k in ["n", "mae_c", "rmse_c", "bias_c"]}
        if mutation:
            mutation(m, seasons)
        cell = {"metrics": m, "resources": resource, "attempt": "/fixture/cell"}

        def read(path):
            return {
                "fold1_1950.json": pop,
                "fit_metadata.json": fit,
                "season_metrics.json": seasons,
                "ablation.json": {
                    "candidates": [{"candidate_id": "expanded_1950", "metrics": pooled}]
                },
            }[Path(path).name]

        def parquet(path, *args, **kwargs):
            if Path(path).name == "predictions.parquet":
                return frame.copy()
            if Path(path).name == "station_metrics.parquet":
                return pd.DataFrame(stations)
            return keys.copy()

        with (
            patch.object(h, "collect_cells", return_value=([cell], [])),
            patch.object(h, "read_json", side_effect=read),
            patch.object(h, "read_exposures", return_value=[]),
            patch.object(h, "atomic_json"),
            patch.object(pd, "read_parquet", side_effect=parquet),
            patch.object(Path, "exists", return_value=False),
        ):
            return h.verify_saved_evidence("/fixture", "e", cfg, "/reports")

    def test_correct_saved_metrics(self):
        self.assertEqual(
            self.verify()["cell_checks"][0]["context_reconciliation"], "passed"
        )

    def test_reject_wrong_fold_metrics_and_skill(self):
        for key in ["mae_c", "rmse_c", "bias_c", "mae_skill"]:
            with self.subTest(key=key), self.assertRaises(WorkflowError):
                self.verify(lambda m, s: m.update({key: 999.0}))
        with self.assertRaises(WorkflowError):
            self.verify(
                lambda m, s: m.update(skill_undefined_reason="zero_persistence_mae")
            )

    def test_reject_incomplete_or_corrupt_seasons(self):
        mutations = [
            lambda m, s: s.clear(),
            lambda m, s: s.pop(),
            lambda m, s: s.append(s[0].copy()),
            lambda m, s: s[0].update(season="MAM"),
        ]
        mutations += [
            lambda m, s, k=k: s[0].update({k: 999.0})
            for k in [
                "sum_abs_error",
                "sum_squared_error",
                "sum_error",
                "rmse_c",
                "bias_c",
            ]
        ]
        for i, mutation in enumerate(mutations):
            with self.subTest(case=i), self.assertRaises(WorkflowError):
                self.verify(mutation)

    def test_zero_baseline_and_absent_season_conventions(self):
        from scripts.forecasting.history_experiments import compare_saved_metrics
        from scripts.forecasting.experiments import aggregate_metrics, error_sums

        expected = aggregate_metrics([error_sums([10.0, 20.0], [11.0, 19.0])], 0.0)
        compare_saved_metrics(dict(expected), expected, "zero baseline")
        for actual in [
            {**expected, "mae_skill": 0.0},
            {k: v for k, v in expected.items() if k != "skill_undefined_reason"},
        ]:
            with self.assertRaises(WorkflowError):
                compare_saved_metrics(actual, expected, "zero baseline")
        absent = {"n": 0, "mae_c": None, "rmse_c": None, "bias_c": None}
        wanted = {
            **absent,
            "sum_abs_error": 0.0,
            "sum_squared_error": 0.0,
            "sum_error": 0.0,
        }
        compare_saved_metrics(absent, wanted, "absent")
        with self.assertRaises(WorkflowError):
            compare_saved_metrics({**absent, "rmse_c": 0.0}, wanted, "absent")


class TimingIntegrationTests(unittest.TestCase):
    def run_context(
        self,
        established=True,
        conflict=False,
        extra_absent=False,
        completed_confirmation=False,
    ):
        from unittest.mock import patch
        from scripts.forecasting import history_experiments as h
        from scripts.forecasting.history_config import load_history_config
        from scripts.forecasting.artifacts import (
            atomic_json,
            publish_manifest,
            read_json,
        )
        from scripts.forecasting.history_splits import history_paths

        cfg = load_history_config(ROOT / "configs/history_experiments.json")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            root = p / "run"
            root.mkdir()
            source = p / "history"
            source.mkdir()
            cells = []
            observations = []
            coverage = []
            proof = []
            for fold, year in [("fold1", 2000), ("fold2", 2005), ("fold3", 2010)]:
                target = pd.Timestamp(year, 1, 2)
                f = pd.DataFrame(
                    {
                        "STATION": [str(j) for j in range(30)],
                        "DATE": [target - pd.Timedelta(days=1)] * 30,
                        "target_date": [target] * 30,
                        "target_tmax": [10.0] * 30,
                        "TMAX": [9.0] * 30,
                        "prediction": [10.5] * 30,
                    }
                )
                for station in f.STATION:
                    for day in [target - pd.Timedelta(days=1), target]:
                        observations.append(
                            {
                                "STATION": station,
                                "DATE": day,
                                "TMIN_time_token": "0700",
                                "TMAX_time_token": (
                                    "0800"
                                    if conflict
                                    and station == "0"
                                    and fold == "fold1"
                                    and day == target
                                    else "0700"
                                ),
                            }
                        )
                    coverage.append(
                        {
                            "STATION": station,
                            "year": year,
                            "station_days": 2,
                            "valid_tmin": 2,
                            "valid_tmax": 2,
                            "missing_latitude": 0,
                            "missing_longitude": 0,
                            "missing_elevation": 0,
                        }
                    )
                    proof.append(
                        {
                            "STATION": station,
                            "year": year,
                            "reporting_window": "Both extrema use the same documented daily window.",
                            "availability": "Issue summary is available before the forecast.",
                        }
                    )
                for cid in ["persistence", "compact_1950", "expanded_1950"]:
                    attempt = root / (fold + cid)
                    attempt.mkdir()
                    f.to_parquet(attempt / "predictions.parquet", index=False)
                    cells.append(
                        {
                            "metrics": {"candidate_id": cid, "fold_id": fold, "n": 30},
                            "attempt": str(attempt),
                        }
                    )
            confirmed = []
            if completed_confirmation:
                target = pd.Timestamp("2016-01-02")
                confirm_frame = f.assign(
                    DATE=target - pd.Timedelta(days=1), target_date=target
                )
                for cid in ["persistence", "expanded_1950"]:
                    attempt = root / ("confirmation" + cid)
                    attempt.mkdir()
                    confirm_frame.to_parquet(
                        attempt / "predictions.parquet", index=False
                    )
                    confirmed.append(
                        {"metrics": {"candidate_id": cid}, "attempt": str(attempt)}
                    )
                for sid in [*f.STATION, "ABSENT_CONFIRM"]:
                    coverage.append(
                        {
                            "STATION": sid,
                            "year": 2016,
                            "station_days": 1,
                            "valid_tmin": 1,
                            "valid_tmax": 1,
                            "missing_latitude": 0,
                            "missing_longitude": 0,
                            "missing_elevation": 0,
                        }
                    )
                atomic_json(root / "confirmation_completion.json", {"fixture": True})
                atomic_json(
                    root / "population/confirmation_1950.json",
                    {
                        "fold": {
                            "id": "confirmation",
                            "train_start": "1950-01-01",
                            "evaluation_start": "2016-01-01",
                            "evaluation_end": "2020-12-31",
                        }
                    },
                )
            if extra_absent:
                coverage.append(
                    {
                        "STATION": "ABSENT",
                        "year": 2000,
                        "station_days": 1,
                        "valid_tmin": 0,
                        "valid_tmax": 0,
                        "missing_latitude": 0,
                        "missing_longitude": 0,
                        "missing_elevation": 0,
                    }
                )
            pd.DataFrame(coverage).to_parquet(
                source / "station_year_coverage.parquet", index=False
            )
            pd.DataFrame(observations).to_parquet(
                source / "timing_observations.parquet", index=False
            )
            atomic_json(
                source / "reporting_availability.json",
                {
                    "schema_version": 1,
                    "status": "established" if established else "unestablished",
                    "basis": "Controlled fixture reporting and publication documentation.",
                    "station_years": proof if established else [],
                },
            )
            atomic_json(
                source / "feature_audit.json",
                {
                    "timing": {
                        "clock_categories": {
                            "known_clock": 360,
                            "end_of_day_2400": 0,
                            "missing": 0,
                            "malformed": 0,
                        },
                        "agreement": {"agree": 180},
                        "publication_availability_verified": False,
                    }
                },
            )
            atomic_json(source / "feature_schema.json", {})
            pd.DataFrame({"n": [0]}).to_parquet(source / "target_eligibility.parquet")
            f.to_parquet(source / "history.parquet")
            files = [q.name for q in source.iterdir()]
            publish_manifest(
                source,
                "history_manifest.json",
                "h",
                files,
                {
                    "history_table": "history.parquet",
                    "feature_audit": "feature_audit.json",
                    "feature_schema": "feature_schema.json",
                    "target_eligibility": "target_eligibility.parquet",
                },
            )
            atomic_json(
                root / "input_paths.json",
                {"history_manifest": str(source / "history_manifest.json")},
            )
            _, paths = history_paths(source / "history_manifest.json")
            with (
                patch.object(h, "collect_cells", return_value=(cells, [])),
                patch.object(
                    h,
                    "validate_freeze",
                    return_value={
                        "training_start": "1950-01-01",
                        "selected_candidate_id": "expanded_1950",
                        "representation": "expanded",
                    },
                ),
                patch.object(h, "validate_manifest"),
                patch.object(
                    h,
                    "accepted_cell",
                    side_effect=lambda r, e, c: (
                        next(
                            x
                            for x in confirmed
                            if x["metrics"]["candidate_id"] == c["candidate_id"]
                        ),
                        {},
                    ),
                ),
            ):
                h.context_reports(root, "e", cfg, paths, p / "reports")
            result = read_json(p / "reports/e/timing_feasibility.json")
            result["reported_context"] = read_json(p / "reports/e/context.json")[
                "candidates"
            ]
            if completed_confirmation:
                result["reported_confirmation"] = read_json(
                    p / "reports/e/confirmation_context.json"
                )["candidates"]
            return result

    def test_saved_confirmation_context_labels_absent_sources(self):
        contexts = self.run_context(established=False, completed_confirmation=True)[
            "reported_confirmation"
        ]
        for context in contexts.values():
            row = next(
                r for r in context["stations"] if r["STATION"] == "ABSENT_CONFIRM"
            )
            self.assertEqual(row["status"], "absent")
            self.assertEqual(row["n"], 0)
            self.assertIsNone(row["mae_c"])
            self.assertEqual(context["mean_station_mae_c"], 0.5)

    def test_declared_source_station_without_scored_rows_is_reported(self):
        result = self.run_context(established=False, extra_absent=True)[
            "reported_context"
        ]["expanded_1950"]
        absent = next(row for row in result["stations"] if row["STATION"] == "ABSENT")
        self.assertEqual(absent["status"], "absent")
        self.assertEqual(absent["n"], 0)
        self.assertIsNone(absent["mae_c"])
        self.assertEqual(result["station_universe"]["stations"], 31)
        self.assertEqual(result["mean_station_mae_c"], 0.5)

    def test_feasible_pipeline_runs_all_six_saved_subsets(self):
        r = self.run_context()
        self.assertTrue(r["feasible"])
        self.assertEqual(len(r["sensitivity_metrics"]), 6)
        self.assertEqual(r["additional_fits"], 0)

    def test_clock_agreement_without_availability_is_insufficient(self):
        r = self.run_context(established=False)
        self.assertFalse(r["feasible"])
        self.assertEqual(r["sensitivity_metrics"], [])

    def test_clock_change_drops_below_station_floor(self):
        r = self.run_context(conflict=True)
        self.assertFalse(r["feasible"])
        tokens = next(
            x["tokens"]
            for x in r["clock_token_coverage"]
            if x["year"] == 2000 and x["element"] == "TMAX"
        )
        self.assertEqual({x["token"] for x in tokens}, {"0700", "0800"})


class AbsentStationTests(unittest.TestCase):
    def test_absent_stations_have_no_error_and_do_not_change_mean(self):
        from scripts.forecasting.history_experiments import contextual_metrics

        frame = pd.DataFrame(
            {
                "STATION": ["A"],
                "target_date": pd.to_datetime(["2000-01-01"]),
                "target_tmax": [10.0],
                "prediction": [12.0],
            }
        )
        r = contextual_metrics(frame, station_universe=["A", "B"])
        rows = {x["STATION"]: x for x in r["stations"]}
        self.assertEqual(set(rows), {"A", "B"})
        self.assertEqual(rows["B"]["status"], "absent")
        self.assertEqual(rows["B"]["n"], 0)
        self.assertIsNone(rows["B"]["mae_c"])
        self.assertIsNone(rows["B"]["rmse_c"])
        self.assertIsNone(rows["B"]["bias_c"])
        self.assertEqual(r["mean_station_mae_c"], 2.0)
        self.assertEqual(sum(x["n"] for x in r["stations"]), 1)
        with self.assertRaises(WorkflowError):
            contextual_metrics(frame, station_universe=["B"])
