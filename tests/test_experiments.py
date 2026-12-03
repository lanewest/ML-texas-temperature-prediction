"""Scientific identity, publication and metric contracts."""

import copy
import json
import tempfile
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scripts.forecasting.artifacts import (
    load_config,
    hash_object,
    key_hash,
    file_hash,
    atomic_json,
    publish_manifest,
    validate_manifest,
    WorkflowError,
    run_lock,
    preflight,
    supervise,
    ResourceFailure,
)
from scripts.forecasting.experiments import error_sums, aggregate_metrics

ROOT = Path(__file__).resolve().parents[1]


class FoundationTests(unittest.TestCase):
    def test_nested_scientific_contract_and_budget_revisions(self):
        from scripts.forecasting.models import candidates

        cfg = load_config(ROOT / "configs/model_comparison.json")
        mutations = [
            lambda c: c["features"].update(lag_match="future"),
            lambda c: c["availability"].update(training_rule="allow_future"),
            lambda c: c["ridge"].update(fit_intercept=False),
            lambda c: c["pilot"].update(projection_contingency=0),
            lambda c: c["boosting"]["candidates"][0].update(max_iter=999),
            lambda c: c["preparation"].update(unknown_policy=True),
            lambda c: c["source"].update(
                bounds={"north": 90, "south": -90, "east": 180, "west": -180}
            ),
            lambda c: c["resources"].update(blas_threads=True),
            lambda c: c["ridge"].update(alphas=[1, 10, 100, 1.0000001]),
            lambda c: c.update(budget_revision={"reason": " "}),
            lambda c: (
                c.update(budget_revision={"reason": "reviewed"}),
                c["boosting"]["candidates"][1].update(id="persistence"),
            ),
        ]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            for index, mutation in enumerate(mutations):
                bad = copy.deepcopy(cfg)
                mutation(bad)
                p.write_text(json.dumps(bad))
                with self.subTest(case=index), self.assertRaises(WorkflowError):
                    load_config(p)
            revised = copy.deepcopy(cfg)
            revised["boosting"]["candidates"][0]["max_iter"] = 110
            revised["budget_revision"] = {
                "reason": "Measured pilot permits revised iterations"
            }
            p.write_text(json.dumps(revised))
            accepted = load_config(p)
            self.assertEqual(candidates(accepted)[4]["params"]["max_iter"], 110)

    def test_config_and_strict_validation(self):
        cfg = load_config(ROOT / "configs/model_comparison.json")
        self.assertEqual(len(cfg["features"]["columns"]), 13)
        for mutate in [
            lambda c: c.update(schema_version=True),
            lambda c: c["boosting"].update(early_stopping=True),
            lambda c: c["folds"][0].update(train_target_end="1999-12-31"),
            lambda c: c["features"]["columns"].append("target_tmax"),
            lambda c: c["resources"].update(workers=True),
            lambda c: c["reference_baseline"].update(scored_rows=[1]),
            lambda c: c.update(unknown_policy=True),
        ]:
            with tempfile.TemporaryDirectory() as d:
                bad = copy.deepcopy(cfg)
                mutate(bad)
                path = Path(d) / "bad.json"
                path.write_text(json.dumps(bad))
                with self.assertRaises(WorkflowError):
                    load_config(path)

    def test_hash_identity_and_keys(self):
        self.assertEqual(hash_object({"b": 2, "a": 1}), hash_object({"a": 1, "b": 2}))
        self.assertNotEqual(hash_object({"source": "a"}), hash_object({"source": "b"}))
        with self.assertRaises(ValueError):
            hash_object({"bad": float("nan")})
        keys = [("B", "2000-01-02"), ("A", "2000-01-01")]
        self.assertEqual(key_hash(keys), key_hash(reversed(keys)))
        with self.assertRaises(WorkflowError):
            key_hash([("A\tB", "2000-01-01")])
        with self.assertRaises(WorkflowError):
            key_hash([keys[0], keys[0]])

    def test_transaction_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            atomic_json(root / "metrics.json", {"n": 2})
            publish_manifest(root, "completion.json", "identity", ["metrics.json"])
            self.assertEqual(
                validate_manifest(root / "completion.json", "identity")["status"],
                "completed",
            )
            with self.assertRaises(WorkflowError):
                validate_manifest(root / "completion.json", "different")
            atomic_json(root / "metrics.json", {"n": 3})
            with self.assertRaises(WorkflowError):
                validate_manifest(root / "completion.json")
            with patch("os.replace", side_effect=OSError("disk failed")):
                with self.assertRaises(OSError):
                    atomic_json(root / "absent.json", {"a": 1})
            self.assertFalse((root / "absent.json").exists())

    def test_metric_conventions_and_pooling(self):
        a = error_sums([1, 3], [2, 1])
        b = error_sums([5], [7])
        result = aggregate_metrics([a, b], baseline_mae=2)
        self.assertAlmostEqual(result["mae_c"], 5 / 3)
        self.assertAlmostEqual(result["bias_c"], 1 / 3)
        self.assertAlmostEqual(result["rmse_c"], 3**0.5)
        self.assertAlmostEqual(result["mae_skill"], 1 - (5 / 3) / 2)
        self.assertIsNone(aggregate_metrics([a], baseline_mae=0)["mae_skill"])
        for y, p in [([], []), ([1], [float("inf")]), ([1, 2], [1])]:
            with self.assertRaises(WorkflowError):
                error_sums(y, p)

    def test_resource_limits_and_exclusive_lock(self):
        cfg = load_config(ROOT / "configs/model_comparison.json")
        r = copy.deepcopy(cfg["resources"])
        r.update(
            min_available_memory_bytes=1, min_free_staging_bytes=1, max_cell_seconds=5
        )
        with tempfile.TemporaryDirectory() as d:
            with run_lock(Path(d) / "lock"):
                with self.assertRaises(WorkflowError):
                    with run_lock(Path(d) / "lock"):
                        pass
            code, out, record = supervise(
                [sys.executable, "-c", 'print("ok")'], r, cwd=d
            )
            self.assertEqual(code, 0)
            self.assertEqual(out.strip(), "ok")
            self.assertGreater(record["sampled_peak_rss_bytes"], 0)
            r["max_cell_seconds"] = 0.03
            r["rss_sample_seconds"] = 0.01
            with self.assertRaises(ResourceFailure):
                supervise([sys.executable, "-c", "import time;time.sleep(2)"], r, cwd=d)
            r["min_available_memory_bytes"] = 10**30
            with self.assertRaises(WorkflowError):
                preflight(r, d)

    def test_preflight_and_interruption_resource_evidence(self):
        from scripts.forecasting.artifacts import environment

        cfg = load_config(ROOT / "configs/model_comparison.json")
        r = copy.deepcopy(cfg["resources"])
        r.update(min_available_memory_bytes=1, min_free_staging_bytes=1)
        with tempfile.TemporaryDirectory() as d:
            measured = preflight(r, d)
            self.assertGreater(measured["available_memory_bytes"], 0)
            self.assertGreater(measured["free_staging_bytes"], 0)
            self.assertGreater(environment()["machine_memory_bytes"], 0)
            import time

            real_sleep = time.sleep
            interrupted = [False]

            def interrupt_once(seconds):
                if not interrupted[0]:
                    interrupted[0] = True
                    raise KeyboardInterrupt
                real_sleep(seconds)

            with patch(
                "scripts.forecasting.artifacts.time.sleep", side_effect=interrupt_once
            ):
                with self.assertRaises(KeyboardInterrupt) as caught:
                    supervise(
                        [sys.executable, "-c", "import time;time.sleep(10)"], r, cwd=d
                    )
            record = caught.exception.record
            self.assertEqual(record["termination_reason"], "sigint")
            self.assertIsNotNone(record["sampled_peak_rss_bytes"])
            self.assertGreater(record["elapsed_seconds"], 0)
            self.assertIsNotNone(record["returncode"])
            self.assertGreater(record["preflight"]["available_memory_bytes"], 0)


class ComparisonTests(unittest.TestCase):
    def test_unrounded_family_ranking_and_exact_ties(self):
        from scripts.forecasting.experiments import rank_candidates

        records = [
            {
                "candidate_id": "ridge10",
                "family": "ridge",
                "metrics": {"mae_c": 1.00000002},
                "fit_seconds": 1,
                "status": "completed",
            },
            {
                "candidate_id": "ridge1",
                "family": "ridge",
                "metrics": {"mae_c": 1.00000001},
                "fit_seconds": 99,
                "status": "completed",
            },
            {
                "candidate_id": "GB2",
                "family": "boosting",
                "metrics": {"mae_c": 2.0},
                "fit_seconds": 3,
                "status": "completed",
            },
            {
                "candidate_id": "GB1",
                "family": "boosting",
                "metrics": {"mae_c": 2.0},
                "fit_seconds": 3,
                "status": "completed",
            },
        ]
        ranked = rank_candidates(records)
        self.assertEqual(ranked["ridge"], ["ridge1", "ridge10"])
        self.assertEqual(ranked["boosting"], ["GB1", "GB2"])
        records[0]["status"] = "failed"
        with self.assertRaises(WorkflowError):
            rank_candidates(records)

    def test_prediction_keys_and_breakdowns(self):
        import pandas as pd
        from scripts.forecasting.experiments import prediction_metrics

        frame = pd.DataFrame(
            {
                "STATION": ["A", "B", "A"],
                "target_date": pd.to_datetime(
                    ["2000-01-01", "2000-01-01", "2000-06-01"]
                ),
                "target_tmax": [1.0, 2.0, 3.0],
                "TMAX": [2.0, 3.0, 4.0],
            }
        )
        keys = (
            frame[["STATION", "target_date"]]
            .sort_values(["STATION", "target_date"])
            .reset_index(drop=True)
        )
        frame = frame.sort_values(["STATION", "target_date"]).reset_index(drop=True)
        metrics, stations, seasons = prediction_metrics(frame, [2.0, 4.0, 3.0], keys)
        self.assertEqual(metrics["n"], 3)
        self.assertEqual(sum(r["n"] for r in stations), 3)
        self.assertEqual(sum(r["n"] for r in seasons), 3)
        with self.assertRaises(WorkflowError):
            prediction_metrics(frame, [2.0, 4.0, 3.0], keys.iloc[::-1])
        with self.assertRaises(WorkflowError):
            prediction_metrics(frame, [float("inf")] * 3, keys)


class RecoveryTests(unittest.TestCase):
    def test_cell_manifest_requires_artifacts_and_scientific_acceptance(self):
        from scripts.forecasting.artifacts import (
            CELL_ARTIFACTS,
            validate_cell_completion,
        )

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for name in CELL_ARTIFACTS:
                (p / name).write_text("{}")
            extra = {
                "experiment_id": "e",
                "candidate_id": "ridge1",
                "fold_id": "fold1",
                "scientific_checks": {
                    "ordered_keys": True,
                    "finite_predictions": True,
                    "training_only": True,
                },
            }
            good = publish_manifest(p, "completion.json", "cell", CELL_ARTIFACTS, extra)
            validate_cell_completion(p, "cell", "e", "ridge1", "fold1")
            for mutate in [
                lambda m: m["artifacts"].pop("predictions.parquet"),
                lambda m: m["scientific_checks"].update(training_only=False),
                lambda m: m["scientific_checks"].pop("ordered_keys"),
                lambda m: m.update(candidate_id="GB1"),
            ]:
                bad = copy.deepcopy(good)
                mutate(bad)
                atomic_json(p / "completion.json", bad)
                with self.assertRaises(WorkflowError):
                    validate_cell_completion(p, "cell", "e", "ridge1", "fold1")
            (p / "completion.json").unlink()
            atomic_json(p / "status.json", {"status": "completed"})
            from scripts.forecasting.artifacts import recover_attempt

            with self.assertRaises(WorkflowError):
                recover_attempt(p, "cell")

    def test_orphan_recovery_and_completed_marker_authority(self):
        import socket
        from scripts.forecasting.artifacts import recover_attempt

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            atomic_json(
                p / "status.json",
                {
                    "status": "running",
                    "owner": {"host": socket.gethostname(), "pid": 2**29, "created": 0},
                },
            )
            self.assertEqual(recover_attempt(p, "cell")["status"], "interrupted")
            atomic_json(p / "metrics.json", {"n": 1})
            publish_manifest(p, "completion.json", "cell", ["metrics.json"])
            atomic_json(
                p / "status.json",
                {
                    "status": "running",
                    "owner": {"host": "remote-host", "pid": 1, "created": 0},
                },
            )
            self.assertEqual(recover_attempt(p, "cell")["status"], "completed")
            atomic_json(p / "metrics.json", {"n": 2})
            with self.assertRaises(WorkflowError):
                recover_attempt(p, "cell")

    def test_foreign_or_live_attempt_is_not_reclaimed(self):
        import os, socket, psutil
        from scripts.forecasting.artifacts import recover_attempt

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for owner in [
                {"host": "remote-host", "pid": 1, "created": 0},
                {
                    "host": socket.gethostname(),
                    "pid": os.getpid(),
                    "created": psutil.Process().create_time(),
                },
            ]:
                atomic_json(p / "status.json", {"status": "running", "owner": owner})
                with self.assertRaises(WorkflowError):
                    recover_attempt(p, "cell")
