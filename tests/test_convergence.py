"""Portable audit context and retry disposition regressions."""

import json, shutil, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from tests.test_cli import ExperimentCLITests
from scripts.forecasting.artifacts import (
    atomic_json,
    publish_manifest,
    hash_object,
    CELL_ARTIFACTS,
)
from scripts.forecasting.experiments import collect_cells


class ConvergenceTests(unittest.TestCase):
    def test_relocated_table_preserves_manifest_bound_audit(self):
        helper = ExperimentCLITests()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            cfg, conf, out = helper.build_fixture(p)
            first = helper.runner(conf, out, p / "original", "pilot")
            self.assertEqual(first.returncode, 0, first.stderr)
            original = Path(json.loads(first.stdout)["run_directory"])
            moved = p / "moved"
            moved.mkdir()
            shutil.copyfile(
                out / "forecast_examples.parquet", moved / "forecast_examples.parquet"
            )
            import subprocess, sys

            cmd = [
                sys.executable,
                "scripts/run_experiments.py",
                "--input",
                str(moved / "forecast_examples.parquet"),
                "--preparation-manifest",
                str(out / "preparation_manifest.json"),
                "--config",
                str(conf),
                "--output",
                str(p / "relocated"),
                "--stage",
                "pilot",
            ]
            second = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(second.returncode, 0, second.stderr)
            relocated = Path(json.loads(second.stdout)["run_directory"])
            self.assertEqual(original.name, relocated.name)
            for fold in cfg["folds"]:
                self.assertEqual(
                    json.loads(
                        (original / "population" / (fold["id"] + ".json")).read_text()
                    ),
                    json.loads(
                        (relocated / "population" / (fold["id"] + ".json")).read_text()
                    ),
                )

    def test_retry_current_state_does_not_inherit_failure(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            atomic_json(
                root / "population/fold1.json", {"key_sha256": "keys", "scored_rows": 1}
            )
            parent = root / "cells/GB1/fold1/attempts"
            failed = parent / "0001"
            success = parent / "0002"
            atomic_json(
                failed / "status.json",
                {
                    "status": "failed",
                    "error": "memory",
                    "resources": {"termination_reason": "preflight_memory"},
                },
            )
            success.mkdir(parents=True)
            for name in CELL_ARTIFACTS:
                atomic_json(success / name, {})
            atomic_json(
                success / "metrics.json",
                {
                    "candidate_id": "GB1",
                    "fold_id": "fold1",
                    "key_sha256": "keys",
                    "n": 1,
                },
            )
            atomic_json(
                success / "resources.json",
                {"termination_reason": None, "returncode": 0},
            )
            atomic_json(success / "status.json", {"status": "completed"})
            identity = hash_object(
                {"experiment_id": "e", "candidate_id": "GB1", "fold_id": "fold1"}
            )
            publish_manifest(
                success,
                "completion.json",
                identity,
                CELL_ARTIFACTS,
                {
                    "experiment_id": "e",
                    "candidate_id": "GB1",
                    "fold_id": "fold1",
                    "scientific_checks": dict(
                        ordered_keys=True, finite_predictions=True, training_only=True
                    ),
                },
            )
            with patch(
                "scripts.forecasting.models.candidates", return_value=[{"id": "GB1"}]
            ):
                records, states = collect_cells(root, "e", {"folds": [{"id": "fold1"}]})
            self.assertNotIn("error", states[0])
            self.assertEqual(states[0]["resources"], records[0]["resources"])
            self.assertEqual(states[0]["attempt"], str(success))
            self.assertTrue((failed / "status.json").exists())
