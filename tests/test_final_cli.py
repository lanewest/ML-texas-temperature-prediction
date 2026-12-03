"""Publication, owned execution and final CLI lifecycle regressions."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tests.test_final import config
from scripts.forecasting.artifacts import WorkflowError, atomic_json, publish_manifest


class FinalInfrastructureTests(unittest.TestCase):
    def test_required_scientific_checkpoint_cannot_be_generic(self):
        from scripts.forecasting.final_experiments import (
            validate_checkpoint,
            publish_checkpoint,
        )

        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            atomic_json(p / "payload.json", {"value": 1})
            publish_manifest(p, "completion.json", "id", ["payload.json"])
            with self.assertRaises(WorkflowError):
                validate_checkpoint(p / "completion.json", "id", ["payload.json"])
            (p / "completion.json").unlink()
            with self.assertRaises(WorkflowError):
                publish_checkpoint(
                    p, "completion.json", "id", ["payload.json"], {"status": "partial"}
                )
            publish_checkpoint(
                p, "completion.json", "id", ["payload.json"], {"status": "passed"}
            )
            validate_checkpoint(p / "completion.json", "id", ["payload.json"])
            with self.assertRaises(WorkflowError):
                validate_checkpoint(p / "completion.json", "other", ["payload.json"])
            (p / "payload.json").write_text("{}")
            with self.assertRaises(WorkflowError):
                validate_checkpoint(p / "completion.json", "id", ["payload.json"])

    def test_owned_wrapper_uses_staging_filesystem_and_limits(self):
        from scripts.forecasting import final_experiments as f

        c = config()
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            with patch.object(
                f, "supervise", return_value=(0, "", {"elapsed_seconds": 1})
            ) as run:
                f.supervised_worker(["owned"], c, p, "refit")
            self.assertEqual(
                run.call_args.kwargs["ownership_path"], p / "worker_ownership.json"
            )
            self.assertEqual(run.call_args.kwargs["staging_path"], p)
            self.assertEqual(run.call_args.args[1]["max_cell_seconds"], 5400)
            self.assertEqual(run.call_args.args[1]["workers"], 1)

    def test_foreign_conflict_preserves_diagnostics(self):
        from scripts.forecasting import final_experiments as f

        c = config()
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            atomic_json(p / "resources.json", {"previous": "retain"})
            before = (p / "resources.json").read_bytes()
            error = WorkflowError("foreign owner", 2, "lock_conflict")
            error.record = {"new": "must not write"}
            with (
                patch.object(f, "supervise", side_effect=error),
                self.assertRaises(WorkflowError),
            ):
                f.supervised_worker(["never"], c, p, "score")
            self.assertEqual((p / "resources.json").read_bytes(), before)

    def test_resource_failure_is_retained(self):
        from scripts.forecasting import final_experiments as f

        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            error = WorkflowError("disk floor", 4, "resource_limit")
            error.record = {
                "termination_reason": "preflight_disk",
                "preflight": {"free_staging_bytes": 0},
            }
            with (
                patch.object(f, "supervise", side_effect=error),
                self.assertRaises(WorkflowError),
            ):
                f.supervised_worker(["never"], config(), p, "score")
            self.assertEqual(
                json.loads((p / "resources.json").read_text()), error.record
            )


class FinalExposureTests(unittest.TestCase):
    def freeze(self):
        from scripts.forecasting.artifacts import hash_object

        c = config()
        return {
            "schema_version": 1,
            "scientific_id": "a" * 64,
            "parent_selection_id": c["accepted_selection"]["experiment_id"],
            "source_sha256": c["accepted_selection"]["source_sha256"],
            "history_identity": c["accepted_selection"]["history_identity"],
            "config": c,
        }

    def test_pending_binding_and_replay_linkage(self):
        from scripts.forecasting import final_experiments as f
        from scripts.forecasting.artifacts import hash_object

        freeze = self.freeze()
        digest = hash_object(freeze)
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            eid = f.reserve_exposure(p, freeze, "b" * 64, "primary")
            e = f.require_exposure(p, eid, digest, ["reserved"])
            self.assertIsNone(e["population_hash"])
            self.assertEqual(e["population_status"], "pending")
            with self.assertRaises(WorkflowError):
                f.append_exposure(p, eid, "running")
            pop = {"key_sha256": "c" * 64, "scored_rows": 3}
            f.bind_exposure(p, eid, pop)
            with self.assertRaises(WorkflowError):
                f.bind_exposure(p, eid, pop)
            f.append_exposure(p, eid, "running")
            with self.assertRaises(WorkflowError):
                f.append_exposure(
                    p, eid, "completed", verification={"status": "partial"}
                )
            f.append_exposure(p, eid, "completed", verification={"status": "passed"})
            before = (p / "exposures.jsonl").read_bytes()
            self.assertEqual(f.reserve_exposure(p, freeze, "b" * 64, "primary"), eid)
            self.assertEqual((p / "exposures.jsonl").read_bytes(), before)
            with self.assertRaises(WorkflowError):
                f.reserve_exposure(p, freeze, "b" * 64, "reproducibility_replay")
            replay = f.reserve_exposure(
                p, freeze, "d" * 64, "reproducibility_replay", primary_exposure_id=eid
            )
            self.assertNotEqual(replay, eid)
            self.assertEqual(f.read_exposures(p)[-1]["primary_exposure_id"], eid)

    def test_retry_preserves_attempts_and_population(self):
        from scripts.forecasting import final_experiments as f

        freeze = self.freeze()
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            eid = f.reserve_exposure(p, freeze, "b" * 64, "primary")
            pop = {"key_sha256": "c" * 64, "scored_rows": 3}
            f.bind_exposure(p, eid, pop)
            f.append_exposure(p, eid, "running")
            f.append_exposure(p, eid, "interrupted")
            self.assertEqual(f.reserve_exposure(p, freeze, "b" * 64, "primary"), eid)
            with self.assertRaises(WorkflowError):
                f.bind_exposure(p, eid, {"key_sha256": "d" * 64, "scored_rows": 3})
            f.bind_exposure(p, eid, pop)
            self.assertEqual(
                len([e for e in f.read_exposures(p) if e["state"] == "reserved"]), 2
            )
            changed = dict(freeze, source_sha256="e" * 64)
            with self.assertRaises(WorkflowError):
                f.reserve_exposure(p, changed, "b" * 64, "primary")

    def test_final_population_cannot_read_before_reservation(self):
        import pandas as pd
        from scripts.forecasting.final_splits import materialize_population

        freeze = self.freeze()
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            atomic_json(p / "final_freeze.json", freeze)
            with (
                patch.object(pd, "read_parquet") as read,
                self.assertRaises(WorkflowError),
            ):
                materialize_population(
                    {"paths": {"table": "must-not-read"}},
                    config(),
                    p,
                    p / "lineage",
                    "missing",
                )
            read.assert_not_called()

    def test_hash_chain_and_passed_gate(self):
        from scripts.forecasting import final_experiments as f

        with self.assertRaises(WorkflowError):
            f.require_passed({"status": "partial"})
        with self.assertRaises(WorkflowError):
            f.require_passed(None)
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            f.reserve_exposure(p, self.freeze(), "b" * 64, "primary")
            text = (p / "exposures.jsonl").read_text()
            (p / "exposures.jsonl").write_text(text.replace("reserved", "running"))
            with self.assertRaises(WorkflowError):
                f.read_exposures(p)


def final_fixture(directory):
    """Clearly tagged miniature source and legacy manifests; never real evidence."""
    import copy
    import numpy as np
    import pandas as pd
    from scripts.forecasting.history import history_features
    from scripts.forecasting.history_config import (
        DEFAULT_CONFIG as H,
        EXPANDED,
        COMPACT,
    )
    from scripts.forecasting.artifacts import hash_object, file_hash

    p = Path(directory)
    rows = []
    for sid, offset in [("A", 0), ("B", 5)]:
        for year in [1950, 1980, 2000, 2005, 2010, 2016, 2019, 2020, 2021, 2023, 2025]:
            for month in [1, 4, 7, 10]:
                for day, date in enumerate(
                    pd.date_range(pd.Timestamp(year, month, 1), periods=40)
                ):
                    if sid == "A" and date == pd.Timestamp("2021-01-10"):
                        continue
                    maximum = (
                        20 + offset + day / 5 + np.sin(day / 3) + (year - 1950) * 0.01
                    )
                    if sid == "B" and year == 2023 and month == 1 and day in [3, 4]:
                        maximum = np.nan
                    rows.append(
                        {
                            "STATION": sid,
                            "DATE": date,
                            "TMIN": 10 + offset + np.sin(day / 7),
                            "TMAX": maximum,
                            "LATITUDE": 31.0 + offset / 5,
                            "LONGITUDE": -96.0 + offset / 3,
                            "ELEVATION": 100.0,
                        }
                    )
    source_frame = pd.DataFrame(rows)
    source = p / "source.csv"
    source_frame.to_csv(source, index=False)
    raw_hash = file_hash(source)
    parent = p / "prepared"
    parent.mkdir()
    (parent / "audit").mkdir()
    history = p / "history"
    history.mkdir()
    hcfg = copy.deepcopy(H)
    hcfg["parent_source_sha256"] = raw_hash
    examples = pd.concat(
        [history_features(f) for _, f in source_frame.groupby("STATION", sort=True)],
        ignore_index=True,
    )
    examples.to_parquet(history / "history_examples.parquet", index=False)
    examples[["STATION", "DATE", "target_date", "target_tmax", *COMPACT]].to_parquet(
        parent / "forecast_examples.parquet", index=False
    )
    source_frame.to_parquet(parent / "audit/observations.parquet", index=False)
    lookup = {(row.STATION, row.DATE): row.TMAX for row in source_frame.itertuples()}
    elig = []
    for row in source_frame.itertuples():
        target = row.DATE + pd.Timedelta(days=1)
        exists = (row.STATION, target) in lookup
        usable = exists and np.isfinite(lookup[row.STATION, target])
        elig.append(
            {
                "target_date": target,
                "candidate_issue_rows": 1,
                "usable_target_rows": int(usable),
                "unusable_target_measurement": int(exists and not usable),
                "missing_target_observation": int(not exists),
            }
        )
    audit = pd.DataFrame(elig).groupby("target_date", as_index=False).sum()
    audit.to_parquet(parent / "audit/target_eligibility_by_date.parquet", index=False)
    audit.to_parquet(history / "target_eligibility.parquet", index=False)
    coverage = []
    for (sid, year), part in source_frame.groupby(
        ["STATION", source_frame.DATE.dt.year]
    ):
        coverage.append(
            {
                "STATION": sid,
                "year": int(year),
                "station_days": len(part),
                "valid_tmin": int(np.isfinite(part.TMIN).sum()),
                "valid_tmax": int(np.isfinite(part.TMAX).sum()),
                "missing_latitude": 0,
                "missing_longitude": 0,
                "missing_elevation": 0,
            }
        )
    pd.DataFrame(coverage).to_parquet(
        history / "station_year_coverage.parquet", index=False
    )
    timing = {
        "clock_categories": {
            "known_clock": 0,
            "end_of_day_2400": 0,
            "missing": len(source_frame) * 2,
            "malformed": 0,
        },
        "agreement": {"both_unknown": len(source_frame)},
        "publication_availability_verified": False,
    }
    source_audit = {
        "scientific_checks": {"schema_quality_selection": "passed"},
        "source_scope": {
            "units": "degrees Celsius",
            "publisher": "NOAA NCEI",
            "fixture": True,
        },
        "forecast_examples": len(examples),
        "timing": timing,
    }
    atomic_json(parent / "audit_report.json", source_audit)
    parent_id = hash_object({"fixture_parent_source": raw_hash})
    reference_id = hash_object({"fixture_reference": parent_id})
    publish_manifest(
        parent,
        "preparation_manifest.json",
        parent_id,
        [
            "forecast_examples.parquet",
            "audit/observations.parquet",
            "audit_report.json",
            "audit/target_eligibility_by_date.parquet",
        ],
        {"source_sha256": raw_hash, "fixture": True},
    )
    reference = p / "reference"
    reference.mkdir()
    (reference / "population").mkdir()
    atomic_json(reference / "population/fixture.json", {"fixture": True})
    publish_manifest(
        reference / "population", "completion.json", reference_id, ["fixture.json"]
    )
    atomic_json(
        reference / "experiment.json",
        {
            "identity": reference_id,
            "preparation_identity": parent_id,
            "prepared_sha256": file_hash(parent / "forecast_examples.parquet"),
        },
    )
    publish_manifest(
        reference,
        "completion.json",
        reference_id,
        ["experiment.json", "population/completion.json"],
    )
    atomic_json(
        history / "schema.json", {"columns": EXPANDED, "definitions": H["history"]}
    )
    atomic_json(
        history / "audit.json",
        {"timing": timing, "rows": len(examples), "fixture": True},
    )
    atomic_json(
        history / "request.json",
        {"parent_manifest": str(parent / "preparation_manifest.json")},
    )
    history_id = hash_object(
        {"fixture_history": parent_id, "definitions": H["history"]}
    )
    publish_manifest(
        history,
        "history_manifest.json",
        history_id,
        [
            "history_examples.parquet",
            "schema.json",
            "audit.json",
            "target_eligibility.parquet",
            "station_year_coverage.parquet",
        ],
        {
            "history_table": "history_examples.parquet",
            "feature_schema": "schema.json",
            "feature_audit": "audit.json",
            "target_eligibility": "target_eligibility.parquet",
            "source_sha256": raw_hash,
            "producer": {
                "parent_identity": parent_id,
                "reference_identity": reference_id,
                "provenance": {"fixture": True},
            },
        },
    )
    selection = p / "selection"
    selection.mkdir()
    reports = p / "historical_reports"
    reports.mkdir()
    selected_id = hash_object({"fixture_selection": history_id})
    atomic_json(reports / "ablation.json", {"fixture": True, "candidates": []})
    old_freeze = {
        "schema_version": 1,
        "experiment_id": selected_id,
        "history_identity": history_id,
        "source_sha256": raw_hash,
        "selected_candidate_id": "expanded_1950",
        "features": EXPANDED,
        "training_start": "1950-01-01",
        "representation": "expanded",
        "config": hcfg,
        "confirmation": H["confirmation"],
        "tuning_evidence": {
            str(reports / "ablation.json"): file_hash(reports / "ablation.json")
        },
    }
    atomic_json(selection / "frozen_selection.json", old_freeze)
    publish_manifest(
        selection,
        "freeze_completion.json",
        hash_object(old_freeze),
        ["frozen_selection.json"],
    )
    population = {
        "key_sha256": hash_object("fixture confirmation keys"),
        "scored_rows": 1,
    }
    population_hash = hash_object(population)
    events = []
    previous = None
    for i, state in enumerate(
        ["reserved", "population_bound", "running", "completed"], 1
    ):
        event = {
            "sequence": i,
            "previous_sha256": previous,
            "exposure_id": "fixture-confirmation",
            "attempt_id": "fixture",
            "state": state,
            "freeze_hash": hash_object(old_freeze),
            "source_sha256": raw_hash,
            "history_identity": history_id,
            "boundaries": H["confirmation"],
            "population_status": "pending" if state == "reserved" else "verified",
            "population_hash": None if state == "reserved" else population_hash,
        }
        event["event_sha256"] = hash_object(event)
        events.append(event)
        previous = event["event_sha256"]
    (selection / "exposures.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events)
    )
    selected = {
        "frozen_selection": old_freeze,
        "final_test_scored": False,
        "refit_through_2020": False,
        "complete_exposure_log": events,
        "confirmation": {"population": population},
        "fixture": True,
    }
    atomic_json(selection / "selected_configuration.json", selected)
    publish_manifest(
        selection,
        "confirmation_completion.json",
        selected_id,
        ["frozen_selection.json", "exposures.jsonl"],
    )
    atomic_json(
        selection / "experiment.json", {"identity": selected_id, "fixture": True}
    )
    publish_manifest(selection, "completion.json", selected_id, ["experiment.json"])
    publish_manifest(
        selection,
        "selected_completion.json",
        selected_id,
        ["selected_configuration.json", "confirmation_completion.json"],
    )
    atomic_json(
        reports / "acceptance.json",
        {"status": "passed", "experiment_id": selected_id, "fixture": True},
    )
    c = config()
    c["fixture"] = True
    c["accepted_selection"].update(
        experiment_id=selected_id, history_identity=history_id, source_sha256=raw_hash
    )
    c["resources"].update(min_available_memory_bytes=1, min_free_staging_bytes=1)
    cfg = p / "final_config.json"
    atomic_json(cfg, c)
    return {
        "source": source,
        "history_manifest": history / "history_manifest.json",
        "comparison_run": reference,
        "selection_run": selection,
        "selection_reports": reports,
        "config": cfg,
        "output": p / "final",
        "reports_output": p / "reports",
    }


class FinalPipelineTests(unittest.TestCase):
    def command(self, paths, stage, *extra):
        import subprocess, sys, os
        from scripts.forecasting.artifacts import thread_env

        # Run a final-stage CLI against the explicitly tagged synthetic experiment.
        args = [
            sys.executable,
            "-B",
            str(
                Path(__file__).resolve().parents[1] / "scripts/run_final_evaluation.py"
            ),
        ]
        for name, value in paths.items():
            args.extend(["--" + name.replace("_", "-"), str(value)])
        args.extend(["--stage", stage, *extra])
        result = subprocess.run(
            args, capture_output=True, text=True, env=thread_env(config()["resources"])
        )
        return result

    def test_fixture_primary_recovery_and_corruption(self):
        import os
        from scripts.forecasting.artifacts import (
            read_json,
            file_hash,
            run_lock,
            thread_env,
        )
        from scripts.forecasting import final_experiments as f

        with tempfile.TemporaryDirectory() as directory:
            paths = final_fixture(directory)
            result = self.command(paths, "freeze")
            self.assertEqual(result.returncode, 0, result.stderr)
            root = Path(json.loads(result.stdout)["run_directory"])
            lineage = f.lineage_directory(paths["output"], read_json(paths["config"]))
            result = self.command(paths, "score", "--resume")
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((lineage / "exposures.jsonl").exists())
            result = self.command(paths, "refit", "--resume")
            self.assertEqual(result.returncode, 0, result.stderr)
            first = json.loads(result.stdout)
            self.assertFalse(first["reused"])
            fit = f.get_fit_attempt(root, "primary")
            before = file_hash(fit / "pipeline.joblib")
            result = self.command(paths, "refit", "--resume")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(json.loads(result.stdout)["reused"])
            self.assertEqual(file_hash(fit / "pipeline.joblib"), before)
            original = f.publish_checkpoint

            def publication_crash(directory, name, *args, **kwargs):
                if Path(directory) == root and name == "score_completion.json":
                    raise OSError("isolated publication crash")
                return original(directory, name, *args, **kwargs)

            with (
                patch.dict(os.environ, thread_env(config()["resources"])),
                run_lock(lineage / "run.lock"),
                patch.object(f, "publish_checkpoint", side_effect=publication_crash),
                self.assertRaises(OSError),
            ):
                f.execute_score(root)
            events = f.read_exposures(lineage)
            self.assertEqual(events[-1]["state"], "completed")
            self.assertFalse((root / "score_completion.json").exists())
            attempts = list((root / "score/attempts").glob("*"))
            self.assertEqual(len(attempts), 1)
            predicted_hash = file_hash(attempts[0] / "predictions.parquet")
            result = self.command(paths, "score", "--resume")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(json.loads(result.stdout)["reused"])
            self.assertEqual(
                file_hash(attempts[0] / "predictions.parquet"), predicted_hash
            )
            self.assertEqual(len(f.read_exposures(lineage)), 4)
            self.assertEqual(len(list((root / "score/attempts").glob("*"))), 1)
            metrics = read_json(attempts[0] / "metrics.json")
            self.assertEqual(sum(x["n"] for x in metrics["years"]), metrics["n"])
            self.assertEqual(sum(x["n"] for x in metrics["seasons"]), metrics["n"])
            bad = read_json(attempts[0] / "metrics.json")
            bad["overall"]["methods"]["selected"]["rmse_c"] += 1
            atomic_json(attempts[0] / "metrics.json", bad)
            result = self.command(paths, "score", "--resume")
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(len(f.read_exposures(lineage)), 4)


class FinalSummaryTests(unittest.TestCase):
    command = FinalPipelineTests.command

    def test_saved_summary_resume_changed_reporter_and_corruption(self):
        from scripts.forecasting.artifacts import read_json, file_hash
        from scripts.forecasting import final_experiments as f

        with tempfile.TemporaryDirectory() as directory:
            paths = final_fixture(directory)
            for stage in ["freeze", "refit", "score"]:
                result = self.command(
                    paths, stage, *(["--resume"] if stage != "freeze" else [])
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                root = Path(json.loads(result.stdout)["run_directory"])
            lineage = f.lineage_directory(paths["output"], read_json(paths["config"]))
            fit = f.get_fit_attempt(root, "primary")
            score = f.get_score_attempt(root)
            originals = {
                str(p): file_hash(p)
                for p in [
                    fit / "pipeline.joblib",
                    score / "predictions.parquet",
                    lineage / "exposures.jsonl",
                ]
            }
            result = self.command(paths, "summarize", "--resume")
            self.assertEqual(result.returncode, 0, result.stderr)
            report = Path(json.loads(result.stdout)["report_directory"])
            self.assertEqual(
                read_json(report / "bootstrap.json")["completed_replicates"], 2000
            )
            result = self.command(paths, "summarize", "--resume")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(json.loads(result.stdout)["reused"])
            changed = read_json(paths["config"])
            changed["reporting"]["figure_dpi"] = 180
            atomic_json(paths["config"], changed)
            result = self.command(paths, "summarize", "--resume")
            self.assertNotEqual(result.returncode, 0)
            fresh = dict(paths, reports_output=Path(directory) / "fresh_reports")
            result = self.command(fresh, "summarize", "--resume")
            self.assertEqual(result.returncode, 0, result.stderr)
            new_report = Path(json.loads(result.stdout)["report_directory"])
            self.assertEqual(
                read_json(report / "metrics.json"),
                read_json(new_report / "metrics.json"),
            )
            self.assertEqual(originals, {name: file_hash(name) for name in originals})
            corrupted = read_json(new_report / "bootstrap.json")
            corrupted["valid_replicates"]["selected_mae_c"] -= 1
            atomic_json(new_report / "bootstrap.json", corrupted)
            result = self.command(fresh, "summarize", "--resume")
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(originals, {name: file_hash(name) for name in originals})


class FinalReproductionTests(unittest.TestCase):
    command = FinalPipelineTests.command

    def test_prediction_tolerance_and_display_precision(self):
        import pandas as pd
        from tests.test_final_statistics import predictions, thresholds
        from scripts.forecasting.final_statistics import (
            compare_reproduction,
            paired_summary,
        )

        original = predictions()
        replay = original.copy()
        replay["selected_prediction"] += 1e-10
        replay["selected_signed_error"] = (
            replay["selected_prediction"] - replay["target_tmax"]
        )
        c = config()
        a = paired_summary(original, c, thresholds=thresholds())
        b = paired_summary(replay, c, thresholds=thresholds())
        compare_reproduction(original, replay, c, a, b)
        precise = json.loads(json.dumps(c))
        precise["reporting"]["temperature_and_error_decimals"] = 11
        with self.assertRaises(WorkflowError):
            compare_reproduction(original, replay, precise, a, b)
        wrong = replay.copy()
        wrong.loc[0, "selected_prediction"] += 1.0
        with self.assertRaises(WorkflowError):
            compare_reproduction(original, wrong, c, a, b)
        wrong = replay.copy()
        wrong.loc[0, "STATION"] = "OTHER"
        with self.assertRaises(WorkflowError):
            compare_reproduction(original, wrong, c, a, b)

    def test_single_clean_replay_and_full_verify(self):
        from scripts.forecasting.artifacts import read_json, file_hash
        from scripts.forecasting import final_experiments as f

        with tempfile.TemporaryDirectory() as directory:
            paths = final_fixture(directory)
            for stage in ["freeze", "refit", "score", "summarize", "replay", "verify"]:
                result = self.command(
                    paths, stage, *(["--resume"] if stage != "freeze" else [])
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                root = Path(json.loads(result.stdout)["run_directory"])
            lineage = f.lineage_directory(paths["output"], read_json(paths["config"]))
            events = f.read_exposures(lineage)
            self.assertEqual(len(events), 8)
            self.assertEqual(
                {e["kind"] for e in events}, {"primary", "reproducibility_replay"}
            )
            record = read_json(root / "reproduction.json")
            self.assertEqual(record["status"], "passed")
            self.assertTrue(record["clean_refit"])
            self.assertFalse(record["primary_replaced"])
            primary = f.get_score_attempt(root)
            before = file_hash(primary / "predictions.parquet")
            result = self.command(paths, "replay", "--resume")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(json.loads(result.stdout)["reused"])
            self.assertEqual(len(f.read_exposures(lineage)), 8)
            self.assertEqual(file_hash(primary / "predictions.parquet"), before)
            self.assertEqual(len(list((root / "replay/refit/attempts").glob("*"))), 1)
