"""Subprocess contracts; fixtures are deliberately tiny and offline."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from tests.test_data import fixture, row
from scripts.forecasting.artifacts import load_config, file_hash

ROOT = Path(__file__).resolve().parents[1]


class PreparationCLITests(unittest.TestCase):
    def test_audit_only_resume_and_preservation(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            src = p / "source.csv"
            fixture(src, [row("A", "2000-01-01")])
            cfg = load_config(ROOT / "configs/model_comparison.json")
            cfg["source"]["expected_sha256"] = file_hash(src)
            cfg["resources"].update(
                min_available_memory_bytes=1, min_free_staging_bytes=1
            )
            conf = p / "config.json"
            conf.write_text(json.dumps(cfg))
            out = p / "out"
            cmd = [
                sys.executable,
                str(ROOT / "scripts/prepare_forecasts.py"),
                str(src),
                "--config",
                str(conf),
                "--output",
                str(out),
                "--audit-only",
            ]
            run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            result = json.loads(run.stdout)
            self.assertEqual(result["status"], "audit_only")
            self.assertFalse((out / "preparation_manifest.json").exists())
            audit = (out / "audit_report.json").read_bytes()
            again = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(again.returncode, 2)
            resume = subprocess.run(
                [*cmd, "--resume"], cwd=ROOT, capture_output=True, text=True
            )
            self.assertEqual(resume.returncode, 0, resume.stderr)
            self.assertEqual((out / "audit_report.json").read_bytes(), audit)
            src.write_text("wrong,header\nx,y\n")
            failed = subprocess.run(
                [*cmd, "--resume"], cwd=ROOT, capture_output=True, text=True
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual((out / "audit_report.json").read_bytes(), audit)


class ExperimentCLITests(unittest.TestCase):
    def build_fixture(self, p):

        # Create a tiny multi-station source spanning the chronological folds.
        rows = []
        for sid, offset in [("A", 0), ("B", 10)]:
            for year in [1950, 2000, 2005, 2010]:
                base = 15 + offset + (year - 1950) // 5
                rows.extend(
                    row(sid, f"{year}-01-{day:02d}", str(4 + day), str(base + day - 1))
                    for day in range(1, 9)
                )
        src = p / "source.csv"
        fixture(src, rows)
        cfg = load_config(ROOT / "configs/model_comparison.json")
        cfg["source"]["expected_sha256"] = file_hash(src)
        cfg["resources"].update(
            min_available_memory_bytes=1, min_free_staging_bytes=1, max_cell_seconds=30
        )
        cfg["reference_baseline"]["scored_rows"] = [14, 14, 14]
        cfg["reference_baseline"]["mae_c_rounded_5"] = [1.0, 1.0, 1.0]
        conf = p / "config.json"
        conf.write_text(json.dumps(cfg))
        out = p / "prepared"
        command = [
            sys.executable,
            str(ROOT / "scripts/prepare_forecasts.py"),
            str(src),
            "--config",
            str(conf),
            "--output",
            str(out),
        ]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return cfg, conf, out

    def runner(self, conf, out, experiments, stage, resume=False, start_only=False):

        # Exercise the real CLI with synthetic input and isolated output paths.
        command = [
            sys.executable,
            str(ROOT / "scripts/run_experiments.py"),
            "--input",
            str(out / "forecast_examples.parquet"),
            "--preparation-manifest",
            str(out / "preparation_manifest.json"),
            "--config",
            str(conf),
            "--output",
            str(experiments),
            "--reports-output",
            str(experiments.parent / "reports"),
            "--stage",
            stage,
        ]
        if resume:
            command.append("--resume")
        if start_only:
            return subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True)

    def test_fixture_pilot_and_missing_pilot_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            cfg, conf, out = self.build_fixture(p)
            blocked = self.runner(conf, out, p / "runs", "full")
            self.assertEqual(blocked.returncode, 4, blocked.stderr)
            pilot = self.runner(conf, out, p / "runs", "pilot", True)
            self.assertEqual(pilot.returncode, 0, pilot.stderr)
            result = json.loads(pilot.stdout)
            self.assertTrue(result["pilot_passed"])
            pilot_data = json.loads(
                (Path(result["run_directory"]) / "pilot.json").read_text()
            )
            self.assertEqual(
                set(pilot_data["candidates"]), {"persistence", "ridge10", "GB1"}
            )
            population = json.loads(
                (Path(result["run_directory"]) / "population/fold1.json").read_text()
            )
            self.assertEqual(
                population["source_target_exclusions"]["status"], "reconciled"
            )
            for section in (
                population["eligibility_accounting"]["training"],
                population["eligibility_accounting"]["evaluation"],
            ):
                self.assertEqual(
                    section["candidate_rows"],
                    section["selected_rows"]
                    + section["excluded_missing_current_tmax"]
                    + section["excluded_boundary_buffer"],
                )
            marker = next(
                Path(result["run_directory"]).glob(
                    "cells/GB1/fold1/attempts/*/completion.json"
                )
            )
            saved = marker.read_bytes()
            good = json.loads(saved)
            for mutate in [
                lambda m: m["artifacts"].pop("predictions.parquet"),
                lambda m: m["scientific_checks"].update(training_only=False),
                lambda m: m.update(candidate_id="ridge1"),
            ]:
                bad = copy.deepcopy(good)
                mutate(bad)
                marker.write_text(json.dumps(bad))
                for stage in ["summarize", "pilot"]:
                    invalid = self.runner(conf, out, p / "runs", stage, True)
                    self.assertEqual(invalid.returncode, 3, invalid.stderr)
                marker.write_bytes(saved)

    def test_direct_fixture_cells_across_all_folds(self):
        from scripts.forecasting.splits import materialize_populations
        from scripts.forecasting.models import candidates
        from scripts.forecasting.experiments import fit_cell

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            cfg, conf, out = self.build_fixture(p)
            materialize_populations(
                out / "forecast_examples.parquet", cfg, p / "population"
            )
            for fold in cfg["folds"]:
                for candidate in candidates(cfg):
                    if candidate["id"] not in cfg["pilot"]["candidates"]:
                        continue
                    attempt = p / (candidate["id"] + "_" + fold["id"])
                    attempt.mkdir()
                    fit_cell(
                        {
                            "config": cfg,
                            "fold": fold,
                            "candidate": candidate,
                            "input": str(out / "forecast_examples.parquet"),
                            "keys": str(p / "population" / (fold["id"] + ".parquet")),
                            "attempt": str(attempt),
                        }
                    )
                    metrics = json.loads((attempt / "metrics.json").read_text())
                    self.assertEqual(metrics["n"], 14)
                    self.assertTrue(
                        json.loads((attempt / "resolved_parameters.json").read_text())[
                            "recorded_before_fit"
                        ]
                    )
                    self.assertEqual(
                        metrics["raw_feature_count"],
                        1 if candidate["family"] == "persistence" else 13,
                    )
                    self.assertLess(
                        metrics["actual_training_max"], fold["first_issue_day"]
                    )
                    self.assertFalse(metrics["publication_availability_verified"])


class RecoveryCLITests(ExperimentCLITests):
    def test_full_resume_summarize_and_corrupt_artifact(self):
        from scripts.forecasting.artifacts import file_hash

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            cfg, conf, out = self.build_fixture(p)
            pilot = self.runner(conf, out, p / "runs", "pilot")
            self.assertEqual(pilot.returncode, 0, pilot.stderr)
            result = json.loads(pilot.stdout)
            run_dir = Path(result["run_directory"])
            partial = self.runner(conf, out, p / "runs", "summarize", True)
            self.assertEqual(partial.returncode, 0, partial.stderr)
            self.assertEqual(json.loads(partial.stdout)["completed_cells"], 3)
            import signal, time

            retained = {
                str(q): file_hash(q)
                for q in run_dir.glob("cells/*/*/attempts/*/completion.json")
            }
            for signum, expected_code in [(signal.SIGTERM, 143), (signal.SIGINT, 130)]:
                proc = self.runner(conf, out, p / "runs", "full", True, start_only=True)
                deadline = time.monotonic() + 20
                started = False
                while time.monotonic() < deadline and proc.poll() is None:
                    for status_path in run_dir.glob(
                        "cells/ridge1/fold1/attempts/*/status.json"
                    ):
                        status = json.loads(status_path.read_text())
                        if (
                            status.get("status") == "running"
                            and status.get("owner", {}).get("pid") == proc.pid
                        ):
                            started = True
                    if started:
                        import psutil

                        if psutil.Process(proc.pid).children():
                            time.sleep(0.15)
                            break
                        started = False
                    time.sleep(0.02)
                if not started:
                    proc.terminate()
                    stdout, stderr = proc.communicate(timeout=15)
                    self.fail("Fixture worker did not reach interrupt point: " + stderr)
                proc.send_signal(signum)
                stdout, stderr = proc.communicate(timeout=15)
                self.assertEqual(proc.returncode, expected_code, stderr)
                self.assertEqual(
                    json.loads((run_dir / "run_status.json").read_text())["status"],
                    "interrupted",
                )
                latest = max(
                    run_dir.glob("cells/ridge1/fold1/attempts/*"), key=lambda p: p.name
                )
                resource = json.loads((latest / "resources.json").read_text())
                self.assertEqual(
                    resource["termination_reason"],
                    "sigterm" if signum == signal.SIGTERM else "sigint",
                )
                self.assertGreater(resource["preflight"]["machine_memory_bytes"], 0)
                self.assertIsNotNone(resource["sampled_peak_rss_bytes"])
                self.assertFalse((latest / "completion.json").exists())
                self.assertEqual(
                    retained,
                    {
                        str(q): file_hash(q)
                        for q in run_dir.glob("cells/*/*/attempts/*/completion.json")
                    },
                )
            full = self.runner(conf, out, p / "runs", "full", True)
            self.assertEqual(full.returncode, 0, full.stderr)
            self.assertEqual(json.loads(full.stdout)["completed_cells"], 21)
            completions = list(run_dir.glob("cells/*/*/attempts/*/completion.json"))
            self.assertEqual(len(completions), 21)
            before = {str(p): file_hash(p) for p in completions}
            again = self.runner(conf, out, p / "runs", "full", True)
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertEqual(before, {str(p): file_hash(p) for p in completions})
            metrics = next(run_dir.glob("cells/ridge10/fold1/attempts/*/metrics.json"))
            metrics.write_text("{}")
            invalid = self.runner(conf, out, p / "runs", "summarize", True)
            self.assertEqual(invalid.returncode, 3, invalid.stderr)

    def test_lock_and_environment_identity_failure(self):
        import socket, psutil

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            cfg, conf, out = self.build_fixture(p)
            pilot = self.runner(conf, out, p / "runs", "pilot")
            self.assertEqual(pilot.returncode, 0, pilot.stderr)
            info = json.loads(pilot.stdout)
            run_dir = Path(info["run_directory"])
            lock = run_dir.parent / ("." + info["experiment_id"] + ".lock")
            lock.write_text(
                json.dumps(
                    {"host": "remote-host", "pid": 1, "created": 0, "token": "remote"}
                )
            )
            blocked = self.runner(conf, out, p / "runs", "pilot", True)
            self.assertEqual(blocked.returncode, 2, blocked.stderr)
            lock.unlink()
            cfg["seed"] = 152
            conf.write_text(json.dumps(cfg))
            incompatible = self.runner(conf, out, p / "runs", "pilot", True)
            self.assertEqual(incompatible.returncode, 2, incompatible.stderr)
