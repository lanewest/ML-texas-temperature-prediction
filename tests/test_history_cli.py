"""Feature002 identity/resource fixtures; real confirmation is never accessed."""

import copy, tempfile, unittest, sys, json
from pathlib import Path
from scripts.forecasting.artifacts import (
    atomic_json,
    hash_object,
    publish_manifest,
    validate_manifest,
    WorkflowError,
    run_lock,
    supervise,
    ResourceFailure,
)
from scripts.forecasting.history_config import load_history_config

ROOT = Path(__file__).resolve().parents[1]


class HistoryInfrastructureTests(unittest.TestCase):
    def test_publication_identity_and_owned_resources(self):
        cfg = load_history_config(ROOT / "configs/history_experiments.json")
        r = copy.deepcopy(cfg["resources"])
        r.update(
            min_available_memory_bytes=1,
            min_free_staging_bytes=1,
            max_cell_seconds=0.05,
            rss_sample_seconds=0.01,
        )
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            atomic_json(root / "value.json", {"n": 1})
            publish_manifest(root, "completion.json", "a", ["value.json"])
            with self.assertRaises(WorkflowError):
                validate_manifest(root / "completion.json", "b")
            atomic_json(root / "value.json", {"n": 2})
            with self.assertRaises(WorkflowError):
                validate_manifest(root / "completion.json", "a")
            with run_lock(root / "lock"):
                with self.assertRaises(WorkflowError):
                    with run_lock(root / "lock"):
                        pass
            with self.assertRaises(ResourceFailure) as caught:
                supervise([sys.executable, "-c", "import time;time.sleep(2)"], r, cwd=d)
            self.assertIsNotNone(caught.exception.record["preflight"])
            self.assertEqual(
                caught.exception.record["termination_reason"], "time_limit"
            )


class PreparationEntryTests(unittest.TestCase):
    def test_help_and_argument_errors(self):
        import subprocess

        p = subprocess.run(
            [sys.executable, str(ROOT / "scripts/prepare_history.py"), "--help"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        p = subprocess.run(
            [sys.executable, str(ROOT / "scripts/prepare_history.py")],
            capture_output=True,
            text=True,
        )
        self.assertEqual(p.returncode, 2)


def history_fixture(p, test):
    import subprocess
    from tests import test_cli
    from scripts.forecasting.splits import materialize_populations
    from scripts.forecasting.artifacts import read_json, file_hash
    from tests.test_data import fixture, row
    import pandas as pd
    from scripts.forecasting.artifacts import load_config

    rows = []
    for sid, offset in [("A", 0), ("B", 10)]:
        for year in [1950, 1980, 2000, 2005, 2010, 2016, 2021]:
            for day in range(40):
                date = (pd.Timestamp(year, 1, 1) + pd.Timedelta(days=day)).strftime(
                    "%Y-%m-%d"
                )
                rows.append(
                    row(
                        sid,
                        date,
                        str(4 + day),
                        str(20 + offset + day + (year - 1950) // 5),
                    )
                )
    source = p / "source.csv"
    fixture(source, rows)
    oldcfg = load_config(ROOT / "configs/model_comparison.json")
    oldcfg["source"]["expected_sha256"] = file_hash(source)
    oldcfg["resources"].update(min_available_memory_bytes=1, min_free_staging_bytes=1)
    oldcfg["reference_baseline"]["scored_rows"] = [78] * 3
    oldcfg["reference_baseline"]["mae_c_rounded_5"] = [1.0] * 3
    conf = p / "config.json"
    atomic_json(conf, oldcfg)
    prepared = p / "prepared"
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/prepare_forecasts.py"),
            str(source),
            "--config",
            str(conf),
            "--output",
            str(prepared),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    test.assertEqual(run.returncode, 0, run.stderr)

    # Build accepted miniature history inputs for real CLI recovery tests.
    reference = p / "reference"
    reference.mkdir()
    pops = materialize_populations(
        prepared / "forecast_examples.parquet", oldcfg, reference / "population"
    )
    files = [q.name for q in (reference / "population").iterdir()]
    publish_manifest(
        reference / "population", "completion.json", "fixture-reference", files
    )
    parent = read_json(prepared / "preparation_manifest.json")
    atomic_json(
        reference / "experiment.json",
        {
            "identity": "fixture-reference",
            "preparation_identity": parent["identity"],
            "prepared_sha256": parent["artifacts"]["forecast_examples.parquet"],
        },
    )
    publish_manifest(
        reference,
        "completion.json",
        "fixture-reference",
        ["experiment.json", "population/completion.json"],
    )
    cfg = load_history_config(ROOT / "configs/history_experiments.json")
    cfg["parent_source_sha256"] = oldcfg["source"]["expected_sha256"]
    cfg["resources"].update(min_available_memory_bytes=1, min_free_staging_bytes=1)
    config = p / "history_config.json"
    atomic_json(config, cfg)
    output = p / "history"
    cmd = [
        sys.executable,
        str(ROOT / "scripts/prepare_history.py"),
        "--preparation-manifest",
        str(prepared / "preparation_manifest.json"),
        "--reference-run",
        str(reference),
        "--config",
        str(config),
        "--output",
        str(output),
    ]
    run = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    test.assertEqual(run.returncode, 0, run.stderr)
    return cfg, config, prepared, reference, output, cmd


class HistoryPipelineTests(unittest.TestCase):
    def test_prepare_resume_and_three_fold_compact_expanded(self):
        import subprocess
        import pandas as pd, numpy as np
        from scripts.forecasting.history_splits import (
            materialize_history_populations,
            history_paths,
        )
        from scripts.forecasting.history_experiments import fit_history_cell
        from scripts.forecasting.artifacts import read_json, file_hash

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            cfg, config, prepared, reference, history, cmd = history_fixture(p, self)
            before = file_hash(prepared / "preparation_manifest.json")
            reused = subprocess.run([*cmd, "--resume"], capture_output=True, text=True)
            self.assertEqual(reused.returncode, 0, reused.stderr)
            self.assertTrue(json.loads(reused.stdout)["reused"])
            occupied = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(occupied.returncode, 2)
            populations = materialize_history_populations(
                history / "history_manifest.json",
                reference,
                cfg,
                p / "pop",
                histories=["1950-01-01"],
            )
            _, paths = history_paths(history / "history_manifest.json")
            for pop in populations:
                for representation in ["compact", "expanded"]:
                    attempt = p / (representation + pop["fold"]["id"])
                    attempt.mkdir()
                    fit_history_cell(
                        {
                            "config": cfg,
                            "fold": pop["fold"],
                            "representation": representation,
                            "candidate_id": representation + "_1950",
                            "table": str(paths["history_table"]),
                            "keys": str(
                                p / "pop" / (pop["fold"]["id"] + "_1950.parquet")
                            ),
                            "attempt": str(attempt),
                        }
                    )
                    metrics = read_json(attempt / "metrics.json")
                    pred = pd.read_parquet(attempt / "predictions.parquet")
                    self.assertEqual(metrics["n"], 78)
                    self.assertEqual(metrics["key_sha256"], pop["key_sha256"])
                    self.assertLess(
                        metrics["actual_training_max"], pop["fold"]["first_issue_day"]
                    )
                    self.assertAlmostEqual(
                        metrics["mae_c"],
                        float(np.abs(pred.prediction - pred.target_tmax).mean()),
                    )
                    self.assertEqual(
                        metrics["raw_feature_count"],
                        13 if representation == "compact" else 88,
                    )
            self.assertEqual(file_hash(prepared / "preparation_manifest.json"), before)


class HistoryRunnerTests(unittest.TestCase):
    def runner(self, config, history, reference, output, stage, resume=False):
        import subprocess

        # Invoke the history CLI so integration tests cover argument routing too.
        cmd = [
            sys.executable,
            str(ROOT / "scripts/run_history_experiments.py"),
            "--config",
            str(config),
            "--history-manifest",
            str(history / "history_manifest.json"),
            "--reference-run",
            str(reference),
            "--output",
            str(output),
            "--reports-output",
            str(output.parent / "reports"),
            "--stage",
            stage,
        ]
        if resume:
            cmd.append("--resume")
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)

    def test_matrix_and_ranking(self):
        from scripts.forecasting.history_experiments import (
            matrix,
            pilot_cells,
            rank_completed,
        )

        cfg = load_history_config(ROOT / "configs/history_experiments.json")
        cells = matrix(cfg)
        self.assertEqual(len(cells), 33)
        self.assertEqual(len(pilot_cells(cfg)), 9)
        self.assertEqual(len({(c["candidate_id"], c["fold"]["id"]) for c in cells}), 33)
        records = [
            {
                "candidate_id": "b",
                "status": "completed",
                "metrics": {"mae_c": 1.0},
                "fit_seconds": 2.0,
            },
            {
                "candidate_id": "a",
                "status": "completed",
                "metrics": {"mae_c": 1.0},
                "fit_seconds": 2.0,
            },
            {
                "candidate_id": "c",
                "status": "partial",
                "metrics": {"mae_c": 0.0},
                "fit_seconds": 0.0,
            },
        ]
        self.assertEqual(rank_completed(records), ["a", "b"])

    def test_full_matrix_resume_and_corruption(self):
        from scripts.forecasting.artifacts import read_json, file_hash

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            cfg, config, _, reference, history, _ = history_fixture(p, self)
            blocked = self.runner(config, history, reference, p / "runs", "full")
            self.assertEqual(blocked.returncode, 4, blocked.stderr)
            pilot = self.runner(config, history, reference, p / "runs", "pilot", True)
            self.assertEqual(pilot.returncode, 0, pilot.stderr)
            info = json.loads(pilot.stdout)
            run = Path(info["run_directory"])
            self.assertEqual(read_json(run / "pilot.json")["measured_cells"], 9)
            import subprocess, signal, time, psutil

            retained = {
                str(q): file_hash(q)
                for q in run.glob("cells/*/*/attempts/*/completion.json")
            }
            for signum, exit_code in [(signal.SIGINT, 130), (signal.SIGTERM, 143)]:
                cmd = [
                    sys.executable,
                    str(ROOT / "scripts/run_history_experiments.py"),
                    "--config",
                    str(config),
                    "--history-manifest",
                    str(history / "history_manifest.json"),
                    "--reference-run",
                    str(reference),
                    "--output",
                    str(p / "runs"),
                    "--stage",
                    "full",
                    "--resume",
                ]
                proc = subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                deadline = time.monotonic() + 20
                started = False
                while proc.poll() is None and time.monotonic() < deadline:
                    if (
                        any(
                            read_json(q).get("status") == "running"
                            and read_json(q).get("owner", {}).get("pid") == proc.pid
                            for q in run.glob("cells/*/*/attempts/*/status.json")
                        )
                        and psutil.Process(proc.pid).children()
                    ):
                        started = True
                        break
                    time.sleep(0.02)
                self.assertTrue(started)
                proc.send_signal(signum)
                stdout, stderr = proc.communicate(timeout=15)
                self.assertEqual(proc.returncode, exit_code, stderr)
                self.assertEqual(
                    read_json(run / "run_status.json")["status"], "interrupted"
                )
                self.assertEqual(
                    retained,
                    {
                        str(q): file_hash(q)
                        for q in run.glob("cells/*/*/attempts/*/completion.json")
                    },
                )
                interrupted = [
                    q
                    for q in run.glob("cells/*/*/attempts/*")
                    if read_json(q / "status.json")["status"] == "interrupted"
                ]
                self.assertTrue(interrupted)
                self.assertTrue(
                    all((q / "resources.json").exists() for q in interrupted)
                )
            full = self.runner(config, history, reference, p / "runs", "full", True)
            self.assertEqual(full.returncode, 0, full.stderr)
            self.assertEqual(json.loads(full.stdout)["completed_cells"], 33)
            markers = list(run.glob("cells/*/*/attempts/*/completion.json"))
            before = {str(q): file_hash(q) for q in markers}
            again = self.runner(config, history, reference, p / "runs", "full", True)
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertEqual(before, {str(q): file_hash(q) for q in markers})
            ablation = read_json(
                p / "reports" / info["experiment_id"] / "ablation.json"
            )
            self.assertEqual(len(ablation["ranking"]), 10)
            self.assertTrue(
                all(
                    r["eligible_for_selection"]
                    for r in ablation["candidates"]
                    if r["candidate_id"] != "persistence"
                )
            )
            import os

            if os.environ.get("HISTORY_FIXTURE_RECEIPT"):
                atomic_json(
                    Path(os.environ["HISTORY_FIXTURE_RECEIPT"]),
                    {
                        "fixture_only": True,
                        "ablation": ablation,
                        "interruptions_tested": ["SIGINT", "SIGTERM"],
                        "immutable_resume_verified": True,
                        "tests_passed_before_deliberate_corruption": True,
                    },
                )
            saved_root = {str(q): file_hash(q) for q in run.rglob("*") if q.is_file()}
            summary = self.runner(
                config, history, reference, p / "runs", "summarize", True
            )
            self.assertEqual(summary.returncode, 0, summary.stderr)
            self.assertEqual(
                saved_root,
                {str(q): file_hash(q) for q in run.rglob("*") if q.is_file()},
            )
            metric = (
                next(run.glob("cells/*/*/attempts/*/completion.json")).parent
                / "metrics.json"
            )
            metric.write_text("{}")
            bad = self.runner(config, history, reference, p / "runs", "summarize", True)
            self.assertEqual(bad.returncode, 3, bad.stderr)


class ExposureTests(unittest.TestCase):
    def test_journal_order_and_retry(self):
        from scripts.forecasting.history_experiments import (
            reserve_exposure,
            bind_exposure,
            append_exposure,
            require_bound_exposure,
            read_exposures,
        )

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            freeze = {
                "experiment_id": "e",
                "source_sha256": "s",
                "history_identity": "h",
                "confirmation": {"evaluation_end": "2020-12-31"},
            }
            atomic_json(p / "frozen_selection.json", freeze)
            eid = reserve_exposure(p, freeze)
            journal = read_exposures(p)
            self.assertEqual(journal[0]["state"], "reserved")
            self.assertIsNone(journal[0]["population_hash"])
            self.assertEqual(journal[0]["population_status"], "pending")
            with self.assertRaises(WorkflowError):
                require_bound_exposure(p, eid, hash_object(freeze))
            with self.assertRaises(WorkflowError):
                append_exposure(p, eid, "running")
            bind_exposure(p, eid, {"key_sha256": "abc", "scored_rows": 7})
            require_bound_exposure(p, eid, hash_object(freeze))
            append_exposure(p, eid, "running")
            append_exposure(p, eid, "interrupted")
            self.assertEqual(reserve_exposure(p, freeze), eid)
            self.assertEqual(len(read_exposures(p)), 5)
            changed = {**freeze, "history_identity": "other"}
            atomic_json(p / "frozen_selection.json", changed)
            with self.assertRaises(WorkflowError):
                reserve_exposure(p, changed)

    def test_confirmation_after_freeze_and_idempotent_resume(self):
        from scripts.forecasting.artifacts import read_json, file_hash

        helper = HistoryRunnerTests()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            cfg, config, _, reference, history, _ = history_fixture(p, self)
            early = helper.runner(config, history, reference, p / "runs", "confirm")
            self.assertEqual(early.returncode, 3, early.stderr)
            run = next((p / "runs").iterdir())
            self.assertFalse((run / "exposures.jsonl").exists())
            for stage in ["pilot", "full", "freeze", "confirm"]:
                result = helper.runner(
                    config, history, reference, p / "runs", stage, True
                )
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                read_json(p / "reports" / run.name / "acceptance.json")["status"],
                "passed",
            )
            exposures = (run / "exposures.jsonl").read_bytes()
            confirmation = list(
                run.glob("cells/*/confirmation/attempts/*/completion.json")
            )
            self.assertEqual(len(confirmation), 2)
            report = read_json(p / "reports" / run.name / "confirmation.json")
            self.assertFalse(report["final_test_scored"])
            self.assertEqual(
                report["population"]["fold"]["evaluation_end"], "2020-12-31"
            )
            hashes = {str(q): file_hash(q) for q in confirmation}
            again = helper.runner(
                config, history, reference, p / "runs", "confirm", True
            )
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertEqual((run / "exposures.jsonl").read_bytes(), exposures)
            self.assertEqual(hashes, {str(q): file_hash(q) for q in confirmation})


class OwnedWorkerRecoveryTests(unittest.TestCase):
    def test_live_orphan_blocks_retry_and_reused_pid_is_not_killed(self):
        import socket
        from unittest.mock import patch, MagicMock
        from scripts.forecasting import artifacts as a

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            dead = 987650
            worker = 987651
            atomic_json(
                p / "status.json",
                {
                    "status": "running",
                    "owner": {
                        "host": socket.gethostname(),
                        "pid": dead,
                        "created": 1.0,
                    },
                },
            )
            atomic_json(
                p / "worker_ownership.json",
                {
                    "schema_version": 1,
                    "phase": "released",
                    "supervisor": {
                        "host": socket.gethostname(),
                        "pid": dead,
                        "created": 1.0,
                    },
                    "worker": {
                        "host": socket.gethostname(),
                        "pid": worker,
                        "created": 2.0,
                    },
                    "process_group": worker,
                },
            )

            def proc(pid):
                if pid == dead:
                    raise a.psutil.NoSuchProcess(pid)
                return MagicMock(
                    create_time=lambda: 2.0, status=lambda: a.psutil.STATUS_RUNNING
                )

            with (
                patch.object(a.psutil, "Process", side_effect=proc),
                patch.object(a, "owned_group_alive", return_value=True),
                self.assertRaises(WorkflowError),
            ):
                a.recover_attempt(p, "x")
            with (
                patch.object(
                    a.psutil,
                    "Process",
                    side_effect=lambda pid: MagicMock(
                        create_time=lambda: 3.0, status=lambda: a.psutil.STATUS_RUNNING
                    ),
                ),
                patch.object(a, "owned_group_alive", return_value=False),
                patch.object(a.os, "killpg") as kill,
            ):
                self.assertEqual(a.recover_attempt(p, "x")["status"], "interrupted")
                kill.assert_not_called()

    def test_killed_supervisor_leaves_registered_worker_protected(self):
        import subprocess, time, os, signal, psutil
        from scripts.forecasting.artifacts import recover_attempt, read_json

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            script = """import sys,time
from pathlib import Path
from scripts.forecasting.artifacts import atomic_json,process_identity,load_config
from scripts.forecasting.history_experiments import supervised_history_worker
p=Path(sys.argv[1]);c=load_config('configs/model_comparison.json');c['resources'].update(min_available_memory_bytes=1,min_free_staging_bytes=1)
atomic_json(p/'status.json',{'status':'running','owner':process_identity()})
supervised_history_worker([sys.executable,'-c','import pathlib,sys,time;pathlib.Path(sys.argv[1]).write_text("ready");time.sleep(30)',str(p/'scientific_started')],c,p)
"""
            parent = subprocess.Popen(
                [sys.executable, "-c", script, str(p)],
                cwd=ROOT,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            owner = None
            try:
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline and parent.poll() is None:
                    q = p / "worker_ownership.json"
                    if q.exists():
                        candidate = read_json(q)
                        if candidate.get("phase") == "released":
                            owner = candidate
                            if (p / "scientific_started").exists():
                                break
                    time.sleep(0.02)
                self.assertIsNotNone(owner)
                self.assertTrue((p / "scientific_started").exists())
                parent.kill()
                parent.communicate(timeout=10)
                partial = read_json(p / "resources.partial.json")
                self.assertGreater(partial["preflight"]["machine_memory_bytes"], 0)
                self.assertEqual(partial["status"], "running")
                with self.assertRaises(WorkflowError):
                    recover_attempt(p, "x")
            finally:
                if parent.poll() is None:
                    parent.terminate()
                    parent.communicate(timeout=10)
                if owner:
                    try:
                        worker = psutil.Process(owner["worker"]["pid"])
                        if worker.create_time() == owner["worker"]["created"]:
                            os.killpg(owner["process_group"], signal.SIGTERM)
                    except (psutil.NoSuchProcess, ProcessLookupError):
                        pass
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                try:
                    state = recover_attempt(p, "x")
                    break
                except WorkflowError:
                    time.sleep(0.02)
            else:
                self.fail("Stopped owned worker still blocks recovery")
            self.assertEqual(state["status"], "interrupted")


class ConfirmationPublicationTests(unittest.TestCase):
    def test_partial_verifier_cannot_reuse_completed_markers(self):
        from unittest.mock import patch
        from scripts.forecasting import history_experiments as h

        freeze = {"id": "f"}
        with (
            patch.object(h, "validate_freeze", return_value=freeze),
            patch.object(Path, "exists", return_value=True),
            patch.object(h, "validate_manifest"),
            patch.object(
                h, "verify_saved_evidence", return_value={"status": "partial"}
            ),
            self.assertRaises(WorkflowError),
        ):
            h.freeze_or_confirm("confirm", Path("/fixture"), "e", {}, {}, "/reports")

    def test_failed_verification_and_interrupted_publication_repair_without_fits(self):
        from unittest.mock import patch
        from scripts.forecasting import history_experiments as h
        from scripts.forecasting.history_splits import history_paths
        from scripts.forecasting.artifacts import read_json, file_hash

        helper = HistoryRunnerTests()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            cfg, config, _, reference, history, _ = history_fixture(p, self)
            for stage in ["pilot", "full", "freeze"]:
                result = helper.runner(
                    config, history, reference, p / "runs", stage, stage != "pilot"
                )
                self.assertEqual(result.returncode, 0, result.stderr)
            root = next((p / "runs").iterdir())
            _, paths = history_paths(history / "history_manifest.json")
            for failure in ["partial", "exception"]:
                with (
                    patch.object(
                        h,
                        "verify_saved_evidence",
                        return_value=(
                            {"status": "partial"} if failure == "partial" else None
                        ),
                        side_effect=(
                            WorkflowError("injected verification failure")
                            if failure == "exception"
                            else None
                        ),
                    ),
                    self.assertRaises(WorkflowError),
                ):
                    h.freeze_or_confirm(
                        "confirm", root, root.name, cfg, paths, p / "reports"
                    )
                self.assertFalse((root / "confirmation_completion.json").exists())
                self.assertFalse((root / "selected_completion.json").exists())
                self.assertFalse((root / "selected_configuration.json").exists())
            completed = list(
                root.glob("cells/*/confirmation/attempts/*/completion.json")
            )
            self.assertEqual(len(completed), 2)
            hashes = {str(q): file_hash(q) for q in completed}
            original_publish = h.publish_manifest

            def broken(directory, name, *args, **kwargs):
                if name == "selected_completion.json":
                    raise OSError("injected publication failure")
                return original_publish(directory, name, *args, **kwargs)

            with (
                patch.object(h, "publish_manifest", side_effect=broken),
                self.assertRaises(OSError),
            ):
                h.freeze_or_confirm(
                    "confirm", root, root.name, cfg, paths, p / "reports"
                )
            journal = (root / "exposures.jsonl").read_bytes()
            self.assertEqual(h.read_exposures(root)[-1]["state"], "completed")
            with patch.object(
                h,
                "execute_cell",
                side_effect=AssertionError("must not fit during repair"),
            ):
                h.freeze_or_confirm(
                    "confirm", root, root.name, cfg, paths, p / "reports"
                )
                h.freeze_or_confirm(
                    "confirm", root, root.name, cfg, paths, p / "reports"
                )
            self.assertEqual(hashes, {str(q): file_hash(q) for q in completed})
            self.assertEqual(journal, (root / "exposures.jsonl").read_bytes())
            self.assertEqual(
                read_json(p / "reports" / root.name / "acceptance.json")["status"],
                "passed",
            )


class StagingFilesystemTests(unittest.TestCase):
    def test_output_disk_floor_blocks_before_worker(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from scripts.forecasting import artifacts as a, history_experiments as h

        cfg = load_history_config(ROOT / "configs/history_experiments.json")
        cfg["resources"].update(min_available_memory_bytes=1, min_free_staging_bytes=10)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            repo = p / "repo"
            repo.mkdir()
            stage = p / "other-volume"
            stage.mkdir()

            def disk(path):
                return SimpleNamespace(
                    free=1 if Path(path).resolve() == stage.resolve() else 10**12
                )

            with (
                patch.object(a.psutil, "disk_usage", side_effect=disk),
                patch.object(
                    a.subprocess,
                    "Popen",
                    side_effect=AssertionError(
                        "Worker must not launch before staging preflight"
                    ),
                ) as launch,
                self.assertRaises(WorkflowError) as failure,
            ):
                h.supervised_history_worker(["fixture"], cfg, stage, cwd=repo)
            launch.assert_not_called()
            self.assertEqual(failure.exception.code, 4)
            record = __import__("json").loads((stage / "resources.json").read_text())
            self.assertEqual(
                record["preflight"]["checked_staging_path"], str(stage.resolve())
            )
            self.assertEqual(record["preflight"]["free_staging_bytes"], 1)

    def test_full_repository_disk_does_not_replace_staging_measurement(self):
        from unittest.mock import patch, MagicMock
        from types import SimpleNamespace
        from scripts.forecasting import artifacts as a

        cfg = load_history_config(ROOT / "configs/history_experiments.json")[
            "resources"
        ]
        cfg.update(min_available_memory_bytes=1, min_free_staging_bytes=10)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            repo = p / "repo"
            repo.mkdir()
            stage = p / "other-volume"
            stage.mkdir()
            child = MagicMock()
            child.poll.return_value = 0
            child.communicate.return_value = ("", None)
            child.returncode = 0
            with (
                patch.object(
                    a.psutil,
                    "disk_usage",
                    side_effect=lambda path: SimpleNamespace(
                        free=10**12 if Path(path).resolve() == stage.resolve() else 1
                    ),
                ),
                patch.object(a.subprocess, "Popen", return_value=child),
            ):
                code, _, record = a.supervise(
                    ["fixture"], cfg, cwd=repo, staging_path=stage
                )
            self.assertEqual(code, 0)
            self.assertEqual(
                record["preflight"]["checked_staging_path"], str(stage.resolve())
            )


class OwnershipAndJournalConsistencyTests(unittest.TestCase):
    def test_rejected_foreign_owner_preserves_existing_diagnostics(self):
        from scripts.forecasting import artifacts as a, history_experiments as h

        cfg = load_history_config(ROOT / "configs/history_experiments.json")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for name in ["resources.json", "resources.partial.json"]:
                atomic_json(p / name, {"previous": "retain"})
            atomic_json(
                p / "worker_ownership.json",
                {
                    "schema_version": 1,
                    "phase": "released",
                    "supervisor": {},
                    "worker": {"host": "foreign-host", "pid": 1, "created": 0.0},
                    "process_group": 1,
                },
            )
            before = {q.name: q.read_bytes() for q in p.iterdir()}
            with self.assertRaises(WorkflowError):
                h.supervised_history_worker(["never-launch"], cfg, p)
            self.assertEqual(before, {q.name: q.read_bytes() for q in p.iterdir()})

    def test_journal_binding_requires_reservation_and_one_ordered_transition(self):
        from unittest.mock import patch
        from scripts.forecasting import history_experiments as h

        freeze = {
            "source_sha256": "s",
            "history_identity": "h",
            "confirmation": {"evaluation_end": "2020-12-31"},
        }
        pop = {
            "freeze_hash": hash_object(freeze),
            "exposure_id": "e",
            "key_sha256": "k",
            "scored_rows": 1,
        }
        digest = hash_object({"key_sha256": "k", "scored_rows": 1})

        def event(state):
            return {
                "exposure_id": "e",
                "attempt_id": "a",
                "state": state,
                "freeze_hash": hash_object(freeze),
                "source_sha256": "s",
                "history_identity": "h",
                "boundaries": freeze["confirmation"],
                "population_status": "pending" if state == "reserved" else "verified",
                "population_hash": None if state == "reserved" else digest,
            }

        valid = [
            event(s) for s in ["reserved", "population_bound", "running", "completed"]
        ]
        with patch.object(h, "read_exposures", return_value=valid):
            h.validate_confirmation_exposure("/fixture", freeze, pop, "e")
        for states in [
            ["population_bound", "running", "completed"],
            [
                "reserved",
                "population_bound",
                "population_bound",
                "running",
                "completed",
            ],
        ]:
            with (
                patch.object(
                    h, "read_exposures", return_value=[event(s) for s in states]
                ),
                self.assertRaises(WorkflowError),
            ):
                h.validate_confirmation_exposure("/fixture", freeze, pop, "e")


class ReadOnlyReporterExitTests(unittest.TestCase):
    def test_summary_error_is_reraised_without_mutating_experiment(self):
        import importlib.util, contextlib, os
        from types import SimpleNamespace
        from unittest.mock import patch

        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            spec = importlib.util.spec_from_file_location(
                "history_cli_regression", ROOT / "scripts/run_history_experiments.py"
            )
            cli = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cli)
        finally:
            sys.path.pop(0)
        cfg = load_history_config(ROOT / "configs/history_experiments.json")
        manifest = {
            "producer": {"reference_identity": "r"},
            "identity": "h",
            "history_table": "table",
            "artifacts": {"table": "sha"},
        }
        args = SimpleNamespace(
            config=Path("/cfg"),
            history_manifest=Path("/history"),
            reference_run=Path("/reference"),
            output=Path("/fixture"),
            reports_output=Path("/reports"),
            stage="summarize",
            resume=True,
        )
        with (
            patch.dict(os.environ),
            patch.object(cli, "load_history_config", return_value=cfg),
            patch.object(cli, "history_paths", return_value=(manifest, {})),
            patch.object(cli, "provenance", return_value={}),
            patch.object(
                cli.experiments, "history_runtime_provenance", return_value={}
            ),
            patch.object(cli, "validate_manifest", return_value={"identity": "r"}),
            patch.object(cli, "run_lock", return_value=contextlib.nullcontext()),
            patch.object(Path, "exists", return_value=True),
            patch.object(Path, "iterdir", return_value=iter([])),
            patch.object(Path, "mkdir"),
            patch.object(cli, "atomic_json") as write,
            patch.object(
                cli,
                "run_locked",
                side_effect=cli.WorkflowError("corrupt accepted artifact"),
            ),
        ):
            with self.assertRaises(cli.WorkflowError):
                cli.run(args)
            write.assert_not_called()
