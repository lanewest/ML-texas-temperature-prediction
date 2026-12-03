"""Run reproducible serial temperature experiments with a mandatory resource pilot."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

# Set thread limits before importing numerical libraries.
for k, v in {
    "OMP_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}.items():
    os.environ.setdefault(k, v)
from forecasting.artifacts import (
    ROOT,
    WorkflowError,
    load_config,
    read_json,
    atomic_json,
    hash_object,
    file_hash,
    provenance,
    environment,
    implementation_fingerprint,
    run_lock,
    publish_manifest,
    validate_manifest,
    supervise,
    thread_env,
    process_identity,
    recover_attempt,
    validate_cell_completion,
    CELL_ARTIFACTS,
)


def cell_identity(experiment_id, candidate, fold):
    # Derive an identity for one candidate and chronological fold.
    return hash_object(
        {
            "experiment_id": experiment_id,
            "candidate_id": candidate["id"],
            "fold_id": fold["id"],
        }
    )


def execute_cell(run_dir, experiment_id, cfg, input_path, candidate, fold, resume):
    # Reuse verified results or supervise a fresh immutable candidate attempt.
    parent = run_dir / "cells" / candidate["id"] / fold["id"] / "attempts"
    parent.mkdir(parents=True, exist_ok=True)
    identity = cell_identity(experiment_id, candidate, fold)
    attempts = sorted(p for p in parent.iterdir() if p.is_dir())
    for a in attempts:
        recover_attempt(a, identity)
    if resume:
        for a in reversed(attempts):
            if (a / "completion.json").exists():
                validate_cell_completion(
                    a, identity, experiment_id, candidate["id"], fold["id"]
                )
                return {
                    "metrics": read_json(a / "metrics.json"),
                    "resources": read_json(a / "resources.json"),
                    "attempt": str(a),
                    "reused": True,
                }

    # Create a new attempt rather than modifying earlier worker evidence.
    attempt = parent / f"{len(attempts)+1:04d}"
    attempt.mkdir()
    request = {
        "input": str(input_path),
        "config": cfg,
        "candidate": candidate,
        "fold": fold,
        "attempt": str(attempt),
        "keys": str(run_dir / "population" / (fold["id"] + ".parquet")),
        "cell_identity": identity,
        "expected_input_sha256": read_json(run_dir / "experiment.json")[
            "prepared_sha256"
        ],
        "implementation_sha256": read_json(run_dir / "experiment.json")["provenance"][
            "implementation_sha256"
        ],
    }
    atomic_json(attempt / "request.json", request)
    atomic_json(
        attempt / "status.json",
        {
            "status": "running",
            "candidate_id": candidate["id"],
            "fold_id": fold["id"],
            "owner": process_identity(),
            "started_utc": __import__("datetime")
            .datetime.now(__import__("datetime").timezone.utc)
            .isoformat(),
        },
    )
    print(f'Running {candidate["id"]} / {fold["id"]}', file=sys.stderr, flush=True)

    # Supervise one candidate and publish acceptance only after verification.
    try:
        code, stdout, resources = supervise(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--_worker",
                str(attempt / "request.json"),
            ],
            cfg["resources"],
            cwd=ROOT,
        )
        atomic_json(attempt / "resources.json", resources)
        if code:
            raise WorkflowError(
                f'Cell worker failed: {candidate["id"]}/{fold["id"]}; {attempt}/failure.json',
                code if code in [2, 3, 4, 5] else 5,
                "worker_failed",
            )
        if (
            implementation_fingerprint() != request["implementation_sha256"]
            or file_hash(input_path) != request["expected_input_sha256"]
        ):
            raise WorkflowError(
                "Scientific implementation or prepared input changed during fit"
            )
        files = CELL_ARTIFACTS
        publish_manifest(
            attempt,
            "completion.json",
            identity,
            files,
            {
                "experiment_id": experiment_id,
                "candidate_id": candidate["id"],
                "fold_id": fold["id"],
                "scientific_checks": {
                    "ordered_keys": True,
                    "finite_predictions": True,
                    "training_only": True,
                },
            },
        )
        atomic_json(
            attempt / "status.json",
            {
                "status": "completed",
                "candidate_id": candidate["id"],
                "fold_id": fold["id"],
            },
        )
        return {
            "metrics": read_json(attempt / "metrics.json"),
            "resources": resources,
            "attempt": str(attempt),
            "reused": False,
        }
    except BaseException as e:
        if getattr(e, "record", None) is not None:
            atomic_json(attempt / "resources.json", e.record)
        atomic_json(
            attempt / "status.json",
            {
                "status": (
                    "interrupted"
                    if isinstance(e, KeyboardInterrupt)
                    or getattr(e, "code", 0) in [130, 143]
                    else "failed"
                ),
                "error": str(e),
                "error_code": getattr(e, "error_code", "processing_failure"),
                "resources": getattr(e, "record", None),
            },
        )
        raise


def run_locked(args, cfg, prepared, payload, experiment_id, run_dir, table):
    from forecasting.splits import materialize_populations
    from forecasting.models import candidates
    from forecasting.experiments import (
        pilot_projection,
        collect_cells,
        summarize_experiment,
    )

    # Freeze populations, enforce the pilot gate, and execute the planned cells.
    prov = payload["provenance"]
    if (run_dir / "experiment.json").exists():
        if read_json(run_dir / "experiment.json")["identity"] != experiment_id:
            raise WorkflowError(
                "Incompatible experiment identity", 2, "identity_mismatch"
            )
    else:
        atomic_json(
            run_dir / "experiment.json",
            {"identity": experiment_id, **payload, "config": cfg},
        )
    if (run_dir / "completion.json").exists():
        validate_manifest(run_dir / "completion.json", experiment_id)
    pop_manifest = run_dir / "population/completion.json"
    if pop_manifest.exists():
        validate_manifest(pop_manifest, experiment_id)
        pops = [
            read_json(run_dir / "population" / (f["id"] + ".json"))
            for f in cfg["folds"]
        ]
    else:
        audit_rel = "audit/target_eligibility_by_date.parquet"
        audit_path = None
        if audit_rel in prepared["artifacts"]:
            audit_path = args.preparation_manifest.resolve().parent / audit_rel
            if file_hash(audit_path) != prepared["artifacts"][audit_rel]:
                raise WorkflowError("Source target audit integrity mismatch")
        pops = materialize_populations(
            table, cfg, run_dir / "population", target_audit_path=audit_path
        )
        files = [
            name
            for f in cfg["folds"]
            for name in [f["id"] + ".json", f["id"] + ".parquet"]
        ]
        publish_manifest(
            run_dir / "population", "completion.json", experiment_id, files
        )
    # Validate all prior published cells before attempting further work or summaries.
    collect_cells(run_dir, experiment_id, cfg)
    all_candidates = candidates(cfg)
    if args.stage == "summarize":
        return summarize_experiment(run_dir, experiment_id, cfg, args.reports_output)

    # Require the measured pilot gate before running the full comparison.
    if args.stage == "full":
        if not (run_dir / "pilot_completion.json").exists():
            raise WorkflowError(
                "Full stage requires a matching passing pilot", 4, "pilot_required"
            )
        validate_manifest(run_dir / "pilot_completion.json", experiment_id)
        pilot = read_json(run_dir / "pilot.json")
        if pilot.get("experiment_id") != experiment_id or not pilot.get("passed"):
            raise WorkflowError(
                "Full stage requires a matching passing pilot", 4, "pilot_required"
            )
        for fold in cfg["folds"]:
            for c in all_candidates:
                execute_cell(run_dir, experiment_id, cfg, table, c, fold, args.resume)
        result = summarize_experiment(run_dir, experiment_id, cfg, args.reports_output)
        if result["status"] != "completed":
            raise WorkflowError(
                "Declared budget or minimum coverage incomplete", 5, "incomplete_budget"
            )
        cells, _ = collect_cells(run_dir, experiment_id, cfg)
        files = [
            "experiment.json",
            "population/completion.json",
            "pilot_completion.json",
            *[
                str((Path(c["attempt"]) / "completion.json").relative_to(run_dir))
                for c in cells
            ],
        ]
        publish_manifest(
            run_dir,
            "completion.json",
            experiment_id,
            files,
            {
                "declared_cells": len(all_candidates) * len(cfg["folds"]),
                "scientific_acceptance": "completed_declared_tuning_budget",
            },
        )
        return result
    cells = []
    for candidate_id in cfg["pilot"]["candidates"]:
        candidate = next(c for c in all_candidates if c["id"] == candidate_id)
        cells.append(
            execute_cell(
                run_dir,
                experiment_id,
                cfg,
                table,
                candidate,
                cfg["folds"][0],
                args.resume,
            )
        )
    if implementation_fingerprint() != prov["implementation_sha256"]:
        raise WorkflowError("Scientific code changed during experiment")
    projection = pilot_projection(cells, pops, cfg)
    projection["experiment_id"] = experiment_id
    atomic_json(run_dir / "pilot.json", projection)
    files = [
        "pilot.json",
        *[
            str((Path(c["attempt"]) / "completion.json").relative_to(run_dir))
            for c in cells
        ],
    ]
    publish_manifest(run_dir, "pilot_completion.json", experiment_id, files)
    atomic_json(
        run_dir / "run_status.json",
        {
            "stage": "pilot",
            "status": "completed" if projection["passed"] else "resource_blocked",
            "experiment_id": experiment_id,
        },
    )
    if not projection["passed"]:
        raise WorkflowError(
            "Pilot projected budget exceeds configured limit", 4, "resource_limit"
        )
    return {
        "status": "completed",
        "stage": "pilot",
        "experiment_id": experiment_id,
        "run_directory": str(run_dir),
        "pilot_passed": projection["passed"],
        "projected_seconds": projection["projected_seconds"],
    }


def run(args):
    # Check inputs and hold the exclusive run lock throughout orchestration.
    cfg = load_config(args.config)
    os.environ.update(thread_env(cfg["resources"]))
    prepared = validate_manifest(args.preparation_manifest)
    if prepared.get("audit_only"):
        raise WorkflowError("Audit-only output is not accepted modeling input")
    table = Path(args.input).resolve()
    expected = prepared["artifacts"].get("forecast_examples.parquet")
    if not expected or file_hash(table) != expected:
        raise WorkflowError("Input table does not match accepted preparation")
    if prepared.get("config_sha256") != hash_object(cfg):
        raise WorkflowError(
            "Preparation configuration mismatch", 2, "identity_mismatch"
        )
    prov = provenance(cfg, prepared["source_sha256"])
    payload = {
        "schema_version": 1,
        "provenance": prov,
        "preparation_identity": prepared["identity"],
        "prepared_sha256": expected,
    }
    experiment_id = hash_object(payload)
    run_dir = Path(args.output).resolve() / experiment_id

    # Hold the run lock while resolving stages and output reuse.
    with run_lock(run_dir.parent / ("." + experiment_id + ".lock")):
        if run_dir.exists() and any(run_dir.iterdir()) and not args.resume:
            raise WorkflowError("Experiment exists; use --resume", 2, "occupied_output")
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            return run_locked(
                args, cfg, prepared, payload, experiment_id, run_dir, table
            )
        except BaseException as e:
            atomic_json(
                run_dir / "run_status.json",
                {
                    "schema_version": 1,
                    "experiment_id": experiment_id,
                    "stage": args.stage,
                    "status": (
                        "interrupted"
                        if isinstance(e, KeyboardInterrupt)
                        or getattr(e, "code", 0) in [130, 143]
                        else (
                            "resource_blocked"
                            if getattr(e, "code", 0) == 4
                            else "failed"
                        )
                    ),
                    "error": str(e),
                    "error_code": getattr(e, "error_code", "processing_failure"),
                },
            )
            raise


def main():
    # Parse experiment options and return consistent status and failure codes.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--preparation-manifest", type=Path)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/model_comparison.json"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "data/experiments")
    parser.add_argument("--reports-output", type=Path, default=ROOT / "reports")
    parser.add_argument("--stage", choices=["pilot", "full", "summarize"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--_worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    def terminated(signum, frame):
        raise WorkflowError("Terminated", 143, "terminated")

    signal.signal(signal.SIGTERM, terminated)
    try:
        if args._worker:
            from forecasting.experiments import fit_cell

            fit_cell(read_json(args._worker))
            return 0
        if (
            args.input is None
            or args.preparation_manifest is None
            or args.stage is None
        ):
            parser.error("--input, --preparation-manifest and --stage are required")
        print(json.dumps(run(args)))
        return 0
    except WorkflowError as e:
        error = {"status": "failed", "error_code": e.error_code, "error": str(e)}
        if args._worker:
            atomic_json(args._worker.parent / "failure.json", error)
        print(json.dumps(error), file=sys.stderr)
        return e.code
    except KeyboardInterrupt:
        print(
            json.dumps({"status": "interrupted", "error_code": "interrupted"}),
            file=sys.stderr,
        )
        return 130
    except Exception as e:
        error = {
            "status": "failed",
            "error_code": "processing_failure",
            "error": str(e),
        }
        if args._worker:
            atomic_json(args._worker.parent / "failure.json", error)
        print(json.dumps(error), file=sys.stderr)
        return 5


if __name__ == "__main__":
    raise SystemExit(main())
