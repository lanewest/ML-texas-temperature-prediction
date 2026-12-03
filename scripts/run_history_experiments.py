"""Run serial historical-feature experiments, freeze selection and confirm once."""

import os

# Set thread limits before importing numerical libraries.
for k, v in {
    "OMP_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}.items():
    os.environ.setdefault(k, v)
import argparse, json, sys, signal
from pathlib import Path
from forecasting.artifacts import (
    ROOT,
    WorkflowError,
    read_json,
    atomic_json,
    hash_object,
    provenance,
    run_lock,
    publish_manifest,
    validate_manifest,
    thread_env,
)
from forecasting.history_config import load_history_config
from forecasting.history_splits import history_paths, materialize_history_populations
from forecasting import history_experiments as experiments


def run_locked(a, cfg, m, paths, payload, eid, root, reporter):
    # Prepare shared populations, enforce the pilot, and run the history matrix.
    # Here a is CLI options, cfg is validated policy, and eid is run identity.
    if (root / "experiment.json").exists():
        if read_json(root / "experiment.json")["identity"] != eid:
            raise WorkflowError("Experiment identity mismatch", 2)
    else:
        atomic_json(
            root / "experiment.json", {"identity": eid, **payload, "config": cfg}
        )
    if a.stage != "summarize":
        atomic_json(
            root / "input_paths.json",
            {
                "history_manifest": str(a.history_manifest.resolve()),
                "reference_run": str(a.reference_run.resolve()),
            },
        )
    reference = Path(a.reference_run).resolve()
    validate_manifest(reference / "completion.json")
    validate_manifest(reference / "population/completion.json")

    # Freeze shared validation keys before comparing historical representations.
    pop = root / "population"
    if (pop / "completion.json").exists():
        validate_manifest(pop / "completion.json", eid)
    else:
        materialize_history_populations(a.history_manifest, reference, cfg, pop)
        publish_manifest(
            pop,
            "completion.json",
            eid,
            [
                str(p.relative_to(pop))
                for p in sorted(pop.iterdir())
                if p.suffix in [".json", ".parquet"]
            ],
        )
    populations = [
        read_json(pop / (f["id"] + "_" + s[:4] + ".json"))
        for f in cfg["tuning_folds"]
        for s in cfg["training_starts"]
    ]
    experiments.collect_cells(root, eid, cfg)

    # Keep freeze and confirmation stages separate from the tuning matrix.
    if a.stage in ["freeze", "confirm"]:
        return experiments.freeze_or_confirm(
            a.stage, root, eid, cfg, paths, a.reports_output
        )
    if a.stage == "summarize":
        result = experiments.summarize(
            root, eid, cfg, a.reports_output, reporter=reporter
        )
        if hasattr(experiments, "context_reports"):
            experiments.context_reports(root, eid, cfg, paths, a.reports_output)
        if (root / "confirmation_completion.json").exists():
            experiments.verify_saved_evidence(root, eid, cfg, a.reports_output)
        return result
    if (root / "completion.json").exists():
        validate_manifest(root / "completion.json", eid)

    # Require a passed pilot before running the complete serial matrix.
    if a.stage == "full":
        if not (root / "pilot_completion.json").exists():
            raise WorkflowError(
                "Full stage requires a matching passing pilot", 4, "pilot_required"
            )
        validate_manifest(root / "pilot_completion.json", eid)
        if not read_json(root / "pilot.json")["passed"]:
            raise WorkflowError("Pilot resource gate failed", 4, "resource_limit")
        for cell in experiments.matrix(cfg):
            experiments.execute_cell(root, eid, cfg, paths["history_table"], cell)
        result = experiments.summarize(
            root, eid, cfg, a.reports_output, reporter=reporter
        )
        if result["completed_cells"] != 33:
            raise WorkflowError("Incomplete declared tuning budget")
        cells, _ = experiments.collect_cells(root, eid, cfg)
        publish_manifest(
            root,
            "completion.json",
            eid,
            [
                "experiment.json",
                "population/completion.json",
                "pilot_completion.json",
                *[
                    str((Path(c["attempt"]) / "completion.json").relative_to(root))
                    for c in cells
                ],
            ],
            {
                "scientific_acceptance": "completed_declared_tuning_budget",
                "declared_cells": 33,
            },
        )
        return result

    # Run the declared pilot cells and project full execution cost.
    cells = [
        experiments.execute_cell(root, eid, cfg, paths["history_table"], cell)
        for cell in experiments.pilot_cells(cfg)
    ]
    if not (root / "pilot_completion.json").exists():
        projection = experiments.pilot_projection(cells, populations, cfg)
        projection["experiment_id"] = eid
        atomic_json(root / "pilot.json", projection)
        publish_manifest(
            root,
            "pilot_completion.json",
            eid,
            [
                "pilot.json",
                *[
                    str((Path(c["attempt"]) / "completion.json").relative_to(root))
                    for c in cells
                ],
            ],
        )
    else:
        validate_manifest(root / "pilot_completion.json", eid)
        projection = read_json(root / "pilot.json")
    if not projection["passed"]:
        raise WorkflowError("Pilot projected budget exceeds limit", 4, "resource_limit")
    return {
        "status": "completed",
        "stage": "pilot",
        "experiment_id": eid,
        "run_directory": str(root),
        "pilot_passed": True,
        "projected_seconds": projection["projected_seconds"],
    }


def run(a):
    # Validate accepted parents and lock the requested history experiment.
    cfg = load_history_config(a.config)
    os.environ.update(thread_env(cfg["resources"]))
    m, paths = history_paths(a.history_manifest)
    current = provenance(cfg, cfg["parent_source_sha256"])
    original = experiments.history_runtime_provenance(m, cfg, current, a.stage)
    reference = validate_manifest(Path(a.reference_run) / "completion.json")
    if m["producer"]["reference_identity"] != reference["identity"]:
        raise WorkflowError("Reference run differs from history parent", 2)
    payload = {
        "schema_version": 1,
        "provenance": original,
        "history_identity": m["identity"],
        "history_table_sha256": m["artifacts"][m["history_table"]],
        "reference_identity": reference["identity"],
    }
    eid = hash_object(payload)
    root = Path(a.output).resolve() / eid
    if a.stage == "summarize" and not (root / "experiment.json").exists():
        raise WorkflowError("No saved experiment to summarize", 2, "missing_experiment")
    if original != current and (Path(a.reports_output) / eid).exists():
        raise WorkflowError(
            "A changed reporter requires a new empty reports-output root to preserve frozen evidence",
            2,
            "occupied_output",
        )
    with run_lock(root.parent / ("." + eid + ".lock")):
        if root.exists() and any(root.iterdir()) and not a.resume:
            raise WorkflowError(
                "Experiment exists; use matching --resume", 2, "occupied_output"
            )
        root.mkdir(parents=True, exist_ok=True)
        try:
            result = run_locked(a, cfg, m, paths, payload, eid, root, current)
            if a.stage != "summarize":
                atomic_json(
                    root / "run_status.json", {"status": "completed", "stage": a.stage}
                )
            return result
        except BaseException as e:
            if a.stage != "summarize":
                atomic_json(
                    root / "run_status.json",
                    {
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
                        "stage": a.stage,
                        "error": str(e),
                    },
                )
            raise


def main():
    # Parse history-runner options and dispatch worker or supervisor execution.
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history-manifest", type=Path)
    p.add_argument("--reference-run", type=Path)
    p.add_argument(
        "--config", type=Path, default=ROOT / "configs/history_experiments.json"
    )
    p.add_argument("--output", type=Path, default=ROOT / "data/experiments")
    p.add_argument("--reports-output", type=Path, default=ROOT / "reports")
    p.add_argument(
        "--stage", choices=["pilot", "full", "summarize", "freeze", "confirm"]
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--_worker", type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()

    def terminated(signum, frame):
        raise WorkflowError("Terminated", 143, "terminated")

    signal.signal(signal.SIGTERM, terminated)
    try:
        if a._worker:
            experiments.fit_history_cell(read_json(a._worker))
            return 0
        if a.history_manifest is None or a.reference_run is None or a.stage is None:
            p.error("--history-manifest, --reference-run and --stage required")
        print(json.dumps(run(a)))
        return 0
    except WorkflowError as e:
        value = {"status": "failed", "error_code": e.error_code, "error": str(e)}
        if a._worker:
            atomic_json(a._worker.parent / "failure.json", value)
        print(json.dumps(value), file=sys.stderr)
        return e.code
    except KeyboardInterrupt:
        print(json.dumps({"status": "interrupted"}), file=sys.stderr)
        return 130
    except Exception as e:
        value = {
            "status": "failed",
            "error_code": "processing_failure",
            "error": str(e),
        }
        if a._worker:
            atomic_json(a._worker.parent / "failure.json", value)
        print(json.dumps(value), file=sys.stderr)
        return 5


if __name__ == "__main__":
    raise SystemExit(main())
