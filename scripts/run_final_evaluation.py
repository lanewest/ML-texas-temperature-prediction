"""Freeze final settings, refit pretest data and evaluate a fixed daily forecaster."""

import os

# Set thread limits before importing numerical libraries.
for key, value in {
    "OMP_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}.items():
    os.environ.setdefault(key, value)
import argparse
import json
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
# One canonical project package also makes trusted joblib checkpoints loadable
# from tests, launchers and packaged source without pickled module aliases.
sys.path.insert(0, str(ROOT))
from scripts.forecasting.artifacts import (
    WorkflowError,
    read_json,
    atomic_json,
    run_lock,
    thread_env,
)
from scripts.forecasting.final_config import load_final_config, scientific_policy
from scripts.forecasting.final_inputs import validate_inputs
from scripts.forecasting import final_experiments as experiments


def run(args):
    # Resolve frozen inputs and execute only the requested final-evaluation stage.
    cfg = load_final_config(args.config)
    os.environ.update(thread_env(cfg["resources"]))
    lineage = experiments.lineage_directory(args.output, cfg)
    with run_lock(lineage / "run.lock"):
        index = (
            read_json(lineage / "index.json")
            if (lineage / "index.json").exists()
            else None
        )

        # Require a frozen experiment and explicit resume for later stages.
        if args.stage != "freeze" and index is None:
            raise WorkflowError(
                "Run freeze before final execution", 2, "missing_freeze"
            )
        if args.stage != "freeze" and not args.resume:
            raise WorkflowError(
                "Existing final experiment requires --resume", 2, "occupied_output"
            )
        if index and args.stage == "freeze" and not args.resume:
            raise WorkflowError(
                "Final freeze exists; use --resume", 2, "occupied_output"
            )
        bundle = validate_inputs(
            args.source,
            args.history_manifest,
            args.comparison_run,
            args.selection_run,
            args.selection_reports,
            cfg,
            read_json(args.relocation_map) if args.relocation_map else None,
            audit_predictions=args.stage == "freeze",
        )
        if args.stage == "freeze":
            root, freeze = experiments.freeze_experiment(
                bundle, cfg, args.output, args.migration_reason
            )
            result = {
                "reused": bool(
                    index and index["primary_scientific_id"] == freeze["scientific_id"]
                )
            }
        else:
            root = Path(args.output).resolve() / index["primary_scientific_id"]
            freeze, accepted = experiments.load_frozen(root)
            if bundle["identity"] != accepted["identity"] or scientific_policy(
                cfg
            ) != scientific_policy(freeze["config"]):
                raise WorkflowError(
                    "Resume inputs/scientific policy differ from accepted freeze",
                    2,
                    "identity_mismatch",
                )
            if read_json(root / "input_paths.json") != bundle["paths"]:
                atomic_json(root / "input_paths.json", bundle["paths"])
            if args.stage == "refit":
                result = experiments.execute_refit(root)
            elif args.stage == "score":
                result = experiments.execute_score(root)
            elif args.stage == "summarize":
                result = experiments.summarize_final(root, cfg, args.reports_output)
            elif args.stage == "replay":
                result = experiments.execute_replay(root, cfg, args.reports_output)
            elif args.stage == "verify":
                result = experiments.verify_final(root, cfg)
            else:
                raise WorkflowError("Stage not yet implemented", 2, "unsupported_stage")
        return {
            "scientific_id": freeze["scientific_id"],
            "stage": args.stage,
            "stage_status": "completed",
            "run_directory": str(root),
            "report_directory": str(
                Path(args.reports_output).resolve() / freeze["scientific_id"]
            ),
            "fixture": bool(cfg.get("fixture")),
            "readiness": {
                "primary_scored": (root / "score_completion.json").exists(),
                "reproducibility": (root / "reproduction_completion.json").exists(),
                "submission_ready": False,
            },
            **result,
        }


def main():
    # Parse final-runner options and preserve structured failure evidence.
    parser = argparse.ArgumentParser(description=__doc__)
    for name in [
        "source",
        "history-manifest",
        "comparison-run",
        "selection-run",
        "selection-reports",
    ]:
        parser.add_argument("--" + name, type=Path)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/final_evaluation.json"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "data/experiments/final")
    parser.add_argument("--reports-output", type=Path, default=ROOT / "reports/final")
    parser.add_argument(
        "--stage", choices=["freeze", "refit", "score", "summarize", "replay", "verify"]
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--relocation-map", type=Path)
    parser.add_argument("--migration-reason")
    parser.add_argument("--_worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    def terminate(signum, frame):
        raise WorkflowError("Terminated", 143, "terminated")

    signal.signal(signal.SIGTERM, terminate)
    try:
        if args._worker:
            req = read_json(args._worker)
            if req["stage"] == "refit":
                experiments.fit_worker(req)
            elif req["stage"] == "score":
                experiments.score_worker(req)
            elif req["stage"] == "bootstrap":
                experiments.bootstrap_worker(req)
            else:
                raise WorkflowError("Invalid private worker stage", 2, "invalid_stage")
            return 0
        if args.stage is None or any(
            getattr(args, name) is None
            for name in [
                "source",
                "history_manifest",
                "comparison_run",
                "selection_run",
                "selection_reports",
            ]
        ):
            parser.error(
                "--stage, --source, --history-manifest, --comparison-run, --selection-run and --selection-reports required"
            )
        print(json.dumps(run(args), allow_nan=False))
        return 0
    except KeyboardInterrupt:
        print(json.dumps({"status": "interrupted"}), file=sys.stderr)
        return 130
    except BaseException as error:
        if isinstance(error, SystemExit):
            raise
        code = getattr(error, "code", 5)
        value = {
            "status": "failed",
            "error_code": getattr(error, "error_code", "processing_failure"),
            "error": str(error),
        }
        if args._worker:
            atomic_json(args._worker.parent / "failure.json", value)
        print(json.dumps(value), file=sys.stderr)
        return code


if __name__ == "__main__":
    raise SystemExit(main())
