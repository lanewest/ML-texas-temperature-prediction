"""Prepare manifest-bound calendar history for feature002."""

import os

# Set thread limits before importing numerical libraries.
for k, v in {
    "OMP_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}.items():
    os.environ.setdefault(k, v)
import argparse, sys, json, uuid, signal
from pathlib import Path
from forecasting.artifacts import (
    ROOT,
    WorkflowError,
    read_json,
    atomic_json,
    provenance,
    hash_object,
    run_lock,
    validate_manifest,
    publish_manifest,
    thread_env,
    assert_worker_stopped,
)
from forecasting.history_config import load_history_config
from forecasting.history import resolve_parent, build_history
from forecasting.history_experiments import supervised_history_worker


def prepare(args):
    # Run history preparation under a lock and publish an immutable manifest.
    cfg = load_history_config(args.config)
    os.environ.update(thread_env(cfg["resources"]))
    parent = resolve_parent(args.preparation_manifest, args.reference_run, cfg)
    payload = {
        "provenance": provenance(cfg, cfg["parent_source_sha256"]),
        "parent_identity": parent["manifest"]["identity"],
        "reference_identity": parent["reference"]["identity"],
    }
    identity = hash_object(payload)
    out = args.output.resolve()

    # Serialize publication so two workers cannot accept the same output.
    with run_lock(out.parent / ("." + out.name + ".lock")):
        if out.exists() and any(out.iterdir()):
            if not args.resume:
                raise WorkflowError(
                    "Output occupied; use matching --resume", 2, "occupied_output"
                )
            if (out / "history_manifest.json").exists():
                validate_manifest(out / "history_manifest.json", identity)
                return {
                    "status": "completed",
                    "identity": identity,
                    "output": str(out),
                    "reused": True,
                }
            for attempt in out.glob("attempts/*"):
                assert_worker_stopped(attempt)
            for p in out.glob("attempts/*/request.json"):
                if read_json(p)["identity"] != identity:
                    raise WorkflowError(
                        "Incompatible incomplete history identity",
                        2,
                        "identity_mismatch",
                    )

        # Keep new history output separate from earlier attempts.
        attempt = out / "attempts" / uuid.uuid4().hex
        attempt.mkdir(parents=True)
        request = {
            "parent_manifest": str(args.preparation_manifest.resolve()),
            "reference_run": str(args.reference_run.resolve()),
            "config": cfg,
            "output": str(attempt),
            "identity": identity,
        }
        atomic_json(attempt / "request.json", request)
        try:
            code, _, resource = supervised_history_worker(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--_worker",
                    str(attempt / "request.json"),
                ],
                cfg,
                attempt,
                cwd=ROOT,
            )
            if code:
                raise WorkflowError(
                    "History worker failed; see attempt diagnostics",
                    code if code in [2, 3, 4, 5] else 5,
                    "worker_failed",
                )
            if (
                hash_object(
                    {
                        "provenance": provenance(cfg, cfg["parent_source_sha256"]),
                        "parent_identity": parent["manifest"]["identity"],
                        "reference_identity": parent["reference"]["identity"],
                    }
                )
                != identity
            ):
                raise WorkflowError("History producer changed during preparation")
            atomic_json(attempt / "provenance.json", payload)
            files = [
                str(p.relative_to(attempt))
                for p in attempt.iterdir()
                if p.is_file() and p.name not in ["request.json", "failure.json"]
            ]
            # Keep complete attempt artifacts immutable; root manifest references them directly.
            artifact_files = [str((attempt / rel).relative_to(out)) for rel in files]
            extra = {
                "source_sha256": cfg["parent_source_sha256"],
                "config_sha256": hash_object(cfg),
                "producer": payload,
                "history_table": str(
                    (attempt / "history_examples.parquet").relative_to(out)
                ),
                "feature_schema": str(
                    (attempt / "feature_schema.json").relative_to(out)
                ),
                "feature_audit": str((attempt / "feature_audit.json").relative_to(out)),
                "target_eligibility": str(
                    (attempt / "target_eligibility_by_date.parquet").relative_to(out)
                ),
            }
            publish_manifest(
                out, "history_manifest.json", identity, artifact_files, extra
            )
            return {
                "status": "completed",
                "identity": identity,
                "output": str(out),
                "reused": False,
            }
        except BaseException as e:
            atomic_json(
                attempt / "failure.json",
                {
                    "status": (
                        "interrupted"
                        if isinstance(e, KeyboardInterrupt)
                        or getattr(e, "code", 0) in [130, 143]
                        else "failed"
                    ),
                    "error": str(e),
                    "resources": getattr(e, "record", None),
                },
            )
            raise


def main():
    # Parse history-preparation options and route worker or supervisor execution.
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preparation-manifest", type=Path)
    p.add_argument("--reference-run", type=Path)
    p.add_argument(
        "--config", type=Path, default=ROOT / "configs/history_experiments.json"
    )
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--_worker", type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()

    def terminated(signum, frame):
        raise WorkflowError("Terminated", 143, "terminated")

    signal.signal(signal.SIGTERM, terminated)
    try:
        if a._worker:
            r = read_json(a._worker)
            build_history(
                r["parent_manifest"], r["reference_run"], r["config"], r["output"]
            )
            return 0
        if (
            a.preparation_manifest is None
            or a.reference_run is None
            or a.output is None
        ):
            p.error("--preparation-manifest, --reference-run and --output required")
        print(json.dumps(prepare(a)))
        return 0
    except WorkflowError as e:
        error = {"status": "failed", "error_code": e.error_code, "error": str(e)}
        if a._worker:
            atomic_json(a._worker.parent / "failure.json", error)
        print(json.dumps(error), file=sys.stderr)
        return e.code
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        if a._worker:
            atomic_json(a._worker.parent / "failure.json", {"error": str(e)})
        print(json.dumps({"status": "failed", "error": str(e)}), file=sys.stderr)
        return 5


if __name__ == "__main__":
    raise SystemExit(main())
