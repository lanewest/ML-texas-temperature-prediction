"""Audit NOAA station-days and prepare exact next-day forecasts without overwriting evidence."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import uuid

# Set thread limits before importing numerical libraries.
for name, value in {
    "OMP_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}.items():
    os.environ.setdefault(name, value)
from forecasting.artifacts import (
    ROOT,
    WorkflowError,
    load_config,
    file_hash,
    identity_for,
    provenance,
    atomic_json,
    validate_manifest,
    publish_manifest,
    supervise,
    run_lock,
    thread_env,
    read_json,
    ResourceFailure,
)


def worker(request_path):
    from forecasting.data import prepare_data
    from forecasting.experiments import persistence_report

    # Prepare observations and compute persistence inside the supervised worker.
    req = read_json(request_path)
    cfg = req["config"]
    out = Path(req["attempt"])

    # Clean and audit the source before calculating the reference forecast.
    audit = prepare_data(Path(req["source"]), out, cfg, audit_only=req["audit_only"])
    if not req["audit_only"]:
        atomic_json(
            out / "baseline_report.json",
            persistence_report(out / "forecast_examples.parquet", audit, cfg),
        )


def prepare(
    source,
    output,
    config_path=ROOT / "configs/model_comparison.json",
    audit_only=False,
    resume=False,
):
    # Bind the source snapshot and publish only a completed preparation attempt.
    cfg = load_config(config_path)
    os.environ.update(thread_env(cfg["resources"]))
    source = Path(source).resolve()
    output = Path(output).resolve()
    sha = file_hash(source)
    if sha != cfg["source"]["expected_sha256"]:
        raise WorkflowError("Source checksum does not match configuration")

    # Bind output reuse to the source, configuration, code, and environment.
    identity = identity_for(cfg, sha)
    name = "audit_manifest.json" if audit_only else "preparation_manifest.json"

    # Hold one preparation lock while inspecting or publishing attempts.
    with run_lock(output.parent / ("." + output.name + ".lock")):
        if output.exists() and any(output.iterdir()):
            if not resume:
                raise WorkflowError(
                    "Output occupied; use --resume with matching identity",
                    2,
                    "occupied_output",
                )
            if (output / name).exists():
                manifest = validate_manifest(output / name, identity)
                return {
                    "status": "audit_only" if audit_only else "completed",
                    "identity": identity,
                    "output": str(output),
                    "reused": True,
                }
            other = "preparation_manifest.json" if audit_only else "audit_manifest.json"
            if (output / other).exists():
                raise WorkflowError(
                    "Accepted output has a different preparation mode; use a new directory",
                    2,
                    "occupied_output",
                )
            requests = list(output.glob("attempts/*/request.json"))
            if not requests or any(
                read_json(p)["identity"] != identity for p in requests
            ):
                raise WorkflowError(
                    "Incomplete preparation belongs to another identity",
                    2,
                    "identity_mismatch",
                )
        # Preserve, rather than overwrite, only files journaled by incomplete owned attempts.
        for journal in (
            output.glob("attempts/*/publication.json") if output.exists() else []
        ):
            for rel in read_json(journal)["files"]:
                partial = (output / rel).resolve()
                if not partial.is_relative_to(output) or ".." in Path(rel).parts:
                    raise WorkflowError("Invalid publication journal")
                if partial.is_file():
                    saved = journal.parent / "unpublished" / rel
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(partial, saved)
        output.mkdir(parents=True, exist_ok=True)

        # Give every new worker a separate immutable attempt directory.
        attempt = output / "attempts" / uuid.uuid4().hex
        attempt.mkdir(parents=True)
        request = {
            "source": str(source),
            "attempt": str(attempt),
            "config": cfg,
            "audit_only": audit_only,
            "identity": identity,
        }
        atomic_json(attempt / "request.json", request)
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
                    "Preparation worker failed; see attempt failure.json",
                    code if code in [2, 3, 4, 5] else 5,
                    "worker_failed",
                )
            # Complete attempt first; only a final root manifest makes outputs accepted.
            relative_files = []
            planned = [
                str(p.relative_to(attempt))
                for p in sorted(attempt.rglob("*"))
                if p.is_file() and p.name not in ["request.json", "failure.json"]
            ]
            atomic_json(
                attempt / "publication.json", {"files": [*planned, "provenance.json"]}
            )
            if file_hash(source) != sha:
                raise WorkflowError("Source changed during preparation")
            if identity_for(cfg, sha) != identity:
                raise WorkflowError(
                    "Code, configuration context, or environment changed during preparation"
                )

            # Move completed files only after source and implementation checks pass.
            for rel in planned:
                p = attempt / rel
                if p.is_file() and p.name not in ["request.json", "failure.json"]:
                    rel = p.relative_to(attempt)
                    dest = output / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.exists():
                        raise WorkflowError(
                            "Refusing to replace existing preparation artifact",
                            2,
                            "occupied_output",
                        )
                    os.replace(p, dest)
                    relative_files.append(str(rel))
            atomic_json(output / "provenance.json", provenance(cfg, sha))
            relative_files.append("provenance.json")
            extra = {
                "audit_only": audit_only,
                "source_sha256": sha,
                "config_sha256": provenance(cfg, sha)["config_sha256"],
                "availability_assumption": cfg["availability"],
                "publication_availability_verified": False,
            }
            publish_manifest(output, name, identity, relative_files, extra)
            return {
                "status": "audit_only" if audit_only else "completed",
                "identity": identity,
                "output": str(output),
                "reused": False,
            }
        except BaseException as e:
            if getattr(e, "record", None) is not None:
                atomic_json(attempt / "resources.json", e.record)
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
    # Parse preparation options and report consistent CLI failure codes.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--output", type=Path, default=Path("forecasting"))
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/model_comparison.json"
    )
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--_worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    def terminated(signum, frame):
        raise WorkflowError("Terminated", 143, "terminated")

    signal.signal(signal.SIGTERM, terminated)
    try:
        if args._worker:
            worker(args._worker)
            return 0
        if args.source is None:
            parser.error("SOURCE is required")
        result = prepare(
            args.source, args.output, args.config, args.audit_only, args.resume
        )
        print(json.dumps(result))
        return 0
    except WorkflowError as e:
        value = {"status": "failed", "error_code": e.error_code, "error": str(e)}
        if args._worker:
            atomic_json(args._worker.parent / "failure.json", value)
        print(json.dumps(value), file=sys.stderr)
        return e.code
    except KeyboardInterrupt:
        print(
            json.dumps({"status": "interrupted", "error_code": "interrupted"}),
            file=sys.stderr,
        )
        return 130
    except Exception as e:
        value = {
            "status": "failed",
            "error_code": "processing_failure",
            "error": str(e),
        }
        if args._worker:
            atomic_json(args._worker.parent / "failure.json", value)
        print(json.dumps(value), file=sys.stderr)
        return 5


if __name__ == "__main__":
    raise SystemExit(main())
