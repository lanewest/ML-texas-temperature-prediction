"""Owned, immutable final refit/scoring with auditable exposure and recovery."""

from pathlib import Path
from .artifacts import (
    ROOT,
    WorkflowError,
    atomic_json,
    read_json,
    hash_object,
    file_hash,
    publish_manifest,
    validate_manifest,
    supervise,
    recover_attempt,
    process_identity,
)
from .final_config import worker_resources


def validate_checkpoint(path, identity=None, required=()):
    # Require both artifact integrity and passed scientific verification.
    path = Path(path)
    m = validate_manifest(path, identity)
    verification = path.stem + "_verification.json"
    if not set([*required, verification]) <= set(m["artifacts"]):
        raise WorkflowError(
            "Required scientific checkpoint artifacts missing", 5, "checkpoint_contract"
        )
    checks = read_json(path.parent / verification)
    if checks.get("status") != "passed":
        raise WorkflowError(
            "Checkpoint scientific verification did not pass", 5, "checkpoint_contract"
        )
    return m


def publish_checkpoint(directory, name, identity, files, checks):
    # Publish a completion marker only for verified scientific evidence.
    directory = Path(directory)
    if checks.get("status") != "passed":
        raise WorkflowError(
            "Cannot publish partial/failed scientific evidence",
            5,
            "checkpoint_contract",
        )
    marker = directory / name
    if marker.exists():
        return validate_checkpoint(marker, identity, files)
    verification = marker.stem + "_verification.json"
    atomic_json(directory / verification, checks)
    return publish_manifest(
        directory, name, identity, list(dict.fromkeys([*files, verification]))
    )


def supervised_worker(command, cfg, attempt, stage):
    # Run an owned worker and retain resource evidence if it fails.
    attempt = Path(attempt)
    try:
        code, stdout, resource = supervise(
            command,
            worker_resources(cfg, stage),
            cwd=ROOT,
            ownership_path=attempt / "worker_ownership.json",
            staging_path=attempt,
        )
        atomic_json(attempt / "resources.json", resource)
        return code, stdout, resource
    except BaseException as e:
        if (
            getattr(e, "record", None) is not None
            and getattr(e, "error_code", None) != "lock_conflict"
        ):
            atomic_json(attempt / "resources.json", e.record)
        raise


def utc_now():
    import datetime

    # Use an explicit UTC timestamp for durable workflow records.
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def lineage_directory(output, cfg):
    # Locate exposure history shared by this accepted model selection.
    return (
        Path(output).resolve() / "lineage" / cfg["accepted_selection"]["experiment_id"]
    )


def require_passed(result):
    # Reject missing, partial, or failed independent verification.
    if not isinstance(result, dict) or result.get("status") != "passed":
        raise WorkflowError(
            "Independent scientific verification did not pass", 5, "verification_failed"
        )
    return result


def load_frozen(root):
    from .final_inputs import scientific_identity

    # Validate the accepted inputs against the frozen scientific identity.
    root = Path(root)
    m = validate_checkpoint(
        root / "freeze_completion.json",
        required=["accepted_inputs.json", "final_freeze.json"],
    )
    freeze = read_json(root / "final_freeze.json")
    bundle = read_json(root / "accepted_inputs.json")
    if (
        m["identity"] != freeze["scientific_id"]
        or scientific_identity(
            bundle, freeze["config"], freeze["scientific_provenance"]
        )
        != m["identity"]
    ):
        raise WorkflowError(
            "Frozen scientific identity is inconsistent", 2, "identity_mismatch"
        )
    return freeze, bundle


def require_scientific_runtime(freeze):
    from .final_inputs import scientific_provenance

    # Prevent accepted fits from being treated as runs of changed code.
    if scientific_provenance(freeze["config"]) != freeze["scientific_provenance"]:
        raise WorkflowError(
            "Scientific runtime differs; accepted fits are not executions of changed code",
            2,
            "identity_mismatch",
        )


def freeze_experiment(bundle, cfg, output, migration_reason=None):
    from .final_inputs import scientific_provenance, scientific_identity
    from .final_config import scientific_policy

    # Fix model choices and input identities before final-test access.
    output = Path(output).resolve()
    provenance = scientific_provenance(cfg)
    sid = scientific_identity(bundle, cfg, provenance)
    root = output / sid
    lineage = lineage_directory(output, cfg)
    lineage.mkdir(parents=True, exist_ok=True)
    index_path = lineage / "index.json"
    index = read_json(index_path) if index_path.exists() else None

    # Block a second primary experiment once this selection has final exposure.
    if index and index["primary_scientific_id"] != sid:
        if read_exposures(lineage):
            raise WorkflowError(
                "This selection already has final exposure; no second primary or automatic migration",
                2,
                "exposed_lineage",
            )
        old, _ = load_frozen(output / index["primary_scientific_id"])
        if (
            not isinstance(migration_reason, str)
            or not migration_reason.strip()
            or scientific_policy(old["config"]) != scientific_policy(cfg)
            or old["accepted_input_identity"] != bundle["identity"]
        ):
            raise WorkflowError(
                "Unexposed runtime supersession requires an explicit migration reason and unchanged science",
                2,
                "migration_required",
            )
    root.mkdir(parents=True, exist_ok=True)

    # Reuse a freeze only when the accepted input identity still matches.
    if (root / "freeze_completion.json").exists():
        freeze, accepted = load_frozen(root)
        if accepted["identity"] != bundle["identity"]:
            raise WorkflowError(
                "Accepted input identity changed", 2, "identity_mismatch"
            )
    else:
        freeze = {
            "schema_version": 1,
            "scientific_id": sid,
            "created_at_utc": utc_now(),
            "parent_selection_id": cfg["accepted_selection"]["experiment_id"],
            "accepted_input_identity": bundle["identity"],
            "source_sha256": bundle["source_sha256"],
            "history_identity": bundle["history_identity"],
            "config": cfg,
            "selected_settings": bundle["selected_settings"],
            "scientific_provenance": provenance,
            "original_history_producer": bundle["original_history_producer"],
            "final_test_scored": False,
            "fixture": bool(cfg.get("fixture")),
        }
        atomic_json(root / "accepted_inputs.json", bundle)
        atomic_json(root / "final_freeze.json", freeze)
        publish_checkpoint(
            root,
            "freeze_completion.json",
            sid,
            ["accepted_inputs.json", "final_freeze.json"],
            {
                "status": "passed",
                "accepted_historical_evidence": bundle["prior_verification"],
                "final_population_accessed": False,
                "pre_score_policies_fixed": True,
            },
        )
    if not index or index["primary_scientific_id"] != sid:
        history = index.get("unexposed_supersessions", []) if index else []
        if index:
            history = [
                *history,
                {
                    "scientific_id": index["primary_scientific_id"],
                    "reason": migration_reason,
                    "timestamp_utc": utc_now(),
                },
            ]
        atomic_json(
            index_path,
            {
                "schema_version": 1,
                "parent_selection_id": cfg["accepted_selection"]["experiment_id"],
                "primary_scientific_id": sid,
                "freeze_sha256": file_hash(root / "final_freeze.json"),
                "unexposed_supersessions": history,
            },
        )
    atomic_json(root / "input_paths.json", bundle["paths"])
    return root, freeze


def execution_paths(root, bundle):
    # Resolve current input locations and recheck their saved checksums.
    paths = read_json(Path(root) / "input_paths.json")
    for role, content_role in [
        ("source", "source"),
        ("history_manifest", "history_manifest"),
        ("preparation_manifest", "preparation_manifest"),
    ]:
        if file_hash(paths[role]) != bundle["files"][content_role]:
            raise WorkflowError(
                "Immutable input changed: " + role, 3, "input_integrity"
            )
    hm = validate_manifest(paths["history_manifest"], bundle["history_identity"])
    if file_hash(paths["table"]) != hm["artifacts"][hm["history_table"]]:
        raise WorkflowError(
            "History table differs from accepted bytes", 3, "input_integrity"
        )
    return paths


def stage_identity(freeze, kind, stage):
    # Derive a stage-specific identity from the frozen experiment.
    return hash_object(
        {"scientific_id": freeze["scientific_id"], "kind": kind, "stage": stage}
    )


def namespace(root, kind):
    # Keep the primary run and its reproducibility replay in separate directories.
    if kind not in ["primary", "reproducibility_replay"]:
        raise WorkflowError("Unknown execution kind", 2, "invalid_kind")
    return Path(root) if kind == "primary" else Path(root) / "replay"


def worker_context(req, stage, saved_only=False):
    # Load only the manifest-bound data and settings required by this worker.
    root = Path(req["run"]).resolve()
    freeze, bundle = load_frozen(root)
    if not saved_only:
        require_scientific_runtime(freeze)
    kind = req["kind"]
    base = namespace(root, kind)
    attempt = Path(req["attempt"]).resolve()
    expected_parent = (
        Path(req["report_directory"]).resolve() / "bootstrap_attempts"
        if saved_only
        else base / stage / "attempts"
    )
    if (
        attempt.parent != expected_parent.resolve()
        or req["freeze_hash"] != hash_object(freeze)
        or req["stage"] != stage
    ):
        raise WorkflowError(
            "Worker request is not bound to an owned frozen attempt",
            2,
            "request_identity",
        )
    import os

    ownership = read_json(attempt / "worker_ownership.json")
    lock = read_json(lineage_directory(root.parent, freeze["config"]) / "run.lock")
    own = process_identity()
    if (
        ownership.get("phase") != "released"
        or ownership.get("worker") != own
        or ownership.get("process_group") != os.getpgrp()
        or any(
            lock.get(k) != ownership["supervisor"].get(k)
            for k in ["host", "pid", "created"]
        )
    ):
        raise WorkflowError(
            "Scientific worker lacks durable owned lineage execution",
            2,
            "request_ownership",
        )
    return root, freeze, bundle, execution_paths(root, bundle), attempt


def fit_worker(req):
    import time, gc
    import numpy as np
    import pandas as pd
    import pyarrow.dataset as ds
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    from .transformations import RepresentationTransform
    from .models import serializable
    from .final_splits import read_training, population_record, source_accounting
    from .final_statistics import training_statistics

    # Fit the frozen model on eligible pretest observations only.
    worker_start = time.monotonic()
    root, freeze, bundle, paths, out = worker_context(req, "refit")
    cfg = freeze["config"]
    settings = freeze["selected_settings"]
    features = settings["features"]
    batch_size = cfg["resources"]["batch_rows"]
    loading_start = time.monotonic()

    # Derive population checks and thresholds before creating the feature matrix.
    meta = read_training(paths["table"], cfg)
    pop = population_record(meta, cfg, training=True)
    pop["exclusions"] = source_accounting(
        paths["target_eligibility"], cfg, meta, training=True
    )
    statistics = training_statistics(meta, cfg)
    keys = meta[["STATION", "target_date"]].copy()
    n = len(meta)
    del meta
    gc.collect()

    # Use an owned memory-mapped feature array to limit resident memory.
    scratch = out / "training_features.npy"
    x = np.lib.format.open_memmap(
        scratch, mode="w+", dtype="float32", shape=(n, len(features))
    )
    y = np.empty(n, dtype="float32")
    offset = 0
    split = cfg["split"]

    # Filter feature batches to the declared pretest target dates.
    predicate = (ds.field("target_date") >= pd.Timestamp(split["training_start"])) & (
        ds.field("target_date") <= pd.Timestamp(split["training_target_end"])
    )
    columns = list(dict.fromkeys(["STATION", "target_date", "target_tmax", *features]))
    try:
        scanner = ds.dataset(paths["table"], format="parquet").scanner(
            columns=columns, filter=predicate, batch_size=batch_size, use_threads=False
        )

        # Load eligible training batches in their recorded order.
        for batch in scanner.to_batches():
            frame = batch.to_pandas()
            frame = frame.loc[np.isfinite(frame.TMAX)].reset_index(drop=True)
            stop = offset + len(frame)
            if stop > n or not frame[["STATION", "target_date"]].equals(
                keys.iloc[offset:stop].reset_index(drop=True)
            ):
                raise WorkflowError(
                    "Streaming training rows differ from frozen training keys",
                    5,
                    "training_identity",
                )
            values = frame[features].to_numpy(dtype="float32")
            if np.isinf(values).any() or not np.isfinite(frame.target_tmax).all():
                raise WorkflowError("Invalid training values", 5, "training_values")
            x[offset:stop] = values
            y[offset:stop] = frame.target_tmax.to_numpy(dtype="float32")
            offset = stop
        if offset != n:
            raise WorkflowError(
                "Training stream count mismatch", 5, "training_identity"
            )
        del keys, scanner, frame, values
        gc.collect()
        x.flush()
        load_seconds = time.monotonic() - loading_start
        start = time.monotonic()
        transform = RepresentationTransform(settings["representation"]).fit(x, features)
        # This selected native representation has the same ordered dimensions;
        # applying its empty-column policy in place avoids a second full array.
        if transform.output_names_ != features:
            raise WorkflowError("Selected representation changed feature dimensions")
        for lo in range(0, n, batch_size):
            x[lo : lo + batch_size] = transform.transform(x[lo : lo + batch_size])
        x.flush()
        transform_seconds = time.monotonic() - start
        model = HistGradientBoostingRegressor(
            **settings["boosting"], categorical_features=None
        )
        params = serializable(model.get_params())
        atomic_json(
            out / "resolved_parameters.json",
            {"parameters": params, "recorded_before_fit": True},
        )
        start = time.monotonic()

        # Fit the frozen estimator without tuning against final-test observations.
        model.fit(x, y)
        model_seconds = time.monotonic() - start
        probe_rows = min(batch_size, n)
        start = time.monotonic()
        probe = model.predict(transform.transform(x[:probe_rows]))
        probe_seconds = time.monotonic() - start
        if not np.isfinite(probe).all():
            raise WorkflowError(
                "Nonfinite pretest timing probe", 5, "prediction_validation"
            )
        fitted = {
            "schema_version": 1,
            "scientific_id": freeze["scientific_id"],
            "kind": req["kind"],
            "model": model,
            "transform": transform,
            "features": features,
            "scientific_package_versions": freeze["scientific_provenance"][
                "environment"
            ]["packages"],
            "training_key_sha256": pop["key_sha256"],
        }

        # Persist the fitted transform and estimator for a separate scoring stage.
        joblib.dump(fitted, out / "pipeline.joblib", compress=3)
        atomic_json(out / "training_population.json", pop)
        atomic_json(out / "training_thresholds.json", statistics["thresholds"])
        atomic_json(out / "representative_stations.json", statistics["representatives"])
        upper = bundle["source_audit"]["forecast_examples"]
        startup = loading_start - worker_start
        estimated_score = (
            load_seconds * upper / n + probe_seconds * upper / probe_rows + startup
        )
        metadata = {
            "schema_version": 1,
            "training_only": True,
            "training_rows": n,
            "training_key_sha256": pop["key_sha256"],
            "actual_training_min": pop["actual_min"],
            "actual_training_max": pop["actual_max"],
            "features": features,
            "transformed_features": transform.output_names_,
            "transform": transform.metadata(),
            "parameters": params,
            "load_seconds": load_seconds,
            "transform_seconds": transform_seconds,
            "model_fit_seconds": model_seconds,
            "fit_seconds": transform_seconds + model_seconds,
            "probe": {
                "rows": probe_rows,
                "seconds": probe_seconds,
                "source_row_upper_bound": upper,
                "input_read_estimate_seconds": load_seconds * upper / n,
                "prediction_estimate_seconds": probe_seconds * upper / probe_rows,
                "startup_seconds": startup,
                "estimated_score_worker_seconds": estimated_score,
                "training_error_evaluated": False,
            },
            "source_sha256": freeze["source_sha256"],
            "history_identity": freeze["history_identity"],
            "availability": cfg["availability"],
            "pipeline_sha256": file_hash(out / "pipeline.joblib"),
        }
        atomic_json(out / "fit_metadata.json", metadata)
        require_scientific_runtime(freeze)
        execution_paths(root, bundle)
    finally:
        del x, y
        gc.collect()
        if scratch.exists():
            scratch.unlink()


def resource_checks(resource, cfg, stage):
    # Verify saved measurements against the declared execution limits.
    limits = worker_resources(cfg, stage)
    if (
        resource.get("termination_reason") is not None
        or resource.get("returncode") != 0
    ):
        raise WorkflowError(
            "Worker did not complete within resource policy", 4, "resource_limit"
        )
    if (
        resource.get("sampled_peak_rss_bytes") is None
        or resource["sampled_peak_rss_bytes"] > limits["max_tree_rss_bytes"]
        or resource["elapsed_seconds"] > limits["max_cell_seconds"]
    ):
        raise WorkflowError("Required resource measurement failed", 4, "resource_limit")
    preflight = resource.get("preflight") or {}
    for actual, limit in [
        ("available_memory_bytes", "min_available_memory_bytes"),
        ("free_staging_bytes", "min_free_staging_bytes"),
    ]:
        if preflight.get(actual) is None or preflight[actual] < limits[limit]:
            raise WorkflowError("Resource preflight did not pass", 4, "resource_limit")
    if not preflight.get("checked_staging_path"):
        raise WorkflowError(
            "Missing actual staging filesystem evidence", 4, "resource_limit"
        )
    return {
        "status": "passed",
        "stage": stage,
        "sampled_tree_rss_bytes": resource["sampled_peak_rss_bytes"],
    }


FIT_FILES = [
    "request.json",
    "resolved_parameters.json",
    "training_population.json",
    "training_thresholds.json",
    "representative_stations.json",
    "fit_metadata.json",
    "pipeline.joblib",
    "resources.json",
    "projection.json",
]


def verify_fit(root, attempt, kind, inspect_model=True):
    import joblib
    from .final_splits import read_training, population_record, source_accounting
    from .final_statistics import training_statistics

    # Independently check the completed fit and its training-only metadata.
    root = Path(root)
    attempt = Path(attempt)
    freeze, bundle = load_frozen(root)
    cfg = freeze["config"]
    paths = execution_paths(root, bundle)
    resource_checks(read_json(attempt / "resources.json"), cfg, "refit")
    frame = read_training(paths["table"], cfg)
    pop = population_record(frame, cfg, True)
    pop["exclusions"] = source_accounting(paths["target_eligibility"], cfg, frame, True)
    expected = training_statistics(frame, cfg)
    if (
        read_json(attempt / "training_population.json") != pop
        or read_json(attempt / "training_thresholds.json") != expected["thresholds"]
        or read_json(attempt / "representative_stations.json")
        != expected["representatives"]
    ):
        raise WorkflowError(
            "Training population/statistics cannot be independently reproduced",
            5,
            "fit_verification",
        )
    fit = read_json(attempt / "fit_metadata.json")
    resolved = read_json(attempt / "resolved_parameters.json")
    if (
        fit["training_only"] is not True
        or fit["training_rows"] != pop["n"]
        or fit["training_key_sha256"] != pop["key_sha256"]
        or fit["actual_training_max"] >= cfg["split"]["first_issue_day"]
    ):
        raise WorkflowError("Fit training-only identity failed", 5, "fit_verification")
    if (
        fit["features"] != freeze["selected_settings"]["features"]
        or fit["transformed_features"] != fit["features"]
        or fit["parameters"] != resolved["parameters"]
        or resolved.get("recorded_before_fit") is not True
    ):
        raise WorkflowError(
            "Fit feature/parameter identity failed", 5, "fit_verification"
        )
    if fit["pipeline_sha256"] != file_hash(attempt / "pipeline.joblib"):
        raise WorkflowError("Fitted binary changed", 5, "fit_verification")
    if inspect_model:
        fitted = joblib.load(attempt / "pipeline.joblib")
        from .models import serializable

        if (
            fitted["scientific_id"] != freeze["scientific_id"]
            or fitted["kind"] != kind
            or fitted["training_key_sha256"] != pop["key_sha256"]
            or fitted["scientific_package_versions"]
            != freeze["scientific_provenance"]["environment"]["packages"]
            or serializable(fitted["model"].get_params()) != fit["parameters"]
            or fitted["transform"].metadata() != fit["transform"]
        ):
            raise WorkflowError(
                "Trusted pipeline disagrees with fit metadata", 5, "fit_verification"
            )
    for k, v in freeze["selected_settings"]["boosting"].items():
        if fit["parameters"].get(k) != v:
            raise WorkflowError(
                "Selected boosting setting changed: " + k, 5, "fit_verification"
            )
    if fit["parameters"].get("categorical_features") is not None:
        raise WorkflowError(
            "Categorical identifiers were enabled", 5, "fit_verification"
        )
    projection = read_json(attempt / "projection.json")
    if (
        projection["passed"] is not True
        or projection["projected_seconds"]
        > cfg["resources"]["max_projected_scientific_seconds"]
    ):
        raise WorkflowError(
            "Primary plus replay projection exceeds declared budget",
            4,
            "resource_limit",
        )
    return {
        "status": "passed",
        "training_rows": pop["n"],
        "training_key_sha256": pop["key_sha256"],
        "actual_training_max": pop["actual_max"],
        "training_statistics_recomputed": True,
        "pipeline_validated": True,
        "final_population_accessed": False,
    }


def accepted_attempt(base, stage, identity, required):
    # Return an attempt only after its completion contract is verified.
    parent = Path(base) / stage / "attempts"
    accepted = None
    history = []
    for attempt in sorted(parent.glob("*")):
        if not attempt.is_dir():
            continue
        state = recover_attempt(attempt, identity)
        history.append({"attempt": str(attempt.relative_to(base)), **state})
        if state["status"] == "completed":
            validate_checkpoint(attempt / "completion.json", identity, required)
            if accepted is not None:
                raise WorkflowError(
                    "Multiple accepted attempts for one stage", 5, "attempt_contract"
                )
            accepted = attempt
    return accepted, history


def get_fit_attempt(root, kind):
    # Find the accepted refit for the requested execution namespace.
    root = Path(root)
    freeze, _ = load_frozen(root)
    base = namespace(root, kind)
    identity = stage_identity(freeze, kind, "refit")
    validate_checkpoint(base / "fit_completion.json", identity, ["fit_reference.json"])
    reference = read_json(base / "fit_reference.json")
    attempt = (base / reference["attempt"]).resolve()
    if not attempt.is_relative_to(base.resolve()) or reference[
        "freeze_hash"
    ] != hash_object(freeze):
        raise WorkflowError(
            "Fit reference escapes frozen identity", 5, "fit_verification"
        )
    validate_checkpoint(attempt / "completion.json", identity, FIT_FILES)
    return attempt


def execute_refit(root, kind="primary"):
    import sys

    # Reuse a verified refit or create a new owned attempt with failure evidence.
    root = Path(root)
    freeze, bundle = load_frozen(root)
    cfg = freeze["config"]
    require_scientific_runtime(freeze)
    base = namespace(root, kind)
    base.mkdir(parents=True, exist_ok=True)
    identity = stage_identity(freeze, kind, "refit")

    # Reuse only a fully verified attempt with the expected stage identity.
    accepted, history = accepted_attempt(base, "refit", identity, FIT_FILES)
    reused = accepted is not None

    # Create a fresh attempt rather than overwriting failed or interrupted work.
    if accepted is None:
        parent = base / "refit/attempts"
        parent.mkdir(parents=True, exist_ok=True)
        attempt = parent / f"{len(list(parent.iterdir()))+1:04d}"
        attempt.mkdir()
        req = {
            "stage": "refit",
            "kind": kind,
            "run": str(root.resolve()),
            "attempt": str(attempt.resolve()),
            "freeze_hash": hash_object(freeze),
        }
        atomic_json(attempt / "request.json", req)
        atomic_json(
            attempt / "status.json", {"status": "running", "owner": process_identity()}
        )
        try:
            code, _, resource = supervised_worker(
                [
                    sys.executable,
                    str(ROOT / "scripts/run_final_evaluation.py"),
                    "--_worker",
                    str(attempt / "request.json"),
                ],
                cfg,
                attempt,
                "refit",
            )
            if code:
                raise WorkflowError(
                    "Refit worker failed; inspect attempt diagnostics",
                    code if code in [2, 3, 4, 5] else 5,
                    "worker_failed",
                )
            metadata = read_json(attempt / "fit_metadata.json")
            projected = (
                2 * resource["elapsed_seconds"]
                + 2 * metadata["probe"]["estimated_score_worker_seconds"]
            ) * cfg["resources"]["projection_contingency"]
            projection = {
                "projected_seconds": projected,
                "limit_seconds": cfg["resources"]["max_projected_scientific_seconds"],
                "contingency": 1.25,
                "passed": projected
                <= cfg["resources"]["max_projected_scientific_seconds"],
                "measured_primary_refit_seconds": resource["elapsed_seconds"],
                "estimated_score_worker_seconds": metadata["probe"][
                    "estimated_score_worker_seconds"
                ],
                "score_estimate_terms": metadata["probe"],
                "formula": "1.25*(2*refit_elapsed+2*estimated_score_worker)",
                "limitation": "A measured policy projection, not a runtime guarantee; no final population read.",
            }
            atomic_json(attempt / "projection.json", projection)
            require_scientific_runtime(freeze)
            checks = verify_fit(root, attempt, kind)
            publish_checkpoint(attempt, "completion.json", identity, FIT_FILES, checks)
            atomic_json(attempt / "status.json", {"status": "completed"})
            accepted = attempt
        except BaseException as e:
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
                },
            )
            raise
    else:
        checks = verify_fit(root, accepted, kind)

    # Publish refit acceptance only after independent scientific verification.
    if not (base / "fit_completion.json").exists():
        atomic_json(
            base / "fit_reference.json",
            {
                "attempt": str(accepted.relative_to(base)),
                "freeze_hash": hash_object(freeze),
                "pipeline_sha256": file_hash(accepted / "pipeline.joblib"),
                "kind": kind,
            },
        )
        publish_checkpoint(
            base,
            "fit_completion.json",
            identity,
            [
                "fit_reference.json",
                str((accepted / "completion.json").relative_to(base)),
            ],
            checks,
        )
    get_fit_attempt(root, kind)
    return {
        "attempt": str(accepted),
        "reused": reused,
        "training": read_json(accepted / "training_population.json"),
        "projection": read_json(accepted / "projection.json"),
        "attempt_history": history,
    }


def read_exposures(lineage):
    import json

    # Validate the append-only final-test exposure chain.
    path = Path(lineage) / "exposures.jsonl"
    if not path.exists():
        return []
    events = []
    previous = None
    last = {}
    bindings = {}
    try:

        # Verify every event's sequence, previous hash, and state transition.
        for line in path.read_text().splitlines():
            event = json.loads(line)
            digest = event.pop("event_sha256")
            if (
                event["sequence"] != len(events) + 1
                or event["previous_sha256"] != previous
                or hash_object(event) != digest
            ):
                raise ValueError("chain")
            eid = event["exposure_id"]
            old = last.get(eid)
            state = event["state"]
            phase = old["state"] if old else None
            if old:
                for k in [
                    "scientific_id",
                    "parent_selection_id",
                    "freeze_hash",
                    "fit_hash",
                    "source_sha256",
                    "history_identity",
                    "boundaries",
                    "kind",
                    "primary_exposure_id",
                ]:
                    if event[k] != old[k]:
                        raise ValueError("mutable exposure identity: " + k)
            elif state != "reserved":
                raise ValueError("missing reservation")
            if event["kind"] not in ["primary", "reproducibility_replay"]:
                raise ValueError("kind")
            if state == "reserved":
                if (
                    phase not in [None, "failed", "interrupted", "possibly_exposed"]
                    or event["population_status"] != "pending"
                    or event["population_hash"] is not None
                ):
                    raise ValueError("reservation ordering")
            elif state == "population_bound":
                if (
                    phase != "reserved"
                    or event["population_status"] != "verified"
                    or not event["population_hash"]
                ):
                    raise ValueError("binding ordering")
                if eid in bindings and bindings[eid] != event["population_hash"]:
                    raise ValueError("retry population changed")
                bindings[eid] = event["population_hash"]
            elif state == "running":
                if (
                    phase != "population_bound"
                    or event["population_hash"] != bindings[eid]
                ):
                    raise ValueError("running ordering")
            elif state == "completed":
                if (
                    phase != "running"
                    or event["population_hash"] != bindings[eid]
                    or event.get("verification_status") != "passed"
                    or not event.get("verification_sha256")
                ):
                    raise ValueError("completion ordering")
            elif state in ["failed", "interrupted", "possibly_exposed"]:
                if phase not in ["reserved", "population_bound", "running"]:
                    raise ValueError("failure ordering")
            else:
                raise ValueError("unknown state")
            event["event_sha256"] = digest
            events.append(event)
            previous = digest
            last[eid] = event
    except (ValueError, KeyError, TypeError) as e:
        raise WorkflowError(
            "Invalid/incomplete final exposure journal: " + str(e),
            5,
            "exposure_integrity",
        ) from e
    return events


def _write_exposure(lineage, event):
    import os
    from .artifacts import canonical

    # Append an exposure event linked to the preceding event's hash.
    lineage = Path(lineage)
    lineage.mkdir(parents=True, exist_ok=True)
    events = read_exposures(lineage)
    value = {
        **{
            k: v
            for k, v in event.items()
            if k not in ["sequence", "previous_sha256", "timestamp_utc", "event_sha256"]
        },
        "schema_version": 1,
        "sequence": len(events) + 1,
        "previous_sha256": events[-1]["event_sha256"] if events else None,
        "timestamp_utc": utc_now(),
    }
    value["event_sha256"] = hash_object(value)
    fd = os.open(
        lineage / "exposures.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600
    )
    with os.fdopen(fd, "ab") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    read_exposures(lineage)
    return value


def exposure_event(lineage, eid):
    # Find the latest event for the requested exposure reservation.
    events = [e for e in read_exposures(lineage) if e["exposure_id"] == eid]
    if not events:
        raise WorkflowError(
            "Missing durable final exposure reservation", 5, "exposure_required"
        )
    return events[-1]


def require_exposure(lineage, eid, freeze_hash, states):
    # Require an existing reservation with the expected identity and state.
    e = exposure_event(lineage, eid)
    if e["freeze_hash"] != freeze_hash or e["state"] not in states:
        raise WorkflowError(
            "Final access is not authorized by the required exposure state",
            5,
            "exposure_required",
        )
    if e["state"] == "reserved" and (
        e["population_hash"] is not None or e["population_status"] != "pending"
    ):
        raise WorkflowError(
            "Pending exposure has a premature binding", 5, "exposure_integrity"
        )
    if e["state"] in ["population_bound", "running", "completed"] and (
        not e["population_hash"] or e["population_status"] != "verified"
    ):
        raise WorkflowError(
            "Final scoring lacks verified population binding", 5, "exposure_integrity"
        )
    return e


def reserve_exposure(lineage, freeze, fit_hash, kind, primary_exposure_id=None):
    import uuid

    # Reserve final-test access before reading any evaluation population.
    if kind not in ["primary", "reproducibility_replay"]:
        raise WorkflowError("Invalid exposure kind", 2, "invalid_kind")
    events = read_exposures(lineage)
    digest = hash_object(freeze)
    if any(
        e["scientific_id"] != freeze["scientific_id"] or e["freeze_hash"] != digest
        for e in events
    ):
        raise WorkflowError(
            "A different primary has already exposed this selection",
            2,
            "exposed_lineage",
        )
    if kind == "reproducibility_replay":
        primary = (
            exposure_event(lineage, primary_exposure_id)
            if primary_exposure_id
            else None
        )
        if (
            not primary
            or primary["kind"] != "primary"
            or primary["state"] != "completed"
        ):
            raise WorkflowError(
                "Replay requires a linked accepted primary exposure",
                5,
                "replay_prerequisite",
            )
    same = [e for e in events if e["kind"] == kind]
    if same:
        last = same[-1]
        if (
            last["fit_hash"] != fit_hash
            or last["primary_exposure_id"] != primary_exposure_id
        ):
            raise WorkflowError(
                "Identical retry cannot change its fitted pipeline or linkage",
                2,
                "identity_mismatch",
            )
        if last["state"] == "completed":
            return last["exposure_id"]
        if last["state"] not in ["failed", "interrupted", "possibly_exposed"]:
            raise WorkflowError(
                "Active exposure must be safely reconciled before retry",
                2,
                "active_exposure",
            )
    eid = same[0]["exposure_id"] if same else uuid.uuid4().hex
    _write_exposure(
        lineage,
        {
            "exposure_id": eid,
            "attempt_id": uuid.uuid4().hex,
            "kind": kind,
            "primary_exposure_id": primary_exposure_id,
            "retry_of_attempt": same[-1]["attempt_id"] if same else None,
            "scientific_id": freeze["scientific_id"],
            "parent_selection_id": freeze["parent_selection_id"],
            "freeze_hash": digest,
            "fit_hash": fit_hash,
            "source_sha256": freeze["source_sha256"],
            "history_identity": freeze["history_identity"],
            "boundaries": freeze["config"]["split"],
            "state": "reserved",
            "population_status": "pending",
            "population_hash": None,
        },
    )
    return eid


def bind_exposure(lineage, eid, population):
    # Bind a reservation to the exact frozen evaluation keys.
    event = exposure_event(lineage, eid)
    require_exposure(lineage, eid, event["freeze_hash"], ["reserved"])
    if (
        type(population.get("scored_rows")) is not int
        or population["scored_rows"] < 1
        or not population.get("key_sha256")
    ):
        raise WorkflowError(
            "Cannot bind an empty/unverified final population", 5, "exposure_integrity"
        )
    digest = hash_object({k: population[k] for k in ["key_sha256", "scored_rows"]})
    previous = [
        e["population_hash"]
        for e in read_exposures(lineage)
        if e["exposure_id"] == eid and e["state"] == "population_bound"
    ]
    if any(p != digest for p in previous):
        raise WorkflowError("Retry population changed", 5, "exposure_integrity")
    return _write_exposure(
        lineage,
        {
            **event,
            "state": "population_bound",
            "population_status": "verified",
            "population_hash": digest,
        },
    )


def append_exposure(lineage, eid, state, verification=None):
    # Record a validated transition in the exposure lifecycle.
    event = exposure_event(lineage, eid)
    if state == "running":
        require_exposure(lineage, eid, event["freeze_hash"], ["population_bound"])
    elif state == "completed":
        require_exposure(lineage, eid, event["freeze_hash"], ["running"])
        require_passed(verification)
    elif state in ["failed", "interrupted", "possibly_exposed"]:
        require_exposure(
            lineage,
            eid,
            event["freeze_hash"],
            ["reserved", "population_bound", "running"],
        )
    else:
        raise WorkflowError("Invalid exposure transition", 5, "exposure_integrity")
    return _write_exposure(
        lineage,
        {
            **event,
            "state": state,
            **(
                {
                    "verification_status": "passed",
                    "verification_sha256": hash_object(verification),
                }
                if state == "completed"
                else {}
            ),
        },
    )


def score_worker(req):
    import time
    import joblib
    import numpy as np
    import pandas as pd
    from .final_splits import read_evaluation
    from .final_statistics import paired_summary

    # Predict with the accepted fitted model on the reserved final population.
    root, freeze, bundle, paths, out = worker_context(req, "score")
    cfg = freeze["config"]
    kind = req["kind"]
    lineage = lineage_directory(root.parent, cfg)
    digest = hash_object(freeze)
    event = require_exposure(lineage, req["exposure_id"], digest, ["running"])
    base = namespace(root, kind)
    fit = get_fit_attempt(root, kind)
    fit_hash = file_hash(fit / "pipeline.joblib")
    if event["kind"] != kind or event["fit_hash"] != fit_hash:
        raise WorkflowError(
            "Score worker changed pipeline/exposure", 5, "score_identity"
        )
    validate_checkpoint(
        base / "population_completion.json",
        digest,
        ["population/final_keys.parquet", "population/final_population.json"],
    )
    pop = read_json(base / "population/final_population.json")
    if pop["exposure_id"] != req["exposure_id"] or event[
        "population_hash"
    ] != hash_object({k: pop[k] for k in ["key_sha256", "scored_rows"]}):
        raise WorkflowError(
            "Worker population does not match verified binding", 5, "score_identity"
        )
    start = time.monotonic()
    fitted = joblib.load(fit / "pipeline.joblib")
    model_load = time.monotonic() - start
    if (
        fitted["scientific_id"] != freeze["scientific_id"]
        or fitted["kind"] != kind
        or fitted["features"] != freeze["selected_settings"]["features"]
        or fitted["scientific_package_versions"]
        != freeze["scientific_provenance"]["environment"]["packages"]
    ):
        raise WorkflowError(
            "Trusted pipeline schema/version mismatch", 5, "pipeline_identity"
        )
    features = fitted["features"]

    # Read the reserved final population and keep its ordered keys fixed.
    frame = read_evaluation(
        paths["table"], cfg, lineage, req["exposure_id"], digest, features
    )
    keys = pd.read_parquet(base / "population/final_keys.parquet")
    if (
        not frame[["STATION", "target_date"]].equals(keys)
        or len(frame) != pop["scored_rows"]
    ):
        raise WorkflowError("Scored population changed", 5, "score_identity")
    batch = cfg["resources"]["batch_rows"]
    prediction = np.empty(len(frame), dtype="float64")
    start = time.monotonic()

    # Score in bounded batches with the already-fitted pipeline.
    for lo in range(0, len(frame), batch):
        x = frame.iloc[lo : lo + batch][features].to_numpy(dtype="float32")
        if np.isinf(x).any():
            raise WorkflowError(
                "Nonfinite predictor in accepted history", 5, "prediction_validation"
            )
        prediction[lo : lo + batch] = fitted["model"].predict(
            fitted["transform"].transform(x)
        )
    elapsed = time.monotonic() - start
    if not np.isfinite(prediction).all():
        raise WorkflowError("Nonfinite final predictions", 5, "prediction_validation")
    paired = (
        frame[["STATION", "DATE", "target_date", "target_tmax", "TMAX"]]
        .rename(columns={"TMAX": "current_tmax"})
        .copy()
    )
    paired["selected_prediction"] = prediction
    paired["persistence_prediction"] = paired.current_tmax.to_numpy(dtype="float64")
    for method in ["selected", "persistence"]:
        paired[method + "_signed_error"] = paired[method + "_prediction"].to_numpy(
            dtype="float64"
        ) - paired.target_tmax.to_numpy(dtype="float64")
    thresholds = read_json(fit / "training_thresholds.json")
    summary = paired_summary(paired, cfg, pop["station_universe"], thresholds)
    paired.to_parquet(out / "predictions.parquet", index=False)
    atomic_json(out / "metrics.json", summary)
    atomic_json(
        out / "score_metadata.json",
        {
            "schema_version": 1,
            "scientific_id": freeze["scientific_id"],
            "kind": kind,
            "freeze_hash": digest,
            "fit_hash": fit_hash,
            "exposure_id": req["exposure_id"],
            "population_hash": event["population_hash"],
            "key_sha256": pop["key_sha256"],
            "scored_rows": len(paired),
            "model_fixed": True,
            "fit_calls": 0,
            "raw_feature_count": len(features),
            "transformed_feature_count": len(fitted["transform"].output_names_),
            "model_load_seconds": model_load,
            "predict_seconds": elapsed,
            "availability": cfg["availability"],
        },
    )
    if file_hash(fit / "pipeline.joblib") != fit_hash:
        raise WorkflowError(
            "Fixed pipeline changed during prediction", 5, "pipeline_identity"
        )
    require_scientific_runtime(freeze)
    execution_paths(root, bundle)


SCORE_FILES = [
    "request.json",
    "predictions.parquet",
    "metrics.json",
    "score_metadata.json",
    "resources.json",
]


def get_score_attempt(root, kind="primary"):
    # Find and validate the accepted scoring attempt.
    root = Path(root)
    freeze, _ = load_frozen(root)
    base = namespace(root, kind)
    identity = stage_identity(freeze, kind, "score")
    validate_checkpoint(
        base / "score_completion.json", identity, ["score_reference.json"]
    )
    reference = read_json(base / "score_reference.json")
    attempt = (base / reference["attempt"]).resolve()
    if not attempt.is_relative_to(base.resolve()) or reference[
        "freeze_hash"
    ] != hash_object(freeze):
        raise WorkflowError("Score reference differs from freeze", 5, "score_identity")
    validate_checkpoint(attempt / "completion.json", identity, SCORE_FILES)
    return attempt


def verify_score(root, attempt, kind, eid):
    import numpy as np
    import pandas as pd
    from .final_splits import read_evaluation, source_accounting
    from .final_statistics import paired_summary, compare_evidence

    # Recompute scientific checks from saved predictions without refitting.
    root = Path(root)
    attempt = Path(attempt)
    freeze, bundle = load_frozen(root)
    cfg = freeze["config"]
    base = namespace(root, kind)
    paths = execution_paths(root, bundle)
    lineage = lineage_directory(root.parent, cfg)
    digest = hash_object(freeze)
    event = require_exposure(lineage, eid, digest, ["running", "completed"])
    fit = get_fit_attempt(root, kind)
    fit_hash = file_hash(fit / "pipeline.joblib")
    if event["kind"] != kind or event["fit_hash"] != fit_hash:
        raise WorkflowError(
            "Score/exposure fitted identity differs", 5, "score_verification"
        )
    validate_checkpoint(
        base / "population_completion.json",
        digest,
        ["population/final_keys.parquet", "population/final_population.json"],
    )
    pop = read_json(base / "population/final_population.json")
    keys = pd.read_parquet(base / "population/final_keys.parquet")
    population_hash = hash_object({k: pop[k] for k in ["key_sha256", "scored_rows"]})
    if (
        event["population_hash"] != population_hash
        or pop["freeze_hash"] != digest
        or pop["exposure_id"] != eid
        or pop["fit_hash"] != fit_hash
    ):
        raise WorkflowError(
            "Score/exposure population differs", 5, "score_verification"
        )
    frame = pd.read_parquet(attempt / "predictions.parquet")
    source = read_evaluation(paths["table"], cfg, lineage, eid, digest)
    if (
        not frame[["STATION", "target_date"]].equals(keys)
        or not source[["STATION", "target_date"]].equals(keys)
        or len(frame) != pop["scored_rows"]
    ):
        raise WorkflowError(
            "Final prediction keys/count differ from original population",
            5,
            "score_verification",
        )
    if (
        not frame.DATE.equals(source.DATE)
        or not np.array_equal(frame.target_tmax, source.target_tmax)
        or not np.array_equal(frame.current_tmax, source.TMAX)
    ):
        raise WorkflowError(
            "Predictions contain substituted labels/current temperatures",
            5,
            "score_verification",
        )
    compare_evidence(
        pop["exclusions"],
        source_accounting(paths["target_eligibility"], cfg, source, False),
        "exclusions",
    )
    coverage = pd.read_parquet(paths["coverage"])
    sp = cfg["split"]
    universe = sorted(
        coverage.loc[
            coverage.year.between(
                int(sp["evaluation_start"][:4]), int(sp["evaluation_end"][:4])
            ),
            "STATION",
        ]
        .astype(str)
        .unique()
    )
    if universe != pop["station_universe"]:
        raise WorkflowError(
            "Station universe differs from source coverage", 5, "score_verification"
        )
    actual = paired_summary(
        frame, cfg, universe, read_json(fit / "training_thresholds.json")
    )
    compare_evidence(read_json(attempt / "metrics.json"), actual, "paired_metrics")
    metadata = read_json(attempt / "score_metadata.json")
    wanted = {
        "scientific_id": freeze["scientific_id"],
        "kind": kind,
        "freeze_hash": digest,
        "fit_hash": fit_hash,
        "exposure_id": eid,
        "population_hash": population_hash,
        "key_sha256": actual["key_sha256"],
        "scored_rows": actual["n"],
        "model_fixed": True,
        "fit_calls": 0,
        "raw_feature_count": len(freeze["selected_settings"]["features"]),
        "transformed_feature_count": len(freeze["selected_settings"]["features"]),
    }
    for k, value in wanted.items():
        compare_evidence(metadata.get(k), value, "score_metadata." + k)
    resource_checks(read_json(attempt / "resources.json"), cfg, "score")
    return {
        "status": "passed",
        "n": actual["n"],
        "key_sha256": actual["key_sha256"],
        "exposure_id": eid,
        "population_hash": population_hash,
        "labels_current_values_and_signed_errors": "passed",
        "all_groups_and_extremes": "passed",
        "fixed_model": "passed",
        "resource_gate": "passed",
    }


def execute_score(root, kind="primary", primary_exposure_id=None):
    import sys
    from .final_splits import materialize_population

    # Coordinate reserved scoring, verification, and attempt recovery.
    root = Path(root)
    freeze, bundle = load_frozen(root)
    cfg = freeze["config"]
    base = namespace(root, kind)
    require_scientific_runtime(freeze)
    lineage = lineage_directory(root.parent, cfg)
    fit = get_fit_attempt(root, kind)

    # Bind final scoring to the exact accepted fitted pipeline.
    fit_hash = file_hash(fit / "pipeline.joblib")
    identity = stage_identity(freeze, kind, "score")
    accepted, history = accepted_attempt(base, "score", identity, SCORE_FILES)
    if (base / "score_completion.json").exists():
        attempt = get_score_attempt(root, kind)
        eid = read_json(attempt / "score_metadata.json")["exposure_id"]

        # Require a completed exposure before reusing the accepted score.
        require_exposure(lineage, eid, hash_object(freeze), ["completed"])
        require_passed(verify_score(root, attempt, kind, eid))
        return {
            "attempt": str(attempt),
            "exposure_id": eid,
            "reused": True,
            "attempt_history": history,
        }

    # Inspect prior exposure history before authorizing another scoring attempt.
    same = [e for e in read_exposures(lineage) if e["kind"] == kind]
    if accepted is not None:
        eid = read_json(accepted / "score_metadata.json")["exposure_id"]
        event = exposure_event(lineage, eid)
        if event["state"] not in ["running", "completed"]:
            raise WorkflowError(
                "Accepted prediction attempt has an inconsistent exposure; preserve for reconciliation",
                5,
                "exposure_integrity",
            )
        checks = require_passed(verify_score(root, accepted, kind, eid))
        if event["state"] == "running":
            append_exposure(lineage, eid, "completed", checks)
        reused = True
    else:
        if same and same[-1]["state"] == "completed":
            raise WorkflowError(
                "Completed exposure lacks accepted predictions; do not rescore",
                5,
                "score_verification",
            )
        if same and same[-1]["state"] in ["reserved", "population_bound", "running"]:
            # accepted_attempt already proved every incomplete worker/group stopped.
            append_exposure(
                lineage,
                same[-1]["exposure_id"],
                (
                    "possibly_exposed"
                    if same[-1]["state"] != "reserved"
                    else "interrupted"
                ),
            )
        eid = reserve_exposure(lineage, freeze, fit_hash, kind, primary_exposure_id)
        attempt = None
        try:
            pop = materialize_population(bundle, cfg, root, lineage, eid, kind)
            bind_exposure(lineage, eid, pop)
            append_exposure(lineage, eid, "running")
            parent = base / "score/attempts"
            parent.mkdir(parents=True, exist_ok=True)
            attempt = parent / f"{len(list(parent.iterdir()))+1:04d}"
            attempt.mkdir()
            req = {
                "stage": "score",
                "kind": kind,
                "run": str(root.resolve()),
                "attempt": str(attempt.resolve()),
                "freeze_hash": hash_object(freeze),
                "exposure_id": eid,
                "exposure_attempt_id": exposure_event(lineage, eid)["attempt_id"],
            }
            atomic_json(attempt / "request.json", req)
            atomic_json(
                attempt / "status.json",
                {"status": "running", "owner": process_identity()},
            )
            code, _, _ = supervised_worker(
                [
                    sys.executable,
                    str(ROOT / "scripts/run_final_evaluation.py"),
                    "--_worker",
                    str(attempt / "request.json"),
                ],
                cfg,
                attempt,
                "score",
            )
            if code:
                raise WorkflowError(
                    "Score worker failed; inspect attempt diagnostics",
                    code if code in [2, 3, 4, 5] else 5,
                    "worker_failed",
                )
            require_scientific_runtime(freeze)
            checks = require_passed(verify_score(root, attempt, kind, eid))
            publish_checkpoint(
                attempt, "completion.json", identity, SCORE_FILES, checks
            )
            atomic_json(attempt / "status.json", {"status": "completed"})
            accepted = attempt
            append_exposure(lineage, eid, "completed", checks)
            reused = False
        except BaseException as e:
            event = exposure_event(lineage, eid)
            if event["state"] != "completed":
                if (
                    attempt is not None
                    and (attempt / "completion.json").exists()
                    and event["state"] == "running"
                ):
                    checks = read_json(attempt / "completion_verification.json")
                    append_exposure(lineage, eid, "completed", require_passed(checks))
                else:
                    append_exposure(
                        lineage,
                        eid,
                        (
                            "interrupted"
                            if isinstance(e, KeyboardInterrupt)
                            or getattr(e, "code", 0) in [130, 143]
                            else "failed"
                        ),
                    )
                    if attempt is not None:
                        atomic_json(
                            attempt / "status.json",
                            {
                                "status": "failed",
                                "error": str(e),
                                "error_code": getattr(
                                    e, "error_code", "processing_failure"
                                ),
                            },
                        )
            raise
    require_exposure(lineage, eid, hash_object(freeze), ["completed"])
    atomic_json(
        base / "score_reference.json",
        {
            "attempt": str(accepted.relative_to(base)),
            "freeze_hash": hash_object(freeze),
            "exposure_id": eid,
            "kind": kind,
        },
    )
    publish_checkpoint(
        base,
        "score_completion.json",
        identity,
        ["score_reference.json", str((accepted / "completion.json").relative_to(base))],
        checks,
    )
    publish_checkpoint(
        base,
        "completion.json",
        freeze["scientific_id"],
        ["fit_completion.json", "population_completion.json", "score_completion.json"],
        checks,
    )
    return {
        "attempt": str(accepted),
        "exposure_id": eid,
        "reused": reused,
        "attempt_history": history,
    }


def reporter_provenance(cfg):
    from .artifacts import implementation_fingerprint, environment

    # Record reporter code separately from the model's scientific identity.
    return {
        "schema_version": 1,
        "implementation_sha256": implementation_fingerprint(),
        "environment": environment(),
        "reporting_policy": cfg["reporting"],
    }


def bootstrap_worker(req):
    import time
    import pandas as pd
    from .final_statistics import daily_sufficient_statistics, bootstrap_statistics

    # Compute paired uncertainty from accepted saved predictions only.
    root, freeze, bundle, paths, out = worker_context(req, "bootstrap", saved_only=True)
    reporter = reporter_provenance(req["config"])
    if hash_object(reporter) != req["reporter_identity"]:
        raise WorkflowError(
            "Bootstrap reporter changed before execution", 2, "reporter_identity"
        )
    score = get_score_attempt(root, req["kind"])
    if file_hash(score / "predictions.parquet") != req["predictions_sha256"]:
        raise WorkflowError(
            "Bootstrap prediction identity changed", 5, "bootstrap_identity"
        )
    start = time.monotonic()
    frame = pd.read_parquet(score / "predictions.parquet")
    daily = daily_sufficient_statistics(frame, freeze["config"])
    aggregation = time.monotonic() - start
    daily.to_parquet(out / "daily_statistics.parquet", index=False)
    result = bootstrap_statistics(
        daily,
        req["config"],
        checkpoint=out / "checkpoint.json",
        aggregation_seconds=aggregation,
        input_identity={
            "predictions_sha256": req["predictions_sha256"],
            "reporter_identity": req["reporter_identity"],
        },
    )
    result.update(
        predictions_sha256=req["predictions_sha256"],
        daily_sha256=file_hash(out / "daily_statistics.parquet"),
        scientific_id=freeze["scientific_id"],
        reporter_identity=req["reporter_identity"],
    )
    atomic_json(out / "result.json", result)
    if hash_object(reporter_provenance(req["config"])) != req["reporter_identity"]:
        raise WorkflowError("Reporter changed during bootstrap", 2, "reporter_identity")


def execute_bootstrap(root, cfg, report_directory, kind="primary"):
    import sys

    # Run or resume an owned bootstrap stage without another model fit.
    root = Path(root)
    out = Path(report_directory)
    freeze, _ = load_frozen(root)
    score = get_score_attempt(root, kind)
    reporter = reporter_provenance(cfg)
    rid = hash_object(reporter)

    # Bind uncertainty estimates to the exact accepted saved predictions.
    prediction_hash = file_hash(score / "predictions.parquet")
    identity = hash_object(
        {
            "scientific_id": freeze["scientific_id"],
            "kind": kind,
            "reporter": rid,
            "predictions": prediction_hash,
            "policy": cfg["bootstrap"],
        }
    )
    accepted = None
    parent = out / "bootstrap_attempts"
    parent.mkdir(parents=True, exist_ok=True)

    # Reuse a completed bootstrap attempt only when its identity matches.
    for attempt in sorted(parent.iterdir()):
        if not attempt.is_dir():
            continue
        state = recover_attempt(attempt, identity)
        if state["status"] == "completed":
            validate_checkpoint(
                attempt / "completion.json",
                identity,
                ["request.json", "result.json", "resources.json"],
            )
            if accepted is not None:
                raise WorkflowError(
                    "Duplicate accepted bootstrap attempts", 5, "bootstrap_identity"
                )
            accepted = attempt
    if accepted is not None:
        return read_json(accepted / "result.json"), accepted
    # Resume the matching interrupted checkpoint, retaining its accepted RNG position.
    candidate = None
    for attempt in sorted(parent.iterdir()):
        if attempt.is_dir() and (attempt / "request.json").exists():
            old = read_json(attempt / "request.json")
            if (
                old.get("bootstrap_identity") == identity
                and (attempt / "checkpoint.json").exists()
            ):
                candidate = attempt
    attempt = parent / f"{len(list(parent.iterdir()))+1:04d}"
    attempt.mkdir()

    # Copy a valid partial checkpoint into the new attempt before resuming.
    if candidate is not None:
        import shutil

        shutil.copyfile(candidate / "checkpoint.json", attempt / "checkpoint.json")
    req = {
        "stage": "bootstrap",
        "kind": kind,
        "run": str(root.resolve()),
        "attempt": str(attempt.resolve()),
        "freeze_hash": hash_object(freeze),
        "config": cfg,
        "report_directory": str(out.resolve()),
        "reporter_identity": rid,
        "predictions_sha256": prediction_hash,
        "bootstrap_identity": identity,
        "resume_from": (
            str(candidate.relative_to(out)) if candidate is not None else None
        ),
    }
    atomic_json(attempt / "request.json", req)
    atomic_json(
        attempt / "status.json", {"status": "running", "owner": process_identity()}
    )
    try:
        code, _, resources = supervised_worker(
            [
                sys.executable,
                str(ROOT / "scripts/run_final_evaluation.py"),
                "--_worker",
                str(attempt / "request.json"),
            ],
            cfg,
            attempt,
            "bootstrap",
        )
        if code:
            raise WorkflowError(
                "Bootstrap worker failed",
                code if code in [2, 3, 4, 5] else 5,
                "bootstrap_worker",
            )
        resource_checks(resources, cfg, "bootstrap")
        result = read_json(attempt / "result.json")
    except BaseException as e:
        if getattr(e, "code", None) != 4:
            atomic_json(
                attempt / "status.json",
                {
                    "status": "failed",
                    "error": str(e),
                    "error_code": getattr(e, "error_code", "processing_failure"),
                },
            )
            raise
        resources = getattr(e, "record", None) or read_json(attempt / "resources.json")
        position = (
            read_json(attempt / "checkpoint.json")["next_replicate"]
            if (attempt / "checkpoint.json").exists()
            else 0
        )
        result = {
            "schema_version": 1,
            "status": "not_feasible",
            "completed_replicates": position,
            "reason": str(e),
            "resources": resources,
            "predictions_sha256": prediction_hash,
            "scientific_id": freeze["scientific_id"],
            "reporter_identity": rid,
            "additional_fits": 0,
        }
        atomic_json(attempt / "result.json", result)
    if result["status"] not in ["completed", "not_feasible"]:
        raise WorkflowError(
            "Incomplete uncertainty disposition", 5, "bootstrap_statistics"
        )

    # Publish bootstrap evidence only after the declared disposition is verified.
    publish_checkpoint(
        attempt,
        "completion.json",
        identity,
        [
            "request.json",
            "result.json",
            "resources.json",
            *(
                ["checkpoint.json", "daily_statistics.parquet"]
                if (attempt / "daily_statistics.parquet").exists()
                and (attempt / "checkpoint.json").exists()
                else []
            ),
        ],
        {
            "status": "passed",
            "scope": "uncertainty_disposition",
            "computation_status": result["status"],
            "additional_fits": 0,
        },
    )
    atomic_json(attempt / "status.json", {"status": "completed"})
    return result, attempt


def source_case_features(paths, frame, cfg, features):
    import pandas as pd

    # Read the historical inputs associated with saved diagnostic cases.
    worst = (
        frame.assign(abs_error=(frame.selected_prediction - frame.target_tmax).abs())
        .sort_values(
            ["abs_error", "STATION", "target_date"], ascending=[False, True, True]
        )
        .head(cfg["large_errors"]["count"])
    )
    filters = [
        [("STATION", "==", str(row.STATION)), ("DATE", "==", row.DATE)]
        for row in worst.itertuples()
    ]
    return pd.read_parquet(
        paths["table"], columns=["STATION", "DATE", *features], filters=filters
    )


def report_identity(root, cfg):
    # Bind diagnostic output to the score and reporter identities.
    freeze, _ = load_frozen(root)
    return hash_object(
        {"scientific_id": freeze["scientific_id"], "reporter": reporter_provenance(cfg)}
    )


def verify_diagnostics(root, cfg, out, kind="primary"):
    import numpy as np
    import pandas as pd
    from .final_statistics import (
        paired_summary,
        compare_evidence,
        diagnostic_cases,
        daily_sufficient_statistics,
        draw_calendar_indices,
        bootstrap_estimate,
        quantile_interval,
    )
    from .final_inputs import descriptive_context

    # Recalculate diagnostics and check them against their bound evidence.
    root = Path(root)
    out = Path(out)
    freeze, bundle = load_frozen(root)
    paths = execution_paths(root, bundle)
    score = get_score_attempt(root, kind)
    fit = get_fit_attempt(root, kind)
    eid = read_json(score / "score_metadata.json")["exposure_id"]
    require_passed(verify_score(root, score, kind, eid))
    frame = pd.read_parquet(score / "predictions.parquet")
    pop = read_json(namespace(root, kind) / "population/final_population.json")

    # Recompute grouped metrics from accepted predictions, not report text.
    summary = paired_summary(
        frame,
        freeze["config"],
        pop["station_universe"],
        read_json(fit / "training_thresholds.json"),
    )
    compare_evidence(read_json(out / "metrics.json"), summary, "diagnostic_metrics")
    context = {
        "groups": {
            k: summary[k]
            for k in ["years", "seasons", "stations", "mean_station_mae_c"]
        },
        **descriptive_context(paths, freeze["config"]),
    }
    compare_evidence(read_json(out / "context.json"), context, "context")
    compare_evidence(read_json(out / "extremes.json"), summary["extremes"], "extremes")

    # Rebuild diagnostic cases from their bound historical inputs.
    raw = source_case_features(
        paths, frame, cfg, freeze["selected_settings"]["features"]
    )
    cases = diagnostic_cases(
        frame,
        freeze["config"],
        read_json(fit / "representative_stations.json"),
        freeze["selected_settings"]["features"],
        raw,
    )
    compare_evidence(read_json(out / "cases.json"), cases, "cases")

    # Validate the bootstrap attempt referenced by the displayed uncertainty.
    reference = read_json(out / "bootstrap_reference.json")
    bootstrap_attempt = (out / reference["attempt"]).resolve()
    if not bootstrap_attempt.is_relative_to(out.resolve()):
        raise WorkflowError("Bootstrap reference escapes report root")
    boot_marker = validate_checkpoint(
        bootstrap_attempt / "completion.json",
        reference["identity"],
        ["request.json", "resources.json", "result.json"],
    )
    result = read_json(out / "bootstrap.json")
    compare_evidence(
        result, read_json(bootstrap_attempt / "result.json"), "bootstrap_result"
    )
    if result["status"] == "completed":
        resource_checks(
            read_json(bootstrap_attempt / "resources.json"), cfg, "bootstrap"
        )
    if (
        result["predictions_sha256"] != file_hash(score / "predictions.parquet")
        or result["additional_fits"] != 0
    ):
        raise WorkflowError(
            "Bootstrap source identity differs", 5, "diagnostic_verification"
        )
    if result["status"] == "not_feasible":
        resource = result.get("resources") or {}
        profile = result.get("profile") or {}
        if not result.get("reason") or not (
            profile.get("passed") is False
            and profile.get("projected_seconds", 0) > cfg["bootstrap"]["max_seconds"]
            or resource.get("termination_reason") is not None
        ):
            raise WorkflowError(
                "Unsupported uncertainty feasibility deferral",
                5,
                "diagnostic_verification",
            )
    elif result["status"] == "completed":
        import hashlib

        daily = daily_sufficient_statistics(frame, cfg)
        policy = cfg["bootstrap"]
        rng = np.random.Generator(np.random.PCG64(policy["seed"]))
        estimates = {k: [] for k in policy["estimands"]}
        hashes = []
        undefined = {"zero_scored_rows": 0, "zero_persistence_mae": 0}
        for _ in range(policy["replicates"]):
            indices = draw_calendar_indices(rng, len(daily), policy["block_days"])
            values = bootstrap_estimate(daily, indices)
            hashes.append(
                hashlib.sha256(indices.astype("<i8", copy=False).tobytes()).hexdigest()
            )
            for k in estimates:
                estimates[k].append(values[k])
            if values["selected_mae_c"] is None:
                undefined["zero_scored_rows"] += 1
            elif values["persistence_mae_c"] == 0:
                undefined["zero_persistence_mae"] += 1
        compare_evidence(
            result["undefined_reasons"], undefined, "bootstrap_undefined_reasons"
        )
        if (
            not result["profile"]["passed"]
            or result["profile"]["pilot_replicates"] != policy["pilot_replicates"]
            or result["profile"]["projected_seconds"] > policy["max_seconds"]
        ):
            raise WorkflowError("Completed bootstrap lacks a passing measured profile")
        compare_evidence(result["replicate_values"], estimates, "bootstrap_replicates")
        compare_evidence(result["date_draw_sha256"], hashes, "bootstrap_dates")
        compare_evidence(
            result["point_estimates"],
            bootstrap_estimate(daily, np.arange(len(daily))),
            "bootstrap_points",
        )
        for k, values in estimates.items():
            finite = [v for v in values if v is not None]
            if len(finite) / policy["replicates"] >= policy["min_valid_fraction"]:
                low, high = quantile_interval(finite, policy)
                expected = {"lower": low, "upper": high, "reason": None}
            else:
                expected = {
                    "lower": None,
                    "upper": None,
                    "reason": "insufficient_valid_replicates",
                }
            compare_evidence(
                result["intervals"][k], expected, "bootstrap_interval." + k
            )
            if result["valid_replicates"][k] != len(finite):
                raise WorkflowError("Valid bootstrap count differs")
        if (
            result["completed_replicates"] != policy["replicates"]
            or result["policy"] != policy
        ):
            raise WorkflowError("Bootstrap policy/count differs")
    else:
        raise WorkflowError(
            "Missing complete uncertainty disposition", 5, "diagnostic_verification"
        )
    return {
        "status": "passed",
        "scientific_id": freeze["scientific_id"],
        "kind": kind,
        "metrics_context_extremes_cases": "recomputed",
        "bootstrap_disposition": result["status"],
        "fits_added": 0,
        "exposures_added": 0,
    }


def summarize_final(root, cfg, reports_output, kind="primary"):
    import pandas as pd
    from .final_statistics import paired_summary, diagnostic_cases
    from .final_inputs import descriptive_context

    # Publish descriptive evidence derived from the accepted final score.
    root = Path(root)
    freeze, bundle = load_frozen(root)
    score = get_score_attempt(root, kind)
    fit = get_fit_attempt(root, kind)
    eid = read_json(score / "score_metadata.json")["exposure_id"]
    require_exposure(
        lineage_directory(root.parent, freeze["config"]),
        eid,
        hash_object(freeze),
        ["completed"],
    )
    require_passed(verify_score(root, score, kind, eid))
    out = Path(reports_output).resolve() / freeze["scientific_id"]
    if kind != "primary":
        out = out / "replay"

    # Separate diagnostic reporter identity from the frozen model identity.
    reporter = reporter_provenance(cfg)
    rid = report_identity(root, cfg)
    provenance = {
        "schema_version": 1,
        "scientific_id": freeze["scientific_id"],
        "original_refit_provenance": freeze["scientific_provenance"],
        "original_history_producer": freeze["original_history_producer"],
        "reporter": reporter,
        "report_identity": rid,
        "fits_added": 0,
        "exposures_added": 0,
    }
    if (out / "reporting_provenance.json").exists() and read_json(
        out / "reporting_provenance.json"
    ) != provenance:
        raise WorkflowError(
            "Changed reporter requires a fresh reports-output directory",
            2,
            "occupied_output",
        )
    out.mkdir(parents=True, exist_ok=True)
    if (out / "diagnostics_completion.json").exists():
        validate_checkpoint(
            out / "diagnostics_completion.json",
            rid,
            [
                "metrics.json",
                "context.json",
                "extremes.json",
                "cases.json",
                "bootstrap.json",
                "bootstrap_reference.json",
                "reporting_provenance.json",
            ],
        )
        verify_diagnostics(root, cfg, out, kind)
        return {
            "reused": True,
            "report_directory": str(out),
            "diagnostics_status": "passed",
        }
    atomic_json(out / "reporting_provenance.json", provenance)
    paths = execution_paths(root, bundle)

    # Build summaries and cases from saved predictions without fitting again.
    frame = pd.read_parquet(score / "predictions.parquet")
    pop = read_json(namespace(root, kind) / "population/final_population.json")
    summary = paired_summary(
        frame,
        freeze["config"],
        pop["station_universe"],
        read_json(fit / "training_thresholds.json"),
    )
    context = {
        "groups": {
            k: summary[k]
            for k in ["years", "seasons", "stations", "mean_station_mae_c"]
        },
        **descriptive_context(paths, freeze["config"]),
    }
    raw = source_case_features(
        paths, frame, cfg, freeze["selected_settings"]["features"]
    )
    cases = diagnostic_cases(
        frame,
        freeze["config"],
        read_json(fit / "representative_stations.json"),
        freeze["selected_settings"]["features"],
        raw,
    )
    for name, value in [
        ("metrics", summary),
        ("context", context),
        ("extremes", summary["extremes"]),
        ("cases", cases),
    ]:
        atomic_json(out / (name + ".json"), value)

    # Run paired resampling as a separately recoverable diagnostic stage.
    result, attempt = execute_bootstrap(root, cfg, out, kind)
    atomic_json(out / "bootstrap.json", result)
    atomic_json(
        out / "bootstrap_reference.json",
        {
            "attempt": str(attempt.relative_to(out)),
            "identity": read_json(attempt / "completion.json")["identity"],
        },
    )

    # Recompute evidence independently before publishing diagnostic acceptance.
    checks = require_passed(verify_diagnostics(root, cfg, out, kind))
    publish_checkpoint(
        out,
        "diagnostics_completion.json",
        rid,
        [
            "metrics.json",
            "context.json",
            "extremes.json",
            "cases.json",
            "bootstrap.json",
            "bootstrap_reference.json",
            "reporting_provenance.json",
        ],
        checks,
    )
    index_path = root / "report_references.json"
    references = read_json(index_path) if index_path.exists() else []
    reference = {
        "directory": str(out),
        "diagnostics_sha256": file_hash(out / "diagnostics_completion.json"),
        "report_identity": rid,
        "kind": kind,
    }
    if reference not in references:
        atomic_json(index_path, [*references, reference])
    return {
        "reused": False,
        "report_directory": str(out),
        "diagnostics_status": "passed",
        "bootstrap_status": result["status"],
    }


def diagnostic_reference(root, kind="primary"):
    # Resolve the accepted diagnostic directory and verify its artifacts.
    references = read_json(Path(root) / "report_references.json")
    matches = [r for r in references if r["kind"] == kind]
    if not matches:
        raise WorkflowError("Accepted diagnostics missing", 2, "missing_diagnostics")
    ref = matches[-1]
    out = Path(ref["directory"])
    if file_hash(out / "diagnostics_completion.json") != ref["diagnostics_sha256"]:
        raise WorkflowError("Diagnostic reference changed")
    validate_checkpoint(
        out / "diagnostics_completion.json",
        ref["report_identity"],
        [
            "metrics.json",
            "context.json",
            "extremes.json",
            "cases.json",
            "bootstrap.json",
            "bootstrap_reference.json",
            "reporting_provenance.json",
        ],
    )
    return out


def verify_reproduction(root, cfg):
    import pandas as pd
    from .final_statistics import (
        compare_reproduction,
        compare_evidence,
        format_scientific_value,
    )

    # Compare the primary run with the single declared clean replay.
    root = Path(root)
    a = get_score_attempt(root)
    b = get_score_attempt(root, "reproducibility_replay")
    fa = get_fit_attempt(root, "primary")
    fb = get_fit_attempt(root, "reproducibility_replay")
    for name in [
        "training_population.json",
        "training_thresholds.json",
        "representative_stations.json",
        "resolved_parameters.json",
    ]:
        if read_json(fa / name) != read_json(fb / name):
            raise WorkflowError(
                "Replay training evidence differs: " + name, 5, "reproduction_mismatch"
            )
    if fa == fb:
        raise WorkflowError("Replay must use a clean independent fit")
    da = diagnostic_reference(root)
    db = diagnostic_reference(root, "reproducibility_replay")

    # Check the replay against primary evidence under declared tolerances.
    checks = compare_reproduction(
        pd.read_parquet(a / "predictions.parquet"),
        pd.read_parquet(b / "predictions.parquet"),
        cfg,
        read_json(da / "metrics.json"),
        read_json(db / "metrics.json"),
    )
    x = read_json(da / "bootstrap.json")
    y = read_json(db / "bootstrap.json")
    if x["status"] != y["status"]:
        raise WorkflowError("Replay uncertainty disposition differs")
    if x["status"] == "completed":
        for key in ["date_draw_sha256", "valid_replicates", "undefined_reasons"]:
            compare_evidence(x[key], y[key], "replay." + key)
        for key in ["point_estimates", "intervals"]:

            def displays(v, k=""):
                if isinstance(v, dict):
                    return {
                        n: displays(z, n if key == "point_estimates" else k or n)
                        for n, z in v.items()
                    }
                if type(v) in (float, int) or v is None:
                    return format_scientific_value(
                        v, "fraction" if "skill" in k else "error", cfg["reporting"]
                    )
                return v

            if displays(x[key]) != displays(y[key]):
                raise WorkflowError("Replay published uncertainty differs")
    return {
        **checks,
        "clean_refit": True,
        "primary_replaced": False,
        "primary_predictions_sha256": file_hash(a / "predictions.parquet"),
        "replay_predictions_sha256": file_hash(b / "predictions.parquet"),
        "primary_fit_sha256": file_hash(fa / "pipeline.joblib"),
        "replay_fit_sha256": file_hash(fb / "pipeline.joblib"),
        "reporting_policy": cfg["reporting"],
    }


def execute_replay(root, cfg, reports_output):
    # Run the permitted independent refit and score in its own namespace.
    root = Path(root)
    freeze, _ = load_frozen(root)
    if (root / "reproduction_completion.json").exists():
        validate_checkpoint(
            root / "reproduction_completion.json",
            stage_identity(freeze, "reproducibility_replay", "reproduction"),
            ["reproduction.json"],
        )
        verify_reproduction(root, cfg)
        return {"reused": True, "reproducibility_status": "passed"}
    require_scientific_runtime(freeze)
    diagnostic_reference(root)
    primary = get_score_attempt(root)
    eid = read_json(primary / "score_metadata.json")["exposure_id"]
    execute_refit(root, "reproducibility_replay")
    fa = get_fit_attempt(root, "primary")
    fb = get_fit_attempt(root, "reproducibility_replay")
    for name in [
        "training_population.json",
        "training_thresholds.json",
        "representative_stations.json",
    ]:
        if read_json(fa / name) != read_json(fb / name):
            raise WorkflowError("Replay training identity differs before scoring")
    execute_score(root, "reproducibility_replay", eid)
    summarize_final(root, cfg, reports_output, "reproducibility_replay")
    record = verify_reproduction(root, cfg)
    atomic_json(root / "reproduction.json", record)
    atomic_json(diagnostic_reference(root) / "reproduction.json", record)
    publish_checkpoint(
        root,
        "reproduction_completion.json",
        stage_identity(freeze, "reproducibility_replay", "reproduction"),
        ["reproduction.json"],
        record,
    )
    return {"reused": False, "reproducibility_status": "passed"}


def verify_final(root, cfg=None):
    # Verify the complete frozen-fit, scoring, and diagnostic chain.
    root = Path(root)
    freeze, bundle = load_frozen(root)
    cfg = cfg or freeze["config"]
    checks = {}
    from .final_inputs import validate_inputs

    paths = read_json(root / "input_paths.json")
    current = validate_inputs(
        paths["source"],
        paths["history_manifest"],
        paths["comparison_run"],
        paths["selection_run"],
        paths["selection_reports"],
        freeze["config"],
        {"paths": {"preparation_manifest": paths["preparation_manifest"]}},
        audit_predictions=True,
    )
    if current["identity"] != bundle["identity"]:
        raise WorkflowError("Accepted input closure changed")
    for kind in ["primary", "reproducibility_replay"]:
        fit = get_fit_attempt(root, kind)
        score = get_score_attempt(root, kind)
        checks[kind] = {
            "fit": verify_fit(root, fit, kind, inspect_model=False),
            "score": verify_score(
                root,
                score,
                kind,
                read_json(score / "score_metadata.json")["exposure_id"],
            ),
            "diagnostics": verify_diagnostics(
                root, cfg, diagnostic_reference(root, kind), kind
            ),
        }
    validate_checkpoint(
        root / "reproduction_completion.json",
        stage_identity(freeze, "reproducibility_replay", "reproduction"),
        ["reproduction.json"],
    )
    replay = verify_reproduction(root, cfg)
    if (
        replay != read_json(root / "reproduction.json")
        and cfg["reporting"]
        == read_json(root / "reproduction.json")["reporting_policy"]
    ):
        raise WorkflowError("Reproduction record differs")
    events = read_exposures(lineage_directory(root.parent, freeze["config"]))
    result = {
        "status": "passed",
        "scientific_id": freeze["scientific_id"],
        "fixture": bool(cfg.get("fixture")),
        "scientific_status": "passed",
        "diagnostics_status": "passed",
        "reproducibility_status": "passed",
        "submission_ready": False,
        "final_deadline": None,
        "checks": checks,
        "reproduction": replay,
        "exposure_events": len(events),
        "completed_exposures": len([e for e in events if e["state"] == "completed"]),
        "prior_evidence": bundle["prior_verification"],
        "fits_added": 0,
        "exposures_added": 0,
    }
    atomic_json(root / "verification.json", result)
    return {"reused": True, "verification": result}
