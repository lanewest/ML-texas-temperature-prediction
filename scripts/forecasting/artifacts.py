"""Versioned scientific identities, transactional publication and resource control."""

from __future__ import annotations
import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
import psutil

ROOT = Path(__file__).resolve().parents[2]
FEATURES = [
    "TMIN",
    "TMAX",
    *[f"{t}_lag_{d}d" for d in (1, 2, 3) for t in ("tmin", "tmax")],
    "season_sin",
    "season_cos",
    "LATITUDE",
    "LONGITUDE",
    "ELEVATION",
]


class WorkflowError(Exception):
    def __init__(self, message, code=3, error_code="scientific_validation"):
        super().__init__(message)
        self.code = code
        self.error_code = error_code


def canonical(value):
    # Encode stable JSON so equivalent values receive the same hash.
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def hash_object(value):
    # Hash the canonical JSON representation of a value.
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    # Read the file in bounded chunks while calculating its checksum.
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    # Convert file and JSON errors into a consistent workflow failure.
    try:
        return json.loads(
            Path(path).read_text(),
            parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)),
        )
    except (ValueError, OSError) as e:
        raise WorkflowError(f"Cannot read JSON {path}: {e}", 2, "invalid_json") from e


def validate_scientific_contract(cfg):
    """Reject declarations the implementation cannot honor, including nested fields."""
    fixed = {
        "source": {
            "publisher": "NOAA NCEI",
            "dataset": "GHCN daily / daily-summaries",
            "units": "degrees Celsius",
            "start_date": "1950-01-01",
            "end_date": "2025-12-31",
            "bounds": {
                "north": 33.079,
                "west": -99.273,
                "south": 29.048,
                "east": -92.0,
            },
            "attributes_order": [
                "measurement",
                "quality",
                "source",
                "observation_time",
            ],
        },
        "preparation": {
            "schema_version": 1,
            "staging": "sqlite",
            "duplicate_policy": "first_input_row",
            "duplicate_equality": "all_retained_raw_csv_field_strings",
            "individual_quality": "blank_nonnumeric_nonfinite_sentinel_or_nonblank_quality_flag_is_missing",
            "sentinel": -9999,
            "inconsistent_extrema": "both_missing_retain_metadata",
            "unknown_timing": "continue_retrospective_with_counts_and_limitation",
            "malformed_identity_or_schema": "fail",
            "source_immutability": True,
        },
        "features": {
            "schema_version": 1,
            "columns": FEATURES,
            "dtype": "float32",
            "seasonal_year_days": 365.2425,
            "lag_match": "same_station_exact_calendar_date",
            "missing_location": "fold_local_ridge_imputation_or_boosting_native_missing",
        },
        "availability": {
            "experiment": "retrospective_after_issue_day_summary_available",
            "training_rule": "target_date_strictly_before_fixed_first_issue_day",
            "publication_availability_verified": False,
        },
        "eligibility": {
            "fit": "finite_target_and_current_tmax",
            "score": "finite_target_and_current_tmax",
            "other_predictors": "finite_or_nan",
            "common_keys": "all_candidates_per_fold",
        },
        "ridge": {
            "imputer": {
                "strategy": "median",
                "keep_empty_features": True,
                "add_indicator": True,
            },
            "scale": True,
            "solver": "cholesky",
            "fit_intercept": True,
        },
        "boosting": {
            "loss": "squared_error",
            "early_stopping": False,
            "warm_start": False,
            "categorical_features": None,
            "max_bins": 255,
            "min_samples_leaf": 20,
            "max_depth": None,
        },
        "pilot": {
            "fold": "fold1",
            "candidates": ["persistence", "ridge10", "GB1"],
            "projection_contingency": 1.25,
        },
        "selection": {
            "scope": "within_model_family",
            "criterion": "pooled_unrounded_mae",
            "mae_tolerance": 0,
            "tie_breakers": ["total_fit_seconds", "candidate_id"],
            "final_test_access": False,
        },
        "outputs": {
            "prediction_tables": "ignored_data",
            "compact_reports": "reports",
            "persist_fitted_models": False,
        },
    }

    # Allow only explicitly declared fields to vary from the fixed policy.
    variable = {
        "source": {"expected_sha256"},
        "preparation": {"chunk_rows"},
        "ridge": {"alphas"},
        "boosting": {"random_state", "candidates"},
    }
    for group, policies in fixed.items():
        if type(cfg[group]) is not dict or set(cfg[group]) != set(
            policies
        ) | variable.get(group, set()):
            raise ValueError("unknown/missing fields in " + group)
        for key, value in policies.items():
            if canonical(cfg[group][key]) != canonical(value):
                raise ValueError("unsupported " + group + "." + key)

    # Reject unknown keys in resource and reference-baseline settings.
    schemas = {
        "resources": {
            "workers",
            "openmp_threads",
            "blas_threads",
            "rss_sample_seconds",
            "max_tree_rss_bytes",
            "min_available_memory_bytes",
            "min_free_staging_bytes",
            "max_cell_seconds",
            "max_projected_budget_seconds",
            "automatic_sampling",
        },
        "reference_baseline": {"path", "scored_rows", "mae_c_rounded_5"},
    }
    for group, keys in schemas.items():
        if type(cfg[group]) is not dict or set(cfg[group]) != keys:
            raise ValueError("unknown/missing fields in " + group)
    if cfg["reference_baseline"]["path"] != "reports/baseline_report.json":
        raise ValueError("unsupported reference path")
    for f in cfg["folds"]:
        if set(f) != {
            "id",
            "train_start",
            "train_target_end",
            "first_issue_day",
            "evaluation_start",
            "evaluation_end",
        }:
            raise ValueError("unknown fold fields")
    for optional in ["population_change", "budget_revision"]:
        if optional in cfg and (
            type(cfg[optional]) is not dict
            or set(cfg[optional]) != {"reason"}
            or not isinstance(cfg[optional]["reason"], str)
            or not cfg[optional]["reason"].strip()
        ):
            raise ValueError(optional + " requires a nonblank reason")
    for key in [
        "workers",
        "openmp_threads",
        "blas_threads",
        "max_tree_rss_bytes",
        "min_available_memory_bytes",
        "min_free_staging_bytes",
    ]:
        if type(cfg["resources"][key]) is not int:
            raise ValueError("integer resource required: " + key)

    # Require unique candidate identifiers across every model family.
    all_ids = [
        "persistence",
        *[f"ridge{a:g}" for a in cfg["ridge"]["alphas"]],
        *[c["id"] for c in cfg["boosting"]["candidates"]],
    ]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("candidate IDs collide across families")

    # Changing the declared candidate budget requires a documented revision.
    defaults = [
        {
            "id": "GB1",
            "learning_rate": 0.1,
            "max_iter": 100,
            "max_leaf_nodes": 15,
            "l2_regularization": 1,
        },
        {
            "id": "GB2",
            "learning_rate": 0.05,
            "max_iter": 200,
            "max_leaf_nodes": 15,
            "l2_regularization": 1,
        },
        {
            "id": "GB3",
            "learning_rate": 0.1,
            "max_iter": 150,
            "max_leaf_nodes": 31,
            "l2_regularization": 1,
        },
    ]
    if (
        cfg["ridge"]["alphas"] != [1, 10, 100]
        or cfg["boosting"]["candidates"] != defaults
    ) and not cfg.get("budget_revision", {}).get("reason"):
        raise ValueError(
            "candidate parameter/membership changes require budget_revision.reason"
        )
    for c in cfg["boosting"]["candidates"]:
        for k in ["learning_rate", "l2_regularization"]:
            if type(c[k]) not in (int, float) or not math.isfinite(c[k]):
                raise ValueError("finite numeric candidate parameter required")


def load_config(path):
    # Check the complete configuration before any data or model work starts.
    cfg = read_json(path)
    try:
        required = {
            "schema_version",
            "feature",
            "seed",
            "source",
            "preparation",
            "features",
            "availability",
            "folds",
            "eligibility",
            "ridge",
            "boosting",
            "pilot",
            "resources",
            "selection",
            "reference_baseline",
            "outputs",
        }
        if set(cfg) - required - {
            "population_change",
            "budget_revision",
        } or required - set(cfg):
            raise ValueError("unknown/missing top-level configuration fields")
        from .splits import validate_folds

        if type(cfg["schema_version"]) is not int or cfg["schema_version"] != 1:
            raise ValueError("unsupported schema_version")
        if cfg["feature"] != "001-model-comparison":
            raise ValueError("wrong feature")
        if cfg["features"]["columns"] != FEATURES:
            raise ValueError("predictor allowlist/order changed")
        if (
            cfg["features"]["dtype"] != "float32"
            or cfg["features"]["seasonal_year_days"] != 365.2425
        ):
            raise ValueError("unsupported feature convention")
        if (
            cfg["boosting"]["early_stopping"] is not False
            or cfg["boosting"]["warm_start"] is not False
        ):
            raise ValueError("random early stopping/warm start forbidden")
        if cfg["boosting"]["categorical_features"] is not None:
            raise ValueError("station IDs are not predictors")
        if cfg["source"]["units"] != "degrees Celsius":
            raise ValueError("source units must establish Celsius")
        if cfg["source"]["publisher"] != "NOAA NCEI":
            raise ValueError("publisher must be NOAA NCEI")
        if (
            cfg["source"]["start_date"] != "1950-01-01"
            or cfg["source"]["end_date"] != "2025-12-31"
        ):
            raise ValueError("unsupported source dates")
        if (
            cfg["preparation"]["duplicate_policy"] != "first_input_row"
            or cfg["preparation"]["inconsistent_extrema"]
            != "both_missing_retain_metadata"
        ):
            raise ValueError("unapproved cleaning policy")
        if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32:
            raise ValueError("seed must be an unsigned integer")
        if (
            type(cfg["preparation"]["chunk_rows"]) is not int
            or cfg["preparation"]["chunk_rows"] < 1
        ):
            raise ValueError("chunk_rows must be a positive integer")
        if (
            type(cfg["resources"]["workers"]) is not int
            or cfg["resources"]["workers"] != 1
            or cfg["resources"]["automatic_sampling"] is not False
        ):
            raise ValueError("parallel fits/automatic sampling prohibited")
        for key in [
            "max_tree_rss_bytes",
            "min_available_memory_bytes",
            "min_free_staging_bytes",
            "max_cell_seconds",
            "max_projected_budget_seconds",
            "rss_sample_seconds",
            "openmp_threads",
            "blas_threads",
        ]:
            v = cfg["resources"][key]
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v <= 0
            ):
                raise ValueError(f"invalid resource {key}")
        if (
            type(cfg["resources"]["openmp_threads"]) is not int
            or cfg["resources"]["openmp_threads"] > 4
            or cfg["resources"]["blas_threads"] != 1
        ):
            raise ValueError("thread limits exceed design")
        if not re_full_sha(cfg["source"]["expected_sha256"]):
            raise ValueError("expected source SHA256 required")
        if (
            cfg["selection"]["mae_tolerance"] != 0
            or cfg["selection"]["final_test_access"] is not False
        ):
            raise ValueError("unsupported selection policy")
        if cfg["availability"]["publication_availability_verified"] is not False:
            raise ValueError("publication timestamps are unverified")
        ref = cfg["reference_baseline"]
        if (
            len(ref["scored_rows"]) != 3
            or len(ref["mae_c_rounded_5"]) != 3
            or any(type(v) is not int or v < 1 for v in ref["scored_rows"])
            or any(
                type(v) not in (float, int) or not math.isfinite(v) or v < 0
                for v in ref["mae_c_rounded_5"]
            )
        ):
            raise ValueError("three finite valid baseline references required")
        if not cfg["ridge"]["alphas"] or len(cfg["ridge"]["alphas"]) != len(
            set(cfg["ridge"]["alphas"])
        ):
            raise ValueError("ridge candidates must be unique and nonempty")
        if any(type(a) not in (int, float) or a <= 0 for a in cfg["ridge"]["alphas"]):
            raise ValueError("ridge alpha must be positive")
        import re

        candidate_ids = [c["id"] for c in cfg["boosting"]["candidates"]]
        if (
            not candidate_ids
            or len(candidate_ids) != len(set(candidate_ids))
            or any(not re.fullmatch(r"[A-Za-z0-9_-]+", v) for v in candidate_ids)
        ):
            raise ValueError("invalid/duplicate boosting candidate IDs")
        if (
            type(cfg["boosting"]["random_state"]) is not int
            or cfg["boosting"]["random_state"] != cfg["seed"]
        ):
            raise ValueError("inconsistent boosting seed")
        for c in cfg["boosting"]["candidates"]:
            if set(c) != {
                "id",
                "learning_rate",
                "max_iter",
                "max_leaf_nodes",
                "l2_regularization",
            }:
                raise ValueError("unknown/missing candidate parameters")
            if (
                type(c["max_iter"]) is not int
                or c["max_iter"] < 1
                or type(c["max_leaf_nodes"]) is not int
                or c["max_leaf_nodes"] < 2
                or not 0 < c["learning_rate"] <= 1
                or c["l2_regularization"] < 0
            ):
                raise ValueError("invalid boosting parameters")
        if (
            cfg["ridge"]["imputer"]
            != {
                "strategy": "median",
                "keep_empty_features": True,
                "add_indicator": True,
            }
            or cfg["ridge"]["solver"] != "cholesky"
            or cfg["ridge"]["scale"] is not True
        ):
            raise ValueError("unapproved ridge preprocessing")
        if (
            cfg["pilot"]["candidates"] != ["persistence", "ridge10", "GB1"]
            or "GB1" not in candidate_ids
            or 10 not in cfg["ridge"]["alphas"]
        ):
            raise ValueError("declared pilot candidates must be retained")
        if (
            set(cfg["ridge"]["alphas"]) != {1, 10, 100}
            or set(candidate_ids) != {"GB1", "GB2", "GB3"}
        ) and not cfg.get("budget_revision", {}).get("reason"):
            raise ValueError("candidate budget changes require a revision reason")
        validate_folds(cfg["folds"])

        # Check nested scientific policies as well as basic value types.
        validate_scientific_contract(cfg)
        canonical(cfg)
    except (KeyError, TypeError, ValueError) as e:
        raise WorkflowError(
            f"Invalid configuration: {e}", 2, "invalid_configuration"
        ) from e
    return cfg


def re_full_sha(value):
    # Accept only full lowercase SHA-256 strings.
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def key_hash(keys):
    # Hash unique station/date keys in a stable order.
    rows = sorted((str(s), str(d)[:10]) for s, d in keys)
    if any(not s or any(c in s for c in "\t\r\n") for s, _ in rows):
        raise WorkflowError("Invalid station key")
    from datetime import date

    try:
        if any(date.fromisoformat(d).isoformat() != d for _, d in rows):
            raise ValueError("noncanonical day")
    except ValueError as e:
        raise WorkflowError("Invalid scored-key date") from e
    if len(rows) != len(set(rows)):
        raise WorkflowError("Duplicate scored keys")
    h = hashlib.sha256()

    # Sort keys so identity does not depend on input row order.
    for s, d in rows:
        h.update(f"{s}\t{d}\n".encode())
    return h.hexdigest()


def atomic_json(path, value):
    # Write to a temporary file before publishing the complete JSON document.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp = tempfile.mkstemp(
        prefix="." + path.name + ".", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def publish_manifest(directory, name, identity, files, extra=None):
    # Publish checksums only after all required artifacts exist.
    directory = Path(directory)
    artifacts = {}
    for rel in files:
        dest = (directory / rel).resolve()
        if not dest.is_relative_to(directory.resolve()) or not dest.is_file():
            raise WorkflowError("Invalid artifact path")
        artifacts[str(rel)] = file_hash(dest)
    value = {
        "schema_version": 1,
        "identity": identity,
        "status": "completed",
        "artifacts": artifacts,
        **(extra or {}),
    }
    atomic_json(directory / name, value)
    return value


def validate_manifest(path, expected_identity=None):
    # Reject missing or changed files before reusing completed work.
    path = Path(path)
    m = read_json(path)
    if m.get("schema_version") != 1 or m.get("status") != "completed":
        raise WorkflowError("Incomplete/unsupported manifest")
    if expected_identity is not None and m.get("identity") != expected_identity:
        raise WorkflowError("Incompatible identity", 2, "identity_mismatch")
    if not m.get("artifacts"):
        raise WorkflowError("Empty artifact manifest")
    for rel, digest in m["artifacts"].items():
        target = (path.parent / rel).resolve()
        if (
            not target.is_relative_to(path.parent.resolve())
            or not target.is_file()
            or file_hash(target) != digest
        ):
            raise WorkflowError(f"Artifact integrity failure: {rel}")
    return m


CELL_ARTIFACTS = [
    "resolved_parameters.json",
    "metrics.json",
    "resources.json",
    "fit_metadata.json",
    "predictions.parquet",
    "station_metrics.parquet",
    "season_metrics.json",
]


def validate_cell_completion(attempt, identity, experiment_id, candidate_id, fold_id):
    # Check both the generic manifest and the scientific cell contract.
    m = validate_manifest(Path(attempt) / "completion.json", identity)
    if set(m["artifacts"]) != set(CELL_ARTIFACTS):
        raise WorkflowError("Incomplete cell artifact contract")
    for key, value in [
        ("experiment_id", experiment_id),
        ("candidate_id", candidate_id),
        ("fold_id", fold_id),
    ]:
        if m.get(key) != value:
            raise WorkflowError("Cell completion identity mismatch: " + key)
    checks = m.get("scientific_checks", {})
    if any(
        checks.get(k) is not True
        for k in ["ordered_keys", "finite_predictions", "training_only"]
    ):
        raise WorkflowError("Cell scientific checks are missing or failed")
    return m


def numerical_libraries():
    # Import both native numerical backends before taking a stable signature.
    import numpy
    import scipy.linalg
    import sklearn.ensemble
    from threadpoolctl import threadpool_info, threadpool_limits

    # Record library builds and thread-pool details used for numerical work.
    with (
        threadpool_limits(
            limits=int(os.environ.get("OPENBLAS_NUM_THREADS", "1")), user_api="blas"
        ),
        threadpool_limits(
            limits=int(os.environ.get("OMP_NUM_THREADS", "4")), user_api="openmp"
        ),
    ):
        keep = [
            "user_api",
            "internal_api",
            "prefix",
            "version",
            "num_threads",
            "threading_layer",
            "architecture",
        ]
        entries = [{k: r.get(k) for k in keep} for r in threadpool_info()]
    return sorted(entries, key=lambda r: json.dumps(r, sort_keys=True))


def environment():
    # Capture Python, platform, package, and machine information.
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "release": platform.release(),
        "architecture": platform.machine(),
        "cpu_count": psutil.cpu_count(),
        "machine_memory_bytes": psutil.virtual_memory().total,
        "packages": dict(
            sorted(
                (d.metadata["Name"].lower(), d.version)
                for d in importlib.metadata.distributions()
            )
        ),
        "threads": {
            k: os.environ.get(k)
            for k in [
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "MKL_NUM_THREADS",
            ]
        },
        "numerical_libraries": numerical_libraries(),
    }


def implementation_fingerprint():
    # Bind the run to the current source files and configurations.
    files = sorted(
        list((ROOT / "scripts").rglob("*.py"))
        + list((ROOT / "configs").glob("*.json"))
        + list(ROOT.glob("requirements*.txt"))
    )
    return hash_object({str(p.relative_to(ROOT)): file_hash(p) for p in files})


def provenance(config, source_sha):
    # Record the exact data, configuration, code, and environment identities.
    docs = ["ProjectSpecifications.md", "specs/001-model-comparison/spec.md"]
    documents = {
        name: file_hash(ROOT / name) if (ROOT / name).is_file() else None
        for name in docs
    }
    return {
        "schema_version": 1,
        "source_sha256": source_sha,
        "config_sha256": hash_object(config),
        "implementation_sha256": implementation_fingerprint(),
        "environment": environment(),
        "local_document_hashes": documents,
    }


def identity_for(config, source_sha):
    # Derive the run identity from its complete provenance record.
    return hash_object(provenance(config, source_sha))


def thread_env(resources):
    # Return the configured numerical thread limits for worker processes.
    return {
        **os.environ,
        "OMP_NUM_THREADS": str(resources["openmp_threads"]),
        "OPENBLAS_NUM_THREADS": str(resources["blas_threads"]),
        "MKL_NUM_THREADS": str(resources["blas_threads"]),
        "VECLIB_MAXIMUM_THREADS": str(resources["blas_threads"]),
        "NUMEXPR_NUM_THREADS": str(resources["blas_threads"]),
    }


def preflight(resources, path):
    # Check available RAM and staging-disk space before launching work.
    memory = psutil.virtual_memory()
    requested = Path(path).resolve()
    path = requested
    while not path.exists():
        path = path.parent
    measured = {
        "machine_memory_bytes": memory.total,
        "available_memory_bytes": memory.available,
        "free_staging_bytes": psutil.disk_usage(str(path)).free,
        "units": "bytes",
        "requested_staging_path": str(requested),
        "checked_staging_path": str(path),
    }
    reason = None
    if measured["available_memory_bytes"] < resources["min_available_memory_bytes"]:
        reason = "preflight_memory"
    elif measured["free_staging_bytes"] < resources["min_free_staging_bytes"]:
        reason = "preflight_disk"
    if reason:
        e = WorkflowError(
            (
                "Insufficient available memory"
                if reason == "preflight_memory"
                else "Insufficient staging disk"
            ),
            4,
            "resource_limit",
        )
        e.record = {"preflight": measured, "termination_reason": reason}
        raise e
    return measured


@contextlib.contextmanager
def run_lock(path):
    # Prevent concurrent processes from publishing into the same run directory.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    value = {
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "created": psutil.Process().create_time(),
        "token": token,
    }
    for attempt in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as f:
                json.dump(value, f)
                f.flush()
                os.fsync(f.fileno())
            break
        except FileExistsError:
            old = read_json(path)
            if old.get("host") != value["host"]:
                raise WorkflowError(
                    "Run lock belongs to another host", 2, "lock_conflict"
                )
            try:
                alive = psutil.Process(old["pid"]).create_time() == old["created"]
            except psutil.NoSuchProcess:
                alive = False
            if alive or attempt:
                raise WorkflowError(
                    "Run already owned by a live process", 2, "lock_conflict"
                )
            os.replace(path, path.with_name(path.name + ".orphan-" + uuid.uuid4().hex))
    try:
        yield
    finally:
        if path.exists() and read_json(path).get("token") == token:
            path.unlink()


def terminate_tree(proc):
    # Each supervised process owns a new session; terminate only that process group.
    # Stop the worker and its descendants without leaving owned work running.
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    else:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def supervise(command, resources, cwd=None, ownership_path=None, staging_path=None):
    # Run one worker while enforcing time, memory, and ownership limits.
    start = time.monotonic()
    peak = None
    reason = None
    proc = None
    measured = None
    partial_path = (
        Path(ownership_path).parent / "resources.partial.json"
        if ownership_path is not None
        else None
    )
    next_snapshot = start
    can_write_partial = False

    def record():
        return {
            "elapsed_seconds": time.monotonic() - start,
            "sampled_peak_rss_bytes": peak,
            "sample_interval_seconds": resources["rss_sample_seconds"],
            "scope": "supervisor_and_worker_tree",
            "measurement": "sampled RSS; may miss spikes or double-count shared pages",
            "preflight": measured,
            "limits": resources,
            "termination_reason": reason,
            "returncode": proc.returncode if proc is not None else None,
        }

    try:
        if ownership_path is not None:
            assert_worker_stopped(Path(ownership_path).parent)
        can_write_partial = True

        # Check host and staging resources before starting the worker.
        measured = preflight(
            resources, staging_path if staging_path is not None else cwd or ROOT
        )
        if partial_path:
            atomic_json(partial_path, {"status": "running", **record()})
        launch_command = command
        ownership = None

        # Publish worker ownership before allowing the guarded process to execute.
        if ownership_path is not None:
            ownership_path = Path(ownership_path)
            ownership = {
                "schema_version": 1,
                "phase": "launching",
                "token": uuid.uuid4().hex,
                "supervisor": process_identity(),
                "worker": None,
                "process_group": None,
                "command_sha256": hash_object(command),
            }
            atomic_json(ownership_path, ownership)
            launch_command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--owned-worker",
                str(ownership_path.resolve()),
                ownership["token"],
                *command,
            ]
        proc = subprocess.Popen(
            launch_command,
            cwd=cwd,
            env=thread_env(resources),
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        if ownership is not None:
            worker = {
                "host": socket.gethostname(),
                "pid": proc.pid,
                "created": psutil.Process(proc.pid).create_time(),
            }
            ownership.update(phase="released", worker=worker, process_group=proc.pid)
            atomic_json(ownership_path, ownership)

        # Sample the process tree and enforce the unchanged resource limits.
        while proc.poll() is None:
            try:
                parent = psutil.Process(proc.pid)

                # Count supervisor, worker, and descendants using the existing RSS definition.
                processes = [psutil.Process(), parent, *parent.children(recursive=True)]
                rss = 0
                for p in processes:
                    try:
                        rss += p.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                peak = max(peak or 0, rss)
            except psutil.NoSuchProcess:
                pass
            except (PermissionError, psutil.AccessDenied) as e:
                raise WorkflowError(
                    "Process-tree monitoring unavailable; run in an authorized execution environment",
                    4,
                    "monitor_unavailable",
                ) from e

            # Persist partial measurements so interrupted runs retain resource evidence.
            if partial_path and time.monotonic() >= next_snapshot:
                atomic_json(partial_path, {"status": "running", **record()})
                next_snapshot = time.monotonic() + 1
            if peak is not None and peak > resources["max_tree_rss_bytes"]:
                reason = "rss_limit"
            if time.monotonic() - start > resources["max_cell_seconds"]:
                reason = "time_limit"
            if reason:
                terminate_tree(proc)
                raise ResourceFailure(record())
            time.sleep(resources["rss_sample_seconds"])
        stdout = proc.communicate()[0]
        if partial_path:
            atomic_json(
                partial_path,
                {
                    "status": "completed" if proc.returncode == 0 else "failed",
                    **record(),
                },
            )
        return proc.returncode, stdout, record()

    # Stop owned work and preserve measurements before propagating the failure.
    except BaseException as e:
        previous = getattr(e, "record", {}) or {}
        measured = measured or previous.get("preflight")
        reason = (
            reason
            or previous.get("termination_reason")
            or (
                "sigint"
                if isinstance(e, KeyboardInterrupt)
                else (
                    "sigterm"
                    if getattr(e, "code", None) == 143
                    else getattr(e, "error_code", "supervisor_exception")
                )
            )
        )
        if proc is not None:
            terminate_tree(proc)
            if proc.stdout is not None:
                proc.stdout.close()
        e.record = record()
        if partial_path and can_write_partial:
            atomic_json(
                partial_path,
                {
                    "status": (
                        "interrupted" if reason in ["sigint", "sigterm"] else "failed"
                    ),
                    **e.record,
                },
            )
        raise


class ResourceFailure(WorkflowError):
    def __init__(self, record):
        super().__init__(
            "Resource limit: " + str(record["termination_reason"]), 4, "resource_limit"
        )
        self.record = record


def process_identity():
    # Pair the PID with its host and creation time to avoid PID-reuse mistakes.
    return {
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "created": psutil.Process().create_time(),
    }


def recover_attempt(attempt, identity):
    # Reconcile saved state without reusing incomplete or live work.
    attempt = Path(attempt)
    status = (
        read_json(attempt / "status.json")
        if (attempt / "status.json").exists()
        else {"status": "pending"}
    )
    if (attempt / "completion.json").exists():
        validate_manifest(attempt / "completion.json", identity)
        result = {**status, "status": "completed"}
        if result != status:
            atomic_json(attempt / "status.json", result)
        return result
    assert_worker_stopped(attempt)
    if status.get("status") == "running":
        owner = status.get("owner")
        if not owner or owner.get("host") != socket.gethostname():
            raise WorkflowError(
                "Cannot establish ownership of incomplete attempt", 2, "lock_conflict"
            )
        try:
            alive = psutil.Process(owner["pid"]).create_time() == owner["created"]
        except psutil.NoSuchProcess:
            alive = False
        if alive:
            raise WorkflowError(
                "Incomplete attempt still has a live owner", 2, "lock_conflict"
            )
        status = {
            **status,
            "status": "interrupted",
            "reason": "confirmed_orphaned_owner",
        }
        atomic_json(attempt / "status.json", status)
    if status.get("status") not in [
        "pending",
        "completed",
        "failed",
        "interrupted",
        "deferred",
    ]:
        raise WorkflowError("Invalid attempt state")
    if status.get("status") == "completed":
        raise WorkflowError("Completed attempt lacks acceptance marker")
    if status.get("status") == "deferred" and not status.get("reason"):
        raise WorkflowError("Deferred attempt needs a reason")
    return status


def identity_alive(owner):
    # Check that this exact process still exists on the recorded host.
    if owner.get("host") != socket.gethostname():
        raise WorkflowError(
            "Worker ownership belongs to another host", 2, "lock_conflict"
        )
    try:
        process = psutil.Process(owner["pid"])
        return (
            process.create_time() == owner["created"]
            and process.status() != psutil.STATUS_ZOMBIE
        )
    except psutil.NoSuchProcess:
        return False
    except (psutil.AccessDenied, KeyError) as e:
        raise WorkflowError("Cannot verify worker ownership", 2, "lock_conflict") from e


def owned_group_alive(record):
    """A surviving group member blocks retry; recovery never kills unknown PIDs."""
    group = record.get("process_group")
    if os.name != "posix" or group is None:
        return False
    for process in psutil.process_iter(["pid", "status"]):
        try:
            if (
                process.info["status"] != psutil.STATUS_ZOMBIE
                and os.getpgid(process.pid) == group
            ):
                return True
        except (psutil.NoSuchProcess, ProcessLookupError):
            continue
        except (PermissionError, psutil.AccessDenied) as e:
            raise WorkflowError(
                "Cannot establish stopped worker group", 2, "lock_conflict"
            ) from e
    return False


def assert_worker_stopped(attempt):
    # Require durable proof that earlier owned work has stopped.
    path = Path(attempt) / "worker_ownership.json"
    if not path.exists():
        return  # Original feature001 attempts remain readable.
    try:
        record = read_json(path)
        if (
            not isinstance(record, dict)
            or record.get("schema_version") != 1
            or record.get("phase") not in ["launching", "released"]
        ):
            raise ValueError("invalid schema/phase")
        supervisor = record["supervisor"]
        if not isinstance(supervisor, dict) or not all(
            k in supervisor for k in ["host", "pid", "created"]
        ):
            raise ValueError("incomplete supervisor")
        if record.get("worker") is None:
            if record["phase"] != "launching":
                raise ValueError("released worker has no identity")
            if identity_alive(supervisor):
                raise WorkflowError(
                    "Worker launch still has a live owner", 2, "lock_conflict"
                )
            return  # The guard cannot execute science without a released identity.
        if (
            not isinstance(record["worker"], dict)
            or record.get("process_group") != record["worker"]["pid"]
        ):
            raise ValueError("invalid worker group")
        if identity_alive(record["worker"]) or owned_group_alive(record):
            raise WorkflowError(
                "Previous owned worker is still alive; retry blocked",
                2,
                "lock_conflict",
            )
    except WorkflowError as e:
        if e.error_code == "lock_conflict":
            raise
        raise WorkflowError(
            "Cannot verify worker ownership: " + str(e), 2, "lock_conflict"
        ) from e
    except (KeyError, TypeError, ValueError) as e:
        raise WorkflowError(
            "Invalid worker ownership record: " + str(e), 2, "lock_conflict"
        ) from e


def owned_worker_main(path, token, command):
    """Wait for durable ownership publication before replacing this guarded PID."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        record = read_json(path)
        if record.get("token") != token or record.get("command_sha256") != hash_object(
            command
        ):
            raise WorkflowError("Worker launch identity mismatch")
        if not identity_alive(record["supervisor"]):
            return 125
        if record["phase"] == "released":
            own = process_identity()
            if record["worker"] != own or record["process_group"] != os.getpgrp():
                raise WorkflowError("Released worker ownership mismatch")
            os.execvpe(command[0], command, os.environ)
        time.sleep(0.01)
    return 125


if __name__ == "__main__":
    if len(sys.argv) < 5 or sys.argv[1] != "--owned-worker":
        raise SystemExit(2)
    raise SystemExit(owned_worker_main(sys.argv[2], sys.argv[3], sys.argv[4:]))
