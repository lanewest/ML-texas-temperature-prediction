"""Explicit immutable legacy consumers and scoped final scientific provenance."""

from pathlib import Path
import ast
import importlib.metadata
import sys
from .artifacts import (
    ROOT,
    WorkflowError,
    file_hash,
    hash_object,
    read_json,
    environment,
)
from .final_config import scientific_policy

# Only these declared modules may contribute to the scientific runtime.
SCIENTIFIC_FILES = [
    "scripts/run_final_evaluation.py",
    *[
        "scripts/forecasting/" + name + ".py"
        for name in [
            "final_config",
            "final_inputs",
            "final_splits",
            "final_experiments",
            "final_statistics",
            "history",
            "history_config",
            "data",
            "transformations",
            "artifacts",
            "experiments",
            "splits",
            "models",
        ]
    ],
]
SCIENTIFIC_PACKAGES = [
    "numpy",
    "pandas",
    "pyarrow",
    "scipy",
    "scikit-learn",
    "joblib",
    "cloudpickle",
    "psutil",
    "threadpoolctl",
    "python-dateutil",
    "tzdata",
    "narwhals",
]
_EXTERNAL = {
    "sklearn",
    "numpy",
    "pandas",
    "pyarrow",
    "scipy",
    "joblib",
    "cloudpickle",
    "psutil",
    "threadpoolctl",
    "dateutil",
    "tzdata",
    "narwhals",
}


def scientific_code_identity(root=ROOT):
    # Hash the declared scientific modules and reject unscoped imports.
    root = Path(root)
    digests = {}
    for name in SCIENTIFIC_FILES:
        path = root / name
        if not path.is_file():
            raise WorkflowError(
                "Missing scientific source: " + name, 2, "incomplete_runtime"
            )
        tree = ast.parse(path.read_text(), filename=name)

        # Reject local helpers or external libraries outside the declared scope.
        for node in ast.walk(tree):
            local = []
            external = []
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    local = (
                        [node.module.split(".")[0]]
                        if node.module
                        else [a.name for a in node.names]
                    )
                elif node.module in ["forecasting", "scripts.forecasting"]:
                    local = [a.name for a in node.names]
                elif node.module and node.module.startswith(
                    ("forecasting.", "scripts.forecasting.")
                ):
                    local = [node.module.split(".")[-1]]
                elif node.module:
                    external = [node.module.split(".")[0]]
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(("forecasting.", "scripts.forecasting.")):
                        local.append(alias.name.split(".")[-1])
                    else:
                        external.append(alias.name.split(".")[0])
            for module in local:
                if "scripts/forecasting/" + module + ".py" not in SCIENTIFIC_FILES:
                    raise WorkflowError(
                        "Unscoped scientific helper: " + module, 2, "incomplete_runtime"
                    )
            for module in external:
                if module not in sys.stdlib_module_names and module not in _EXTERNAL:
                    raise WorkflowError(
                        "Unscoped scientific dependency: " + module,
                        2,
                        "incomplete_runtime",
                    )
        digests[name] = file_hash(path)
    return {"scope_version": 1, "files": digests, "sha256": hash_object(digests)}


def scientific_provenance(cfg):
    # Bind the scientific code, installed packages, and chosen policy.
    current = environment()
    current["packages"] = {
        n: importlib.metadata.version(n) for n in SCIENTIFIC_PACKAGES
    }
    return {
        "schema_version": 1,
        "code": scientific_code_identity(),
        "environment": current,
        "policy_sha256": hash_object(scientific_policy(cfg)),
    }


def scientific_identity(bundle, cfg, provenance=None):
    # Derive an identity from accepted historical inputs and refit provenance.
    return hash_object(
        {
            "schema_version": 1,
            "accepted_input_identity": bundle["identity"],
            "policy": scientific_policy(cfg),
            "refit_provenance": provenance or scientific_provenance(cfg),
        }
    )


def resolve_bound_path(legacy, digest, relocation=None):
    # Apply allowed relocations without accepting changed input bytes.
    relocation = relocation or {}
    files = relocation.get("files", relocation)
    candidate = files.get(str(legacy), str(legacy))
    for old, new in sorted(
        relocation.get("prefixes", {}).items(), key=lambda x: -len(x[0])
    ):
        if str(legacy) == old or str(legacy).startswith(old.rstrip("/") + "/"):
            candidate = new.rstrip("/") + str(legacy)[len(old) :]
            break
    path = Path(candidate).resolve()
    if not path.is_file() or file_hash(path) != digest:
        raise WorkflowError(
            "Unresolved or changed bound input: " + str(legacy), 3, "input_integrity"
        )
    return path


def _manifest(path, identity=None, required=()):
    from .artifacts import validate_manifest

    # Require both a valid manifest and the requested artifact roles.
    m = validate_manifest(path, identity)
    if not set(required) <= set(m["artifacts"]):
        raise WorkflowError(
            "Required legacy input artifacts missing: " + str(path), 3, "input_contract"
        )
    return m


def _prior_journal(path):
    import json

    # Check the sequence and hash links in the legacy exposure journal.
    events = []
    previous = None
    for line in Path(path).read_text().splitlines():
        event = json.loads(line)
        digest = event.pop("event_sha256")
        if (
            event["sequence"] != len(events) + 1
            or event["previous_sha256"] != previous
            or hash_object(event) != digest
        ):
            raise WorkflowError("Legacy exposure chain is invalid", 3, "input_contract")
        events.append({**event, "event_sha256": digest})
        previous = digest
    return events


def audit_legacy_predictions(root, reports, selected):
    """Read only accepted historical predictions; never recover/mutate old attempts."""
    import numpy as np
    import pandas as pd
    from .artifacts import CELL_ARTIFACTS, validate_manifest, key_hash
    from .experiments import aggregate_metrics, error_sums, prediction_metrics

    expected = {
        (r + "_" + str(y), "fold" + str(f))
        for r in ["compact", "expanded", "selected", "pca90", "pca95"]
        for y in [1950, 1980]
        for f in [1, 2, 3]
    }
    expected |= {("persistence", "fold" + str(f)) for f in [1, 2, 3]}
    expected |= {
        ("persistence", "confirmation"),
        (selected["frozen_selection"]["selected_candidate_id"], "confirmation"),
    }
    seen = set()
    pooled = {}

    # Read only completed immutable historical prediction artifacts.
    for marker in sorted(Path(root).glob("cells/*/*/attempts/*/completion.json")):
        m = validate_manifest(marker)
        attempt = marker.parent
        if set(m["artifacts"]) != set(CELL_ARTIFACTS) or any(
            m.get("scientific_checks", {}).get(k) is not True
            for k in ["ordered_keys", "finite_predictions", "training_only"]
        ):
            raise WorkflowError("Legacy cell scientific contract missing")
        metric = read_json(attempt / "metrics.json")
        key = metric["candidate_id"], metric["fold_id"]
        if key not in expected or key in seen:
            raise WorkflowError("Unexpected or duplicate accepted legacy cell")
        seen.add(key)
        frame = pd.read_parquet(attempt / "predictions.parquet")
        maximum = "2020-12-31" if key[1] == "confirmation" else "2015-12-31"
        if frame.target_date.max() > pd.Timestamp(maximum):
            raise WorkflowError("Legacy result crosses held-out boundary")
        pop = read_json(
            Path(root)
            / "population"
            / (key[1] + "_" + metric["history_start"][:4] + ".json")
        )
        keys = pd.read_parquet(
            Path(root)
            / "population"
            / (key[1] + "_" + metric["history_start"][:4] + ".parquet")
        )
        if (
            not frame[["STATION", "target_date"]].equals(keys)
            or key_hash(zip(keys.STATION, keys.target_date.dt.strftime("%Y-%m-%d")))
            != pop["key_sha256"]
        ):
            raise WorkflowError("Legacy scored keys are not bound")
        if (
            metric["actual_training_max"] >= pop["fold"]["first_issue_day"]
            or metric["training_key_sha256"] != pop["training_key_sha256"]
        ):
            raise WorkflowError("Legacy training availability/identity failed")
        actual, stations, seasons = prediction_metrics(
            frame, frame.prediction.to_numpy(), keys
        )
        for k in [
            "n",
            "mae_c",
            "rmse_c",
            "bias_c",
            "sum_abs_error",
            "sum_squared_error",
            "sum_error",
            "mae_skill",
            "mean_station_mae_c",
        ]:
            if actual.get(k) is None:
                if metric.get(k) is not None:
                    raise WorkflowError("Legacy null metric mismatch")
            elif not np.isclose(actual[k], metric[k], rtol=1e-12, atol=1e-9):
                raise WorkflowError("Legacy metric mismatch: " + k)
        if actual.get("skill_undefined_reason") != metric.get("skill_undefined_reason"):
            raise WorkflowError("Legacy skill reason mismatch")
        pd.testing.assert_frame_equal(
            pd.DataFrame(stations).sort_values("STATION").reset_index(drop=True),
            pd.read_parquet(attempt / "station_metrics.parquet")
            .sort_values("STATION")
            .reset_index(drop=True),
            check_exact=True,
        )
        stored = read_json(attempt / "season_metrics.json")
        if len(stored) != 4 or {r["season"] for r in stored} != {
            "DJF",
            "MAM",
            "JJA",
            "SON",
        }:
            raise WorkflowError("Legacy seasonal result incomplete")
        for row in stored:
            wanted = next(x for x in seasons if x["season"] == row["season"])
            for k in ["n", "mae_c", "rmse_c", "bias_c"]:
                if wanted[k] is None:
                    if row.get(k) is not None:
                        raise WorkflowError("Legacy absent season mismatch")
                elif not np.isclose(row[k], wanted[k], rtol=1e-12, atol=1e-9):
                    raise WorkflowError("Legacy seasonal metric mismatch")
        if not np.array_equal(frame.prediction - frame.target_tmax, frame.signed_error):
            raise WorkflowError("Legacy signed errors differ")
        if key[1] != "confirmation":
            pooled.setdefault(key[0], []).append(
                error_sums(frame.target_tmax, frame.prediction)
            )

    # Require the complete declared matrix before accepting historical selection.
    if seen != expected:
        raise WorkflowError("Incomplete accepted historical matrix")
    report = read_json(Path(reports) / "ablation.json")
    for row in report["candidates"]:
        if row["candidate_id"] not in pooled:
            raise WorkflowError("Unexpected historical candidate")
        actual = aggregate_metrics(pooled[row["candidate_id"]])
        for k in ["n", "mae_c", "rmse_c", "bias_c"]:
            if not np.isclose(actual[k], row["metrics"][k], rtol=1e-12, atol=1e-9):
                raise WorkflowError("Historical aggregate mismatch")
    return {
        "status": "passed",
        "tuning_cells": 33,
        "confirmation_cells": 2,
        "mutated_originals": False,
    }


def validate_inputs(
    source,
    history_manifest,
    comparison_run,
    selection_run,
    selection_reports,
    cfg,
    relocation=None,
    audit_predictions=True,
):
    from .artifacts import validate_manifest
    from .history_config import EXPANDED, DEFAULT_CONFIG as HISTORY_DEFAULT

    # Verify accepted historical evidence before allowing final execution.
    relocation = relocation or {}
    roles = relocation.get("paths", {})
    source = Path(source).resolve()
    hp = Path(history_manifest).resolve()
    comparison = Path(comparison_run).resolve()
    selection = Path(selection_run).resolve()
    reports = Path(selection_reports).resolve()
    expected = cfg["accepted_selection"]
    source_hash = file_hash(source)
    if source_hash != expected["source_sha256"]:
        raise WorkflowError("Source snapshot differs", 3, "source_identity")

    # Verify history artifacts and bind them back to the raw source snapshot.
    hm = _manifest(hp, expected["history_identity"])
    for role in [
        "history_table",
        "feature_schema",
        "feature_audit",
        "target_eligibility",
    ]:
        if hm.get(role) not in hm["artifacts"]:
            raise WorkflowError("Missing bound history role: " + role)
    table = hp.parent / hm["history_table"]
    schema = read_json(hp.parent / hm["feature_schema"])
    if (
        schema["columns"] != EXPANDED
        or schema.get("definitions") != HISTORY_DEFAULT["history"]
    ):
        raise WorkflowError("History feature semantics differ from selected pipeline")
    if hm["source_sha256"] != source_hash:
        raise WorkflowError("History/source mismatch")
    request = read_json(table.parent / "request.json")
    parent_path = roles.get("preparation_manifest", request["parent_manifest"])
    parent = _manifest(
        Path(parent_path),
        hm["producer"]["parent_identity"],
        [
            "forecast_examples.parquet",
            "audit/observations.parquet",
            "audit_report.json",
            "audit/target_eligibility_by_date.parquet",
        ],
    )
    if parent["source_sha256"] != source_hash:
        raise WorkflowError("Parent source differs")
    original_audit = read_json(Path(parent_path).parent / "audit_report.json")
    if (
        original_audit["scientific_checks"]["schema_quality_selection"] != "passed"
        or original_audit["source_scope"]["units"] != "degrees Celsius"
    ):
        raise WorkflowError("Parent source quality/units not established")

    # Require the completed comparison and its frozen scored populations.
    cm = _manifest(
        comparison / "completion.json",
        hm["producer"]["reference_identity"],
        ["experiment.json", "population/completion.json"],
    )
    ce = read_json(comparison / "experiment.json")
    _manifest(comparison / "population/completion.json", cm["identity"])
    if (
        ce["identity"] != cm["identity"]
        or ce["preparation_identity"] != parent["identity"]
        or ce["prepared_sha256"] != parent["artifacts"]["forecast_examples.parquet"]
    ):
        raise WorkflowError("Accepted001 source/preparation mismatch")
    _manifest(
        selection / "selected_completion.json",
        expected["experiment_id"],
        ["selected_configuration.json", "confirmation_completion.json"],
    )
    _manifest(selection / "confirmation_completion.json", expected["experiment_id"])
    _manifest(selection / "completion.json", expected["experiment_id"])

    # Check selected settings against the completed historical confirmation.
    selected = read_json(selection / "selected_configuration.json")
    freeze = selected["frozen_selection"]
    _manifest(
        selection / "freeze_completion.json",
        hash_object(freeze),
        ["frozen_selection.json"],
    )
    if (
        read_json(selection / "frozen_selection.json") != freeze
        or selected.get("final_test_scored") is not False
        or selected.get("refit_through_2020") is not False
    ):
        raise WorkflowError("Invalid historical selected handoff")
    if (
        freeze["experiment_id"] != expected["experiment_id"]
        or freeze["history_identity"] != hm["identity"]
        or freeze["source_sha256"] != source_hash
        or freeze["selected_candidate_id"] != "expanded_1950"
        or freeze["features"] != EXPANDED
        or freeze["training_start"] != cfg["split"]["training_start"]
        or freeze["representation"] != "expanded"
        or freeze["config"]["boosting"] != HISTORY_DEFAULT["boosting"]
    ):
        raise WorkflowError("Selected pipeline or source differs")
    evidence = {}
    for legacy, digest in freeze["tuning_evidence"].items():
        path = resolve_bound_path(legacy, digest, relocation)
        evidence["frozen_tuning/" + path.name] = digest

    # Verify that confirmation access followed its recorded reservation.
    events = _prior_journal(selection / "exposures.jsonl")
    if (
        events != selected["complete_exposure_log"]
        or not events
        or events[-1]["state"] != "completed"
    ):
        raise WorkflowError(
            "Historical confirmation exposure is not consistent/completed"
        )
    pop = selected["confirmation"]["population"]
    bound_hash = hash_object({k: pop[k] for k in ["key_sha256", "scored_rows"]})
    phase = None
    for event in events:
        if (
            event["freeze_hash"] != hash_object(freeze)
            or event["source_sha256"] != source_hash
            or event["history_identity"] != hm["identity"]
            or event["boundaries"] != freeze["confirmation"]
        ):
            raise WorkflowError("Historical exposure differs from freeze")
        state = event["state"]
        if state == "reserved":
            if (
                phase == "completed"
                or event["population_status"] != "pending"
                or event["population_hash"] is not None
            ):
                raise WorkflowError("Invalid historical reservation")
        elif state == "population_bound":
            if phase != "reserved" or event["population_hash"] != bound_hash:
                raise WorkflowError("Invalid historical binding")
        elif state == "running":
            if phase != "population_bound":
                raise WorkflowError("Invalid historical running state")
        elif state == "completed":
            if phase != "running":
                raise WorkflowError("Invalid historical completion")
        elif state not in ["failed", "interrupted", "possibly_exposed"]:
            raise WorkflowError("Invalid historical exposure state")
        phase = state

    # Require independent acceptance of the saved historical evidence.
    accepted = read_json(reports / "acceptance.json")
    if (
        accepted["status"] != "passed"
        or accepted["experiment_id"] != expected["experiment_id"]
    ):
        raise WorkflowError("Corrected historical evidence has not passed")
    if cfg.get("fixture"):
        prior_check = {"status": "passed_fixture", "fixture": True}
    elif audit_predictions:
        prior_check = audit_legacy_predictions(selection, reports, selected)
    else:
        # Only the caller with an accepted frozen input receipt may use this path;
        # recursively recheck every historical cell's immutable bytes nonetheless.
        markers = list(selection.glob("cells/*/*/attempts/*/completion.json"))
        if len(markers) != 35:
            raise WorkflowError("Historical matrix completion count changed")
        for marker in markers:
            validate_manifest(marker)
        prior_check = {
            "status": "hash_revalidated",
            "tuning_cells": 33,
            "confirmation_cells": 2,
        }

    audit_path = hp.parent / hm["feature_audit"]

    # Bind accepted inputs by content hash, independently of their current paths.
    files = {
        "source": source_hash,
        "history_manifest": file_hash(hp),
        "preparation_manifest": file_hash(parent_path),
        "comparison_completion": file_hash(comparison / "completion.json"),
        "selected_completion": file_hash(selection / "selected_completion.json"),
        "selected_configuration": file_hash(selection / "selected_configuration.json"),
        "corrected_acceptance": file_hash(reports / "acceptance.json"),
        **evidence,
    }
    content = {
        "schema_version": 1,
        "files": files,
        "source_sha256": source_hash,
        "history_identity": hm["identity"],
        "comparison_identity": cm["identity"],
        "selection_identity": expected["experiment_id"],
        "fixture": bool(cfg.get("fixture")),
    }
    return {
        **content,
        "identity": hash_object(content),
        "paths": {
            "source": str(source),
            "history_manifest": str(hp),
            "table": str(table.resolve()),
            "feature_audit": str(audit_path.resolve()),
            "target_eligibility": str((hp.parent / hm["target_eligibility"]).resolve()),
            "coverage": str(
                (audit_path.parent / "station_year_coverage.parquet").resolve()
            ),
            "comparison_run": str(comparison),
            "selection_run": str(selection),
            "selection_reports": str(reports),
            "preparation_manifest": str(Path(parent_path).resolve()),
        },
        "original_history_producer": hm["producer"],
        "selected_settings": {
            "features": freeze["features"],
            "representation": "expanded",
            "boosting": freeze["config"]["boosting"],
        },
        "source_audit": {
            k: original_audit[k]
            for k in ["source_scope", "forecast_examples", "timing"]
        },
        "prior_verification": prior_check,
    }


def descriptive_context(paths, cfg):
    import pandas as pd

    # Read coverage and timing metadata without using final target values.
    hm = _manifest(paths["history_manifest"])
    audit = read_json(Path(paths["feature_audit"]))
    coverage_path = Path(paths["coverage"])
    if (
        str(coverage_path.relative_to(Path(paths["history_manifest"]).parent))
        not in hm["artifacts"]
    ):
        raise WorkflowError(
            "Coverage sidecar is not manifest-bound", 3, "input_contract"
        )
    coverage = pd.read_parquet(coverage_path)
    eras = []
    for start, end in [
        (1950, 1979),
        (1980, 1999),
        (2000, 2004),
        (2005, 2009),
        (2010, 2015),
        (2016, 2020),
        (2021, 2025),
    ]:
        part = coverage[coverage.year.between(start, end)]
        eras.append(
            {
                "start": start,
                "end": end,
                "stations": int(part.STATION.nunique()),
                **{
                    k: int(part[k].sum())
                    for k in [
                        "station_days",
                        "valid_tmin",
                        "valid_tmax",
                        "missing_latitude",
                        "missing_longitude",
                        "missing_elevation",
                    ]
                },
            }
        )
    timing = audit["timing"]
    categories = timing["clock_categories"]
    known = categories.get("known_clock", 0) + categories.get("end_of_day_2400", 0)
    return {
        "schema_version": 1,
        "station_year_coverage": eras,
        "timing": timing,
        "availability": cfg["availability"],
        "time_predictor_used": False,
        "timing_sensitivity": {
            "status": "not_feasible" if not known else "retain_accepted002_assessment",
            "reason": (
                "No interpretable clocks in the accepted source."
                if not known
                else "Feature003 preserves accepted002 timing evidence; no new time predictor or selection."
            ),
        },
        "limitations": [
            "Retrospective daily-summary availability is assumed; operational publication timing is unverified.",
            "Daily extrema do not identify an hourly temperature profile.",
            "Changing station/location coverage, missingness and historical climate can confound comparisons.",
            "Station errors are spatially dependent; the observed network is not a random sample of locations.",
        ],
    }
