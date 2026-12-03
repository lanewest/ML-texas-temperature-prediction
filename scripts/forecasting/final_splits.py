"""Final-only calendar partitions; evaluation reads require a durable reservation."""

from pathlib import Path
import numpy as np
import pandas as pd
from .artifacts import WorkflowError, key_hash, read_json, atomic_json
from .final_config import validate_final_config

METADATA = [
    "STATION",
    "DATE",
    "target_date",
    "target_tmax",
    "TMAX",
    "LATITUDE",
    "LONGITUDE",
    "ELEVATION",
]


def validate_rows(frame):
    # Require unique station/day keys, usable targets, and an exact one-day horizon.
    if (
        frame.empty
        or frame.STATION.isna().any()
        or (frame.STATION.astype(str).str.len() == 0).any()
    ):
        raise WorkflowError(
            "Empty/invalid forecasting population", 5, "population_validation"
        )
    if frame.duplicated(["STATION", "target_date"]).any():
        raise WorkflowError(
            "Duplicate final station/target keys", 5, "population_validation"
        )
    if not (frame.DATE + pd.Timedelta(days=1)).equals(frame.target_date):
        raise WorkflowError(
            "Final horizon is not exact next calendar day", 5, "population_validation"
        )
    if not frame.DATE.equals(frame.DATE.dt.normalize()) or not frame.target_date.equals(
        frame.target_date.dt.normalize()
    ):
        raise WorkflowError(
            "Forecast dates are not calendar days", 5, "population_validation"
        )
    if not np.isfinite(frame.target_tmax).all():
        raise WorkflowError(
            "Prepared history contains an unusable target", 5, "population_validation"
        )


def read_training(table, cfg, columns=None):
    # Read only the allowed training dates and enforce target availability.
    validate_final_config(cfg)
    split = cfg["split"]
    names = list(dict.fromkeys([*METADATA, *(columns or [])]))
    frame = pd.read_parquet(
        table,
        columns=names,
        filters=[
            ("target_date", ">=", pd.Timestamp(split["training_start"])),
            ("target_date", "<=", pd.Timestamp(split["training_target_end"])),
        ],
    )
    validate_rows(frame)

    # Exclude missing current TMAX before fitting statistics or the model.
    eligible = np.isfinite(frame.TMAX)
    excluded = int((~eligible).sum())
    candidate = len(frame)
    frame = (
        frame.loc[eligible]
        .sort_values(["STATION", "target_date"])
        .reset_index(drop=True)
    )
    if frame.empty or frame.target_date.max() >= pd.Timestamp(split["first_issue_day"]):
        raise WorkflowError(
            "Training labels are unavailable before first issue",
            5,
            "training_availability",
        )
    frame.attrs.update(
        target_bearing_rows=candidate, excluded_missing_current_tmax=excluded
    )
    return frame


def population_record(frame, cfg, training):
    # Describe the exact eligible station/date population and its exclusions.
    validate_rows(frame)
    split = cfg["split"]
    start = split["training_start"] if training else split["evaluation_start"]
    end = split["training_target_end"] if training else split["evaluation_end"]
    if (
        not frame.target_date.between(pd.Timestamp(start), pd.Timestamp(end)).all()
        or not np.isfinite(frame.TMAX).all()
    ):
        raise WorkflowError(
            "Population violates declared boundaries/eligibility",
            5,
            "population_validation",
        )
    digest = key_hash(
        zip(frame.STATION.astype(str), frame.target_date.dt.strftime("%Y-%m-%d"))
    )
    n = len(frame)
    return {
        "schema_version": 1,
        "n": n,
        "training_rows" if training else "scored_rows": n,
        "key_sha256": digest,
        "actual_min": str(frame.target_date.min().date()),
        "actual_max": str(frame.target_date.max().date()),
        "declared_start": start,
        "declared_end": end,
        "first_issue_day": split["first_issue_day"],
        "availability_assumption": cfg["availability"],
        "fixture": bool(cfg.get("fixture")),
    }


def source_accounting(audit_path, cfg, frame, training):
    # Reconcile modeling exclusions with the preparation audit.
    split = cfg["split"]
    start = split["training_start"] if training else split["evaluation_start"]
    end = split["first_issue_day"] if training else split["evaluation_end"]
    audit = pd.read_parquet(
        audit_path,
        filters=[
            ("target_date", ">=", pd.Timestamp(start)),
            ("target_date", "<=", pd.Timestamp(end)),
        ],
    )
    fields = [
        "candidate_issue_rows",
        "usable_target_rows",
        "unusable_target_measurement",
        "missing_target_observation",
    ]
    totals = {k: int(audit[k].sum()) for k in fields}
    boundary = (
        int(
            audit.loc[
                audit.target_date > pd.Timestamp(split["training_target_end"]),
                "usable_target_rows",
            ].sum()
        )
        if training
        else 0
    )
    missing = frame.attrs["excluded_missing_current_tmax"]
    if (
        totals["candidate_issue_rows"] != sum(totals[k] for k in fields[1:])
        or totals["usable_target_rows"] != len(frame) + missing + boundary
    ):
        raise WorkflowError(
            "Source/target/current/boundary exclusions do not reconcile",
            5,
            "population_accounting",
        )
    return {
        "source": totals,
        "target_bearing_candidate_rows": totals["usable_target_rows"],
        "selected_rows": len(frame),
        "excluded_missing_current_tmax": missing,
        "excluded_boundary_buffer": boundary,
        "scope": "Observed issue station-days; exact usable targets; no fabricated missing issue rows",
    }


def read_evaluation(table, cfg, lineage, eid, freeze_hash, columns=None):
    from .final_experiments import require_exposure

    # Require an exposure reservation before reading final-test observations.
    require_exposure(
        lineage,
        eid,
        freeze_hash,
        ["reserved", "population_bound", "running", "completed"],
    )
    validate_final_config(cfg)
    split = cfg["split"]
    names = list(dict.fromkeys([*METADATA, *(columns or [])]))

    # Read final targets only after the reservation guard has passed.
    frame = pd.read_parquet(
        table,
        columns=names,
        filters=[
            ("target_date", ">=", pd.Timestamp(split["evaluation_start"])),
            ("target_date", "<=", pd.Timestamp(split["evaluation_end"])),
        ],
    )
    validate_rows(frame)
    eligible = np.isfinite(frame.TMAX)
    candidate = len(frame)
    missing = int((~eligible).sum())
    frame = (
        frame.loc[eligible]
        .sort_values(["STATION", "target_date"])
        .reset_index(drop=True)
    )
    if frame.empty:
        raise WorkflowError("No eligible final rows", 5, "empty_final_population")
    frame.attrs.update(
        target_bearing_rows=candidate, excluded_missing_current_tmax=missing
    )
    return frame


def materialize_population(bundle, cfg, run, lineage, eid, kind="primary"):
    import shutil
    from .artifacts import hash_object, file_hash
    from .final_experiments import (
        require_exposure,
        namespace,
        get_fit_attempt,
        publish_checkpoint,
        validate_checkpoint,
        execution_paths,
    )

    # Freeze scored keys before a reserved scoring attempt can proceed.
    run = Path(run)
    freeze = read_json(run / "final_freeze.json")
    digest = hash_object(freeze)
    event = require_exposure(lineage, eid, digest, ["reserved"])
    paths = execution_paths(run, bundle)
    base = namespace(run, kind)

    # Stage population artifacts before publishing their accepted checkpoint.
    directory = base / "population"
    marker = base / "population_completion.json"
    if marker.exists():
        validate_checkpoint(
            marker,
            digest,
            ["population/final_keys.parquet", "population/final_population.json"],
        )
        pop = read_json(directory / "final_population.json")
        if (
            pop["exposure_id"] != eid
            or pop["freeze_hash"] != digest
            or pop["fit_hash"] != event["fit_hash"]
        ):
            raise WorkflowError(
                "Accepted final population belongs to a different exposure/fit",
                5,
                "population_identity",
            )
        return pop
    fit = get_fit_attempt(run, kind)
    if file_hash(fit / "pipeline.joblib") != event["fit_hash"]:
        raise WorkflowError(
            "Reservation changed fitted pipeline", 5, "population_identity"
        )
    frame = read_evaluation(paths["table"], cfg, lineage, eid, digest)
    pop = population_record(frame, cfg, False)
    pop.update(
        exclusions=source_accounting(paths["target_eligibility"], cfg, frame, False),
        freeze_hash=digest,
        fit_hash=event["fit_hash"],
        exposure_id=eid,
        source_sha256=freeze["source_sha256"],
        history_identity=freeze["history_identity"],
    )
    coverage = pd.read_parquet(paths["coverage"])
    years = cfg["split"]
    part = coverage[
        coverage.year.between(
            int(years["evaluation_start"][:4]), int(years["evaluation_end"][:4])
        )
    ]
    pop["station_universe"] = sorted(part.STATION.astype(str).unique().tolist())
    if not set(frame.STATION.astype(str)) <= set(pop["station_universe"]):
        raise WorkflowError("Scored station absent from source coverage")
    keys = frame[["STATION", "target_date"]].copy()
    stage = directory / "attempts" / event["attempt_id"]
    stage.mkdir(parents=True, exist_ok=True)
    keys.to_parquet(stage / "final_keys.parquet", index=False)
    atomic_json(stage / "final_population.json", pop)
    publish_checkpoint(
        stage,
        "completion.json",
        digest,
        ["final_keys.parquet", "final_population.json"],
        {
            "status": "passed",
            "key_sha256": pop["key_sha256"],
            "scored_rows": pop["scored_rows"],
            "exclusions_reconciled": True,
        },
    )
    directory.mkdir(parents=True, exist_ok=True)
    for name in ["final_keys.parquet", "final_population.json"]:
        shutil.copyfile(stage / name, directory / name)
    publish_checkpoint(
        base,
        "population_completion.json",
        digest,
        [
            "population/final_keys.parquet",
            "population/final_population.json",
            str((stage / "completion.json").relative_to(base)),
        ],
        {
            "status": "passed",
            "key_sha256": pop["key_sha256"],
            "scored_rows": pop["scored_rows"],
            "reserved_before_access": True,
        },
    )
    return pop
