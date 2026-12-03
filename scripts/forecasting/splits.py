"""Fixed target-date boundaries, never inferred from available observations."""

from datetime import date
import numpy as np
import pandas as pd
from .artifacts import WorkflowError

EXPECTED = [
    ("fold1", "1999-12-30", "1999-12-31", "2000-01-01", "2004-12-31"),
    ("fold2", "2004-12-30", "2004-12-31", "2005-01-01", "2009-12-31"),
    ("fold3", "2009-12-30", "2009-12-31", "2010-01-01", "2015-12-31"),
]


def validate_folds(folds):
    # Require shared chronological windows with training targets available before issue.
    try:
        actual = [
            (
                f["id"],
                f["train_target_end"],
                f["first_issue_day"],
                f["evaluation_start"],
                f["evaluation_end"],
            )
            for f in folds
        ]
        if actual != EXPECTED or any(f["train_start"] != "1950-01-01" for f in folds):
            raise ValueError("Unapproved temporal folds")
    except (KeyError, TypeError, ValueError) as e:
        raise WorkflowError(str(e), 2, "invalid_folds") from e


def fold_masks(frame, fold):
    # Select eligible training and later validation rows by exact target dates.
    target = pd.to_datetime(frame["target_date"])

    # Require usable targets and current TMAX for the common baseline population.
    eligible = np.isfinite(frame["target_tmax"]) & np.isfinite(frame["TMAX"])
    train = eligible & target.between(fold["train_start"], fold["train_target_end"])
    val = eligible & target.between(fold["evaluation_start"], fold["evaluation_end"])
    if not train.any() or not val.any():
        raise WorkflowError(f'Empty training/scoring population for {fold["id"]}')
    if target[train].max() >= pd.Timestamp(fold["first_issue_day"]):
        raise WorkflowError("Training target not available before fixed issue day")
    return train, val


def population_accounting(frame, fold, train, val):
    """Mutually exclusive exclusions from the target-bearing forecasting table."""
    target = pd.to_datetime(frame.target_date)
    if not np.isfinite(frame.target_tmax).all():
        raise WorkflowError("Forecast table contains unusable targets")
    before_issue = target.between(fold["train_start"], fold["first_issue_day"])
    buffer = before_issue & (target > pd.Timestamp(fold["train_target_end"]))
    missing = before_issue & ~buffer & ~np.isfinite(frame.TMAX)
    evaluation = target.between(fold["evaluation_start"], fold["evaluation_end"])
    result = {
        "scope": "Rows already bearing an exact usable target; missing target exclusions are reported separately.",
        "training": {
            "candidate_rows": int(before_issue.sum()),
            "selected_rows": int(train.sum()),
            "excluded_missing_current_tmax": int(missing.sum()),
            "excluded_boundary_buffer": int(buffer.sum()),
        },
        "evaluation": {
            "candidate_rows": int(evaluation.sum()),
            "selected_rows": int(val.sum()),
            "excluded_missing_current_tmax": int(
                (evaluation & ~np.isfinite(frame.TMAX)).sum()
            ),
            "excluded_boundary_buffer": 0,
        },
    }
    for group in ["training", "evaluation"]:
        row = result[group]
        if (
            row["candidate_rows"]
            != row["selected_rows"]
            + row["excluded_missing_current_tmax"]
            + row["excluded_boundary_buffer"]
        ):
            raise WorkflowError("Population exclusion reconciliation failed")
    return result


def source_target_accounting(audit_table, fold, accounting):
    # Reconcile unavailable targets against the source-date audit.
    result = {}
    for group, start, end in [
        ("training", fold["train_start"], fold["first_issue_day"]),
        ("evaluation", fold["evaluation_start"], fold["evaluation_end"]),
    ]:
        rows = audit_table[
            audit_table.target_date.between(pd.Timestamp(start), pd.Timestamp(end))
        ]
        totals = {
            k: int(rows[k].sum())
            for k in [
                "candidate_issue_rows",
                "usable_target_rows",
                "unusable_target_measurement",
                "missing_target_observation",
            ]
        }
        if (
            totals["candidate_issue_rows"]
            != sum(
                totals[k]
                for k in [
                    "usable_target_rows",
                    "unusable_target_measurement",
                    "missing_target_observation",
                ]
            )
            or totals["usable_target_rows"] != accounting[group]["candidate_rows"]
        ):
            raise WorkflowError(
                "Source target exclusions disagree with forecasting population"
            )
        result[group] = totals
    return {
        "status": "reconciled",
        "scope": "Retained observed issue station-days grouped by next-day target date; absent issue rows are not fabricated.",
        "counts": result,
    }


def materialize_populations(table, cfg, directory, target_audit_path=None):
    from pathlib import Path
    from .artifacts import atomic_json, key_hash

    # Save common scored keys so every candidate evaluates the same observations.
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(
        table,
        columns=["STATION", "DATE", "target_date", "TMAX", "target_tmax"],
        filters=[("target_date", "<=", pd.Timestamp("2015-12-31"))],
    )
    if not (pd.to_datetime(frame.DATE) + pd.Timedelta(days=1)).equals(
        pd.to_datetime(frame.target_date)
    ):
        raise WorkflowError("Invalid next-day target alignment")
    if frame.duplicated(["STATION", "target_date"]).any():
        raise WorkflowError("Duplicate forecast keys")
    audit_path = (
        Path(target_audit_path)
        if target_audit_path is not None
        else Path(table).parent / "audit/target_eligibility_by_date.parquet"
    )
    target_audit = pd.read_parquet(audit_path) if audit_path.exists() else None
    manifests = []
    for f in cfg["folds"]:
        train, val = fold_masks(frame, f)
        scored = (
            frame.loc[val, ["STATION", "target_date"]]
            .sort_values(["STATION", "target_date"])
            .reset_index(drop=True)
        )
        h = key_hash(zip(scored.STATION, scored.target_date.dt.strftime("%Y-%m-%d")))
        scored.to_parquet(out / (f["id"] + ".parquet"), index=False)
        eval_all = frame.target_date.between(
            pd.Timestamp(f["evaluation_start"]), pd.Timestamp(f["evaluation_end"])
        )
        m = {
            "schema_version": 1,
            "fold": f,
            "training_rows": int(train.sum()),
            "scored_rows": len(scored),
            "eligible_evaluation_targets": int(eval_all.sum()),
            "excluded_missing_current_tmax": int(eval_all.sum() - val.sum()),
            "actual_training_min": str(frame.loc[train, "target_date"].min().date()),
            "actual_training_max": str(frame.loc[train, "target_date"].max().date()),
            "key_serialization_version": 1,
            "key_sha256": h,
            "availability_assertion": "passes_declared_calendar_assumption",
            "publication_availability_verified": False,
        }
        m["eligibility_accounting"] = population_accounting(frame, f, train, val)
        m["source_target_exclusions"] = (
            source_target_accounting(target_audit, f, m["eligibility_accounting"])
            if target_audit is not None
            else {
                "status": "unavailable",
                "reason": "No source target eligibility sidecar provided; missing targets cannot be counted from the forecasting table.",
            }
        )
        atomic_json(out / (f["id"] + ".json"), m)
        manifests.append(m)
    return manifests
