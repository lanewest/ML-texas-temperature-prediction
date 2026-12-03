"""Feature002 populations with independent fit histories and shared001 scored keys."""

from pathlib import Path
import pandas as pd
from .artifacts import (
    validate_manifest,
    read_json,
    atomic_json,
    key_hash,
    WorkflowError,
)
from .splits import fold_masks, population_accounting, source_target_accounting


def history_paths(manifest):
    # Resolve the history table and its bound preparation sidecars.
    path = Path(manifest).resolve()
    m = validate_manifest(path)
    required = [
        "history_table",
        "feature_schema",
        "feature_audit",
        "target_eligibility",
    ]
    if not all(k in m and m[k] in m["artifacts"] for k in required):
        raise WorkflowError("Incomplete history artifact contract")
    return m, {k: path.parent / m[k] for k in required}


def materialize_history_populations(
    manifest, reference_run, cfg, directory, histories=None
):
    # Freeze shared scored keys for both historical training starts.
    m, paths = history_paths(manifest)
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(
        paths["history_table"],
        columns=["STATION", "DATE", "target_date", "TMAX", "target_tmax"],
        filters=[("target_date", "<=", pd.Timestamp("2015-12-31"))],
    )
    if df.duplicated(["STATION", "target_date"]).any() or not (
        df.DATE + pd.Timedelta(days=1)
    ).equals(df.target_date):
        raise WorkflowError("Invalid history keys or target alignment")
    audit = pd.read_parquet(paths["target_eligibility"])
    results = []
    validate_manifest(Path(reference_run) / "population/completion.json")

    # Keep evaluation keys identical for the full- and recent-history candidates.
    for fold in cfg["tuning_folds"]:
        original = read_json(
            Path(reference_run) / "population" / (fold["id"] + ".json")
        )
        keys = pd.read_parquet(
            Path(reference_run) / "population" / (fold["id"] + ".parquet")
        )
        if (
            key_hash(zip(keys.STATION, keys.target_date.dt.strftime("%Y-%m-%d")))
            != original["key_sha256"]
        ):
            raise WorkflowError("Reference keys mismatch")
        for start in histories or cfg["training_starts"]:
            f = {**fold, "train_start": start}
            train, val = fold_masks(df, f)
            actual = (
                df.loc[val, ["STATION", "target_date"]]
                .sort_values(["STATION", "target_date"])
                .reset_index(drop=True)
            )
            if not actual.equals(keys):
                raise WorkflowError("History scored keys differ from001")
            accounting = population_accounting(df, f, train, val)
            tr = df.loc[train, ["STATION", "target_date"]]
            record = {
                "schema_version": 1,
                "fold": f,
                "history_start": start,
                "training_rows": int(train.sum()),
                "training_key_sha256": key_hash(
                    zip(tr.STATION, tr.target_date.dt.strftime("%Y-%m-%d"))
                ),
                "scored_rows": int(val.sum()),
                "key_sha256": original["key_sha256"],
                "actual_training_min": str(df.loc[train, "target_date"].min().date()),
                "actual_training_max": str(df.loc[train, "target_date"].max().date()),
                "eligibility_accounting": accounting,
                "source_target_exclusions": source_target_accounting(
                    audit, f, accounting
                ),
                "publication_availability_verified": False,
            }
            name = f"{fold['id']}_{start[:4]}"
            atomic_json(out / (name + ".json"), record)
            actual.to_parquet(out / (name + ".parquet"), index=False)
            results.append(record)
    return results


def materialize_confirmation_population(manifest, cfg, freeze, root, exposure_id):
    """The durable reservation is checked before the first confirmation read."""
    from .history_experiments import require_reserved_exposure
    from .artifacts import hash_object

    require_reserved_exposure(root, exposure_id, hash_object(freeze))
    _, paths = history_paths(manifest)
    fold = {
        k: cfg["confirmation"][k]
        for k in [
            "train_target_end",
            "first_issue_day",
            "evaluation_start",
            "evaluation_end",
        ]
    }
    fold.update(id="confirmation", train_start=freeze["training_start"])
    frame = pd.read_parquet(
        paths["history_table"],
        columns=["STATION", "DATE", "target_date", "TMAX", "target_tmax"],
        filters=[
            ("target_date", ">=", pd.Timestamp(fold["train_start"])),
            ("target_date", "<=", pd.Timestamp("2020-12-31")),
        ],
    )
    if frame.duplicated(["STATION", "target_date"]).any() or not (
        frame.DATE + pd.Timedelta(days=1)
    ).equals(frame.target_date):
        raise WorkflowError("Invalid confirmation keys/alignment")
    train, val = fold_masks(frame, fold)
    keys = (
        frame.loc[val, ["STATION", "target_date"]]
        .sort_values(["STATION", "target_date"])
        .reset_index(drop=True)
    )
    tr = frame.loc[train, ["STATION", "target_date"]]
    accounting = population_accounting(frame, fold, train, val)
    audit = pd.read_parquet(paths["target_eligibility"])
    pop = {
        "schema_version": 1,
        "fold": fold,
        "training_rows": int(train.sum()),
        "scored_rows": len(keys),
        "key_sha256": key_hash(
            zip(keys.STATION, keys.target_date.dt.strftime("%Y-%m-%d"))
        ),
        "training_key_sha256": key_hash(
            zip(tr.STATION, tr.target_date.dt.strftime("%Y-%m-%d"))
        ),
        "actual_training_min": str(frame.loc[train, "target_date"].min().date()),
        "actual_training_max": str(frame.loc[train, "target_date"].max().date()),
        "eligibility_accounting": accounting,
        "source_target_exclusions": source_target_accounting(audit, fold, accounting),
        "publication_availability_verified": False,
        "freeze_hash": hash_object(freeze),
        "exposure_id": exposure_id,
    }
    out = Path(root) / "population"
    name = "confirmation_" + fold["train_start"][:4]
    keys.to_parquet(out / (name + ".parquet"), index=False)
    atomic_json(out / (name + ".json"), pop)
    return pop
