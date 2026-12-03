"""Scientific error aggregation; fitting and orchestration are added separately."""

import math
import numpy as np
from .artifacts import WorkflowError


def error_sums(target, prediction):
    # Accumulate signed, absolute, and squared errors in float64 precision.
    y = np.asarray(target, dtype="float64")
    p = np.asarray(prediction, dtype="float64")
    if (
        y.ndim != 1
        or p.shape != y.shape
        or not len(y)
        or not np.isfinite(y).all()
        or not np.isfinite(p).all()
    ):
        raise WorkflowError("Empty, mismatched or nonfinite predictions/targets")

    # Use prediction minus observation so positive bias means overprediction.
    err = p - y
    return {
        "n": len(y),
        "sum_abs_error": float(np.abs(err).sum()),
        "sum_squared_error": float(np.square(err).sum()),
        "sum_error": float(err.sum()),
    }


def aggregate_metrics(records, baseline_mae=None):
    # Pool error totals before calculating MAE, RMSE, bias, and skill.
    n = sum(r["n"] for r in records)
    if not n:
        raise WorkflowError("No scored rows")

    # Pool error sums rather than averaging fold metrics with unequal row counts.
    sums = {
        k: sum(r[k] for r in records)
        for k in ["sum_abs_error", "sum_squared_error", "sum_error"]
    }
    mae = sums["sum_abs_error"] / n
    result = {
        "n": n,
        **sums,
        "mae_c": mae,
        "rmse_c": math.sqrt(sums["sum_squared_error"] / n),
        "bias_c": sums["sum_error"] / n,
    }

    # Report relative MAE skill only when the persistence denominator is positive.
    if baseline_mae is not None:
        result["mae_skill"] = 1 - mae / baseline_mae if baseline_mae > 0 else None
        if baseline_mae == 0:
            result["skill_undefined_reason"] = "zero_persistence_mae"
    return result


def persistence_report(table, audit, config):
    import pandas as pd
    from .splits import fold_masks
    from .artifacts import ROOT, read_json

    # Reproduce the reference baseline on each chronological fold.
    frame = pd.read_parquet(
        table, columns=["STATION", "DATE", "target_date", "target_tmax", "TMAX"]
    )
    scores = []
    for fold in config["folds"]:
        train, val = fold_masks(frame, fold)
        eligible = frame["target_date"].between(
            pd.Timestamp(fold["evaluation_start"]), pd.Timestamp(fold["evaluation_end"])
        )
        metrics = aggregate_metrics(
            [error_sums(frame.loc[val, "target_tmax"], frame.loc[val, "TMAX"])]
        )
        scores.append(
            {
                "validation_years": fold["evaluation_start"][:4]
                + "–"
                + fold["evaluation_end"][:4],
                "latest_training_target": str(
                    frame.loc[train, "target_date"].max().date()
                ),
                "declared_training_target_end": fold["train_target_end"],
                "first_validation_issue_date": fold["first_issue_day"],
                "eligible_validation_rows": int(eligible.sum()),
                "scored_rows": int(val.sum()),
                "persistence_mae_c": round(metrics["mae_c"], 5),
                "metrics": metrics,
                "publication_availability_verified": False,
            }
        )

    # Require the historical baseline unless a population change is documented.
    expected = config["reference_baseline"]
    matches = all(
        s["scored_rows"] == n and s["persistence_mae_c"] == m
        for s, n, m in zip(scores, expected["scored_rows"], expected["mae_c_rounded_5"])
    )
    if not matches and not config.get("population_change", {}).get("reason"):
        raise WorkflowError(
            "Baseline population/scores differ; an explicit intentional population_change.reason is required"
        )
    return {
        "schema_version": 1,
        "audit": audit,
        "annual_coverage": audit["annual_coverage"],
        "validation": scores,
        "reference_reconciliation": {
            "matches": matches,
            "expected": expected,
            "reason": config.get("population_change", {}).get("reason"),
        },
        "availability_assumption": config["availability"],
    }


def rank_candidates(records):
    # Rank complete candidates by unrounded error, runtime, and identifier.
    groups = {}
    for r in records:
        if r.get("status") != "completed":
            raise WorkflowError(
                "Ranking only accepts eligible completed candidate aggregates"
            )
        mae = r["metrics"]["mae_c"]
        elapsed = r["fit_seconds"]
        if not math.isfinite(mae) or not math.isfinite(elapsed):
            raise WorkflowError("Nonfinite ranking input")
        groups.setdefault(r["family"], []).append(r)
    return {
        family: [
            r["candidate_id"]
            for r in sorted(
                group,
                key=lambda r: (
                    r["metrics"]["mae_c"],
                    r["fit_seconds"],
                    r["candidate_id"],
                ),
            )
        ]
        for family, group in groups.items()
    }


def prediction_metrics(frame, predictions, keys):
    import pandas as pd

    # Require the frozen scored keys before calculating grouped errors.
    actual = list(
        zip(
            frame.STATION.astype(str),
            pd.to_datetime(frame.target_date).dt.strftime("%Y-%m-%d"),
        )
    )
    expected = list(
        zip(
            keys.STATION.astype(str),
            pd.to_datetime(keys.target_date).dt.strftime("%Y-%m-%d"),
        )
    )
    if actual != expected or len(actual) != len(set(actual)):
        raise WorkflowError("Predictions do not match frozen ordered scored keys")

    # Compare both methods on the same frozen observations.
    baseline = aggregate_metrics([error_sums(frame.target_tmax, frame.TMAX)])
    result = aggregate_metrics(
        [error_sums(frame.target_tmax, predictions)], baseline["mae_c"]
    )
    p = np.asarray(predictions, dtype="float64")
    target = frame.target_tmax.to_numpy(dtype="float64")
    stations = []
    seasons = []

    # Calculate per-station errors without changing pooled observation weights.
    for sid, idx in frame.groupby("STATION", sort=True).indices.items():
        stations.append(
            {
                "STATION": str(sid),
                **aggregate_metrics([error_sums(target[idx], p[idx])]),
            }
        )

    # Assign target dates to the fixed calendar seasons.
    months = pd.to_datetime(frame.target_date).dt.month.to_numpy()
    for season, values in [
        ("DJF", [12, 1, 2]),
        ("MAM", [3, 4, 5]),
        ("JJA", [6, 7, 8]),
        ("SON", [9, 10, 11]),
    ]:
        mask = np.isin(months, values)
        seasons.append(
            {
                "season": season,
                **(
                    aggregate_metrics([error_sums(target[mask], p[mask])])
                    if mask.any()
                    else {"n": 0, "mae_c": None, "rmse_c": None, "bias_c": None}
                ),
            }
        )
    result["mean_station_mae_c"] = float(np.mean([r["mae_c"] for r in stations]))
    return result, stations, seasons


def fit_cell(request):
    from pathlib import Path
    import pandas as pd
    import time
    from .artifacts import FEATURES, atomic_json, read_json, key_hash
    from .models import (
        make_model,
        fit_metadata,
        serializable,
        validate_boosting_training,
    )
    from .splits import fold_masks

    # Fit one fresh candidate on training rows and score its later validation rows.
    cfg = request["config"]
    fold = request["fold"]
    candidate = request["candidate"]
    out = Path(request["attempt"])
    cols = list(
        dict.fromkeys(["STATION", "DATE", "target_date", "target_tmax", *FEATURES])
    )

    # Load only the dates and columns needed by this fold.
    frame = pd.read_parquet(
        request["input"],
        columns=cols,
        filters=[
            ("target_date", ">=", pd.Timestamp(fold["train_start"])),
            ("target_date", "<=", pd.Timestamp(fold["evaluation_end"])),
        ],
    )
    if np.isinf(frame[FEATURES].to_numpy()).any():
        raise WorkflowError("Infinite model predictors")
    if not (pd.to_datetime(frame.DATE) + pd.Timedelta(days=1)).equals(
        pd.to_datetime(frame.target_date)
    ):
        raise WorkflowError("Invalid target-date alignment")

    # Separate training targets from later scored targets before fitting.
    train, val = fold_masks(frame, fold)
    scored = (
        frame.loc[val].sort_values(["STATION", "target_date"]).reset_index(drop=True)
    )
    keys = pd.read_parquet(request["keys"])
    metadata = read_json(Path(request["keys"]).with_suffix(".json"))
    if (
        key_hash(zip(keys.STATION, keys.target_date.dt.strftime("%Y-%m-%d")))
        != metadata["key_sha256"]
    ):
        raise WorkflowError("Population key integrity mismatch")

    # Create a new estimator and record parameters before the timed fit.
    model = make_model(candidate, cfg)
    fit_seconds = 0.0
    atomic_json(
        out / "resolved_parameters.json",
        {
            "candidate": candidate,
            "parameters": (
                serializable(model.get_params(deep=True)) if model is not None else {}
            ),
            "recorded_before_fit": True,
        },
    )

    # Persistence copies current TMAX and requires no training.
    if model is None:
        start = time.monotonic()
        prediction = scored.TMAX.to_numpy(dtype="float64")
        predict_seconds = time.monotonic() - start
    else:
        x = frame.loc[train, FEATURES].to_numpy(dtype="float32", copy=True)
        y = frame.loc[train, "target_tmax"].to_numpy(dtype="float32", copy=True)
        if candidate["family"] == "boosting":
            validate_boosting_training(x, FEATURES)
        start = time.monotonic()
        model.fit(x, y)
        fit_seconds = time.monotonic() - start
        del x, y
        start = time.monotonic()
        prediction = model.predict(
            scored[FEATURES].to_numpy(dtype="float32", copy=True)
        )
        predict_seconds = time.monotonic() - start

    # Calculate pooled, station, and seasonal evidence from saved scored keys.
    metrics, station, season = prediction_metrics(scored, prediction, keys)
    metrics.update(
        candidate_id=candidate["id"],
        family=candidate["family"],
        fold_id=fold["id"],
        fit_seconds=fit_seconds,
        predict_seconds=predict_seconds,
        key_sha256=metadata["key_sha256"],
        training_rows=int(train.sum()),
        actual_training_max=str(frame.loc[train, "target_date"].max().date()),
        publication_availability_verified=False,
    )
    fit = fit_metadata(model, candidate, FEATURES)
    metrics["raw_feature_count"] = fit["raw_feature_count"]
    metrics["transformed_feature_count"] = fit["transformed_feature_count"]
    predicted = scored[["STATION", "DATE", "target_date", "target_tmax", "TMAX"]].copy()
    predicted["prediction"] = np.asarray(prediction, dtype="float64")
    predicted["signed_error"] = predicted.prediction - predicted.target_tmax
    predicted.to_parquet(out / "predictions.parquet", index=False)
    pd.DataFrame(station).to_parquet(out / "station_metrics.parquet", index=False)
    atomic_json(out / "season_metrics.json", season)
    atomic_json(out / "metrics.json", metrics)
    atomic_json(out / "fit_metadata.json", fit)


def pilot_projection(cells, populations, cfg):
    from .models import candidates

    # Estimate full execution cost from the accepted pilot measurements.
    byid = {c["metrics"]["candidate_id"]: c for c in cells}
    first = populations[0]
    estimates = []
    for f in populations:
        for c in candidates(cfg):
            base = byid[
                (
                    "ridge10"
                    if c["family"] == "ridge"
                    else "GB1" if c["family"] == "boosting" else "persistence"
                )
            ]
            m = base["metrics"]
            tr = f["training_rows"] / first["training_rows"]
            er = f["scored_rows"] / first["scored_rows"]
            complexity = 1
            if c["family"] == "boosting":
                complexity = (
                    c["params"]["max_iter"]
                    / cfg["boosting"]["candidates"][0]["max_iter"]
                    * c["params"]["max_leaf_nodes"]
                    / cfg["boosting"]["candidates"][0]["max_leaf_nodes"]
                )
            overhead = max(
                0,
                base["resources"]["elapsed_seconds"]
                - m["fit_seconds"]
                - m["predict_seconds"],
            )
            seconds = (
                m["fit_seconds"] * tr * complexity
                + m["predict_seconds"] * er
                + overhead
            )
            estimates.append(
                {
                    "candidate_id": c["id"],
                    "fold_id": f["fold"]["id"],
                    "estimated_seconds": seconds,
                }
            )
    total = (
        sum(e["estimated_seconds"] for e in estimates)
        * cfg["pilot"]["projection_contingency"]
    )
    return {
        "schema_version": 1,
        "candidates": list(byid),
        "projected_seconds": total,
        "limit_seconds": cfg["resources"]["max_projected_budget_seconds"],
        "passed": total <= cfg["resources"]["max_projected_budget_seconds"],
        "estimates": estimates,
        "contingency": cfg["pilot"]["projection_contingency"],
        "formula": "fit_seconds*training_row_ratio*boosting_iteration_ratio*leaf_ratio + predict_seconds*evaluation_row_ratio + measured_worker_overhead; summed across matrix with contingency",
        "limitation": "Policy estimate, not a runtime guarantee or precise complexity law.",
    }


def collect_cells(run_dir, experiment_id, cfg):
    from pathlib import Path
    from .artifacts import (
        hash_object,
        recover_attempt,
        read_json,
        validate_cell_completion,
    )
    from .models import candidates

    # Collect verified results and retain the state of unfinished attempts.
    root = Path(run_dir)
    records = []
    states = []

    # Review each planned cell while retaining incomplete attempt diagnostics.
    for fold in cfg["folds"]:
        population = read_json(root / "population" / (fold["id"] + ".json"))
        for candidate in candidates(cfg):
            parent = root / "cells" / candidate["id"] / fold["id"] / "attempts"
            identity = hash_object(
                {
                    "experiment_id": experiment_id,
                    "candidate_id": candidate["id"],
                    "fold_id": fold["id"],
                }
            )
            accepted = None
            history = []
            base = {"candidate_id": candidate["id"], "fold_id": fold["id"]}
            state = {**base, "status": "pending"}
            for attempt in sorted(parent.glob("*")):
                if not attempt.is_dir():
                    continue
                status = recover_attempt(attempt, identity)
                state = {**base, **status, "attempt": str(attempt)}
                history.append(dict(state))
                if status["status"] == "completed":
                    validate_cell_completion(
                        attempt, identity, experiment_id, candidate["id"], fold["id"]
                    )
                    m = read_json(attempt / "metrics.json")
                    if (
                        m["candidate_id"] != candidate["id"]
                        or m["fold_id"] != fold["id"]
                        or m["key_sha256"] != population["key_sha256"]
                        or m["n"] != population["scored_rows"]
                    ):
                        raise WorkflowError(
                            "Completed cell disagrees with frozen population"
                        )
                    accepted = {
                        "metrics": m,
                        "resources": read_json(attempt / "resources.json"),
                        "attempt": str(attempt),
                        "reused": True,
                    }
            if accepted:
                records.append(accepted)
                state = {
                    **base,
                    "status": "completed",
                    "attempt": accepted["attempt"],
                    "resources": accepted["resources"],
                }
            state["attempt_history"] = history
            states.append(state)
    return records, states


def summarize_experiment(run_dir, experiment_id, cfg, reports_root):
    from pathlib import Path
    import pandas as pd
    from .artifacts import atomic_json, read_json
    from .models import candidates

    # Build comparison reports from saved predictions without fitting models.
    root = Path(run_dir)
    cells, states = collect_cells(root, experiment_id, cfg)
    declared = candidates(cfg)
    aggregates = []
    baseline_cells = {
        c["metrics"]["fold_id"]: c["metrics"]
        for c in cells
        if c["metrics"]["family"] == "persistence"
    }
    for candidate in declared:
        available = [
            c for c in cells if c["metrics"]["candidate_id"] == candidate["id"]
        ]
        if not available:
            continue
        bs = [
            baseline_cells[c["metrics"]["fold_id"]]
            for c in available
            if c["metrics"]["fold_id"] in baseline_cells
        ]
        if len(bs) != len(available):
            raise WorkflowError("A comparison lacks matching persistence evidence")
        baseline = aggregate_metrics(bs)["mae_c"]
        metrics = aggregate_metrics([c["metrics"] for c in available], baseline)
        station_records = {}
        season_records = {}
        for c in available:
            for row in pd.read_parquet(
                Path(c["attempt"]) / "station_metrics.parquet"
            ).to_dict("records"):
                station_records.setdefault(row["STATION"], []).append(row)
            for row in read_json(Path(c["attempt"]) / "season_metrics.json"):
                if row["n"]:
                    season_records.setdefault(row["season"], []).append(row)
        station = [
            {"STATION": sid, **aggregate_metrics(rows)}
            for sid, rows in sorted(station_records.items())
        ]
        metrics["mean_station_mae_c"] = float(np.mean([r["mae_c"] for r in station]))
        season = [
            {"season": sid, **aggregate_metrics(rows)}
            for sid, rows in sorted(season_records.items())
        ]
        detail = root / "diagnostics"
        detail.mkdir(exist_ok=True)
        pd.DataFrame(station).to_parquet(
            detail / (candidate["id"] + "_station_metrics.parquet"), index=False
        )
        aggregates.append(
            {
                "candidate_id": candidate["id"],
                "family": candidate["family"],
                "metrics": metrics,
                "fit_seconds": sum(c["metrics"]["fit_seconds"] for c in available),
                "status": (
                    "completed" if len(available) == len(cfg["folds"]) else "partial"
                ),
                "completed_folds": [c["metrics"]["fold_id"] for c in available],
                "season_metrics": season,
                "station_metrics_path": str(
                    detail / (candidate["id"] + "_station_metrics.parquet")
                ),
                "raw_feature_count": available[0]["metrics"]["raw_feature_count"],
                "transformed_feature_counts": {
                    c["metrics"]["fold_id"]: c["metrics"]["transformed_feature_count"]
                    for c in available
                },
            }
        )
    complete = [r for r in aggregates if r["status"] == "completed"]
    rankings = rank_candidates(complete)
    winners = {family: values[0] for family, values in rankings.items()}
    original = {"ridge1", "ridge10", "ridge100", "GB1", "GB2", "GB3"}
    deferred = sorted(original - {c["id"] for c in declared})
    revision = cfg.get("budget_revision")
    if deferred and not (revision or {}).get("reason"):
        raise WorkflowError(
            "Reduced candidate budget needs a declared revision reason",
            2,
            "invalid_configuration",
        )
    minimum = "ridge" in winners and "boosting" in winners
    finished = len(cells) == len(declared) * len(cfg["folds"])
    result = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "status": "completed" if finished and minimum else "partial",
        "completed_cells": len(cells),
        "declared_cells": len(declared) * len(cfg["folds"]),
        "minimum_family_coverage_met": minimum,
        "primary_family": "boosting",
        "provisional_primary_candidate": winners.get("boosting"),
        "rankings": rankings,
        "family_winners": winners,
        "aggregates": aggregates,
        "cell_metrics": [c["metrics"] for c in cells],
        "cell_resources": [
            {
                "candidate_id": c["metrics"]["candidate_id"],
                "fold_id": c["metrics"]["fold_id"],
                **c["resources"],
            }
            for c in cells
        ],
        "cell_states": states,
        "deferred_original_candidates": [
            {"candidate_id": cid, "reason": revision["reason"]} for cid in deferred
        ],
        "budget_revision": revision,
        "availability_assumption": cfg["availability"],
        "no_confirmation_or_final_scores": True,
        "limitations": [
            "Retrospective availability assumption; no clock/publication timestamps established.",
            "Sampled process-tree RSS may miss spikes and double-count shared pages.",
            "All-empty boosting predictors fail explicitly under pinned scikit-learn 1.9.1.",
        ],
        "configuration": cfg,
        "provenance": read_json(root / "experiment.json")["provenance"],
        "populations": [
            read_json(root / "population" / (f["id"] + ".json")) for f in cfg["folds"]
        ],
    }
    out = Path(reports_root) / experiment_id
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "comparison.json", result)
    lines = [
        "# Compact temperature model comparison",
        "",
        f'Status: {result["status"]}; completed cells {len(cells)}/{result["declared_cells"]}.',
        "",
        "Tuning targets: 2000–2004, 2005–2009, 2010–2015. No confirmation/final scores.",
        "",
        "| Candidate | Folds | Scored rows | MAE °C | RMSE °C | Bias °C | MAE skill | Fit seconds |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in aggregates:
        m = r["metrics"]
        skill = "undefined" if m["mae_skill"] is None else f'{m["mae_skill"]:.6f}'
        lines.append(
            f'| {r["candidate_id"]} | {len(r["completed_folds"])} | {m["n"]} | {m["mae_c"]:.6f} | {m["rmse_c"]:.6f} | {m["bias_c"]:.6f} | {skill} | {r["fit_seconds"]:.3f} |'
        )
    lines.extend(
        [
            "",
            "Bias = prediction − observation; skill = 1 − model MAE / persistence MAE.",
            "Aggregates with different completed fold sets are partial and must not be ranked together.",
            "",
            "## Limitations",
            "",
            *["- " + x for x in result["limitations"]],
        ]
    )
    (out / "comparison.md").write_text("\n".join(lines) + "\n")
    atomic_json(
        root / "run_status.json",
        {
            "schema_version": 1,
            "experiment_id": experiment_id,
            "status": result["status"],
            "completed_cells": len(cells),
            "declared_cells": result["declared_cells"],
        },
    )
    return {
        "status": result["status"],
        "experiment_id": experiment_id,
        "completed_cells": len(cells),
        "declared_cells": result["declared_cells"],
        "run_directory": str(root),
        "report_directory": str(out),
        "minimum_family_coverage_met": minimum,
    }
