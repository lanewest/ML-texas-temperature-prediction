"""Serial, immutable feature002 cells and pure tuning aggregation."""

from pathlib import Path
import sys, time, math
from .artifacts import (
    ROOT,
    WorkflowError,
    supervise,
    atomic_json,
    read_json,
    hash_object,
    file_hash,
    publish_manifest,
    validate_manifest,
    validate_cell_completion,
    CELL_ARTIFACTS,
    recover_attempt,
    process_identity,
    implementation_fingerprint,
    key_hash,
)


def supervised_history_worker(command, cfg, attempt, cwd=None):
    # Run one owned history worker and preserve failure resource evidence.
    try:
        code, stdout, resources = supervise(
            command,
            cfg["resources"],
            cwd=cwd,
            ownership_path=attempt / "worker_ownership.json",
            staging_path=attempt,
        )
        atomic_json(attempt / "resources.json", resources)
        return code, stdout, resources
    except BaseException as e:
        if (
            getattr(e, "record", None) is not None
            and getattr(e, "error_code", None) != "lock_conflict"
        ):
            atomic_json(attempt / "resources.json", e.record)
        raise


def matrix(cfg):
    # Enumerate the configured history representations, training starts, and folds.
    result = []
    for f in cfg["tuning_folds"]:
        result.append(
            {
                "candidate_id": "persistence",
                "representation": "persistence",
                "fold": dict(f),
            }
        )
        for start in cfg["training_starts"]:
            for representation in cfg["representations"]:
                result.append(
                    {
                        "candidate_id": representation + "_" + start[:4],
                        "representation": representation,
                        "fold": {**f, "train_start": start},
                    }
                )
    return result


def pilot_cells(cfg):
    # Select the declared pilot cells before scheduling the complete matrix.
    return [
        c
        for c in matrix(cfg)
        if c["fold"]["train_start"] == "1950-01-01"
        and c["representation"]
        in (
            cfg["pilot"]["full_history_fold1"]
            if c["fold"]["id"] == "fold1"
            else (
                cfg["pilot"]["full_history_fold3"] if c["fold"]["id"] == "fold3" else []
            )
        )
    ]


def rank_completed(records):
    # Rank verified representations by unrounded pooled error and tie-breakers.
    eligible = [
        r
        for r in records
        if r["status"] == "completed" and r["candidate_id"] != "persistence"
    ]
    if any(
        not math.isfinite(r["metrics"]["mae_c"]) or not math.isfinite(r["fit_seconds"])
        for r in eligible
    ):
        raise WorkflowError("Nonfinite ranking input")
    return [
        r["candidate_id"]
        for r in sorted(
            eligible,
            key=lambda r: (r["metrics"]["mae_c"], r["fit_seconds"], r["candidate_id"]),
        )
    ]


def population_name(cell):
    # Choose the population artifact name for this evaluation fold.
    return cell["fold"]["id"] + "_" + cell["fold"]["train_start"][:4]


def cell_identity(experiment_id, cell):
    # Bind one representation, training window, and fold to the run identity.
    return hash_object(
        {
            "experiment_id": experiment_id,
            "candidate_id": cell["candidate_id"],
            "fold_id": cell["fold"]["id"],
        }
    )


def fit_history_cell(req):
    import numpy as np, pandas as pd
    from sklearn.ensemble import HistGradientBoostingRegressor
    from .history_config import COMPACT, EXPANDED
    from .transformations import RepresentationTransform
    from .models import serializable
    from .splits import fold_masks
    from .experiments import prediction_metrics

    # Fit a fresh training-only representation and model for one later period.
    cfg = req["config"]
    fold = req["fold"]
    representation = req["representation"]
    out = Path(req["attempt"])
    confirmation = fold["id"] == "confirmation"

    # Require the recorded confirmation reservation before touching later targets.
    if confirmation:
        bound = require_bound_exposure(
            req["run_directory"], req["exposure_id"], req["freeze_hash"]
        )
        freeze = read_json(Path(req["run_directory"]) / "frozen_selection.json")
        allowed = {
            "persistence": "persistence",
            freeze["selected_candidate_id"]: freeze["representation"],
        }
        if (
            fold["train_start"] != freeze["training_start"]
            or cfg != freeze["config"]
            or allowed.get(req["candidate_id"]) != representation
        ):
            raise WorkflowError("Worker differs from frozen selected pipeline")
        pop = read_json(Path(req["keys"]).with_suffix(".json"))
        if (
            hash_object({k: pop[k] for k in ["key_sha256", "scored_rows"]})
            != bound["population_hash"]
        ):
            raise WorkflowError("Worker population differs from exposure binding")
        expected = {
            **{
                k: cfg["confirmation"][k]
                for k in [
                    "train_target_end",
                    "first_issue_day",
                    "evaluation_start",
                    "evaluation_end",
                ]
            },
            "id": "confirmation",
            "train_start": fold["train_start"],
        }
        if fold != expected:
            raise WorkflowError("Unauthorized confirmation boundaries")
    elif fold["evaluation_end"] > "2015-12-31" or fold not in [
        {**f, "train_start": s}
        for f in cfg["tuning_folds"]
        for s in cfg["training_starts"]
    ]:
        raise WorkflowError("Unauthorized tuning boundaries")
    features = (
        ["TMAX"]
        if representation == "persistence"
        else COMPACT if representation == "compact" else EXPANDED
    )
    cols = list(
        dict.fromkeys(["STATION", "DATE", "target_date", "target_tmax", *features])
    )

    # Load only this training-start and evaluation window.
    frame = pd.read_parquet(
        req["table"],
        columns=cols,
        filters=[
            ("target_date", ">=", pd.Timestamp(fold["train_start"])),
            ("target_date", "<=", pd.Timestamp(fold["evaluation_end"])),
        ],
    )
    if not (frame.DATE + pd.Timedelta(days=1)).equals(frame.target_date) or any(
        np.isinf(frame[c].to_numpy()).any() for c in features
    ):
        raise WorkflowError("History target/predictor validation failed")

    # Freeze chronological training and scoring masks before learning transformations.
    train, val = fold_masks(frame, fold)
    scored = (
        frame.loc[val].sort_values(["STATION", "target_date"]).reset_index(drop=True)
    )
    keys = pd.read_parquet(req["keys"])
    population = read_json(Path(req["keys"]).with_suffix(".json"))
    if (
        key_hash(zip(keys.STATION, keys.target_date.dt.strftime("%Y-%m-%d")))
        != population["key_sha256"]
    ):
        raise WorkflowError("Frozen population corrupt")
    training_rows = int(train.sum())
    training_max = str(frame.loc[train, "target_date"].max().date())
    training_hash = key_hash(
        zip(
            frame.loc[train, "STATION"],
            frame.loc[train, "target_date"].dt.strftime("%Y-%m-%d"),
        )
    )
    if (
        training_rows != population["training_rows"]
        or training_hash != population["training_key_sha256"]
    ):
        raise WorkflowError("Training population identity mismatch")
    transform_seconds = model_seconds = fit_seconds = 0.0
    model = None
    transform = None

    # Persistence uses current TMAX without fitting a representation or model.
    if representation == "persistence":
        start = time.monotonic()
        prediction = scored.TMAX.to_numpy(dtype="float64")
        predict_seconds = time.monotonic() - start
        names = ["TMAX"]
        del frame
        atomic_json(
            out / "resolved_parameters.json",
            {"parameters": {}, "recorded_before_fit": True},
        )
    else:
        x = frame.loc[train, features].to_numpy(dtype="float32", copy=True)
        y = frame.loc[train, "target_tmax"].to_numpy(dtype="float32", copy=True)
        del frame, train, val
        start = time.monotonic()

        # Fit a fresh representation using training rows only.
        transform = RepresentationTransform(representation).fit(x, features)
        names = transform.output_names_
        transformed = np.empty((len(x), len(names)), dtype="float32")
        for lo in range(0, len(x), 100000):
            transformed[lo : lo + 100000] = transform.transform(x[lo : lo + 100000])
        del x
        transform_seconds = time.monotonic() - start
        model = HistGradientBoostingRegressor(
            **cfg["boosting"], categorical_features=None
        )
        atomic_json(
            out / "resolved_parameters.json",
            {
                "parameters": serializable(model.get_params()),
                "recorded_before_fit": True,
            },
        )
        start = time.monotonic()
        model.fit(transformed, y)
        model_seconds = time.monotonic() - start
        fit_seconds = transform_seconds + model_seconds
        del transformed, y
        start = time.monotonic()
        prediction = np.empty(len(scored), dtype="float64")
        for lo in range(0, len(scored), 100000):
            prediction[lo : lo + 100000] = model.predict(
                transform.transform(
                    scored.iloc[lo : lo + 100000][features].to_numpy(dtype="float32")
                )
            )
        predict_seconds = time.monotonic() - start

    # Score all representations against the same ordered station/date keys.
    metrics, station, seasons = prediction_metrics(scored, prediction, keys)
    metrics.update(
        candidate_id=req["candidate_id"],
        family="persistence" if representation == "persistence" else "boosting",
        fold_id=fold["id"],
        representation=representation,
        history_start=fold["train_start"],
        training_rows=training_rows,
        training_key_sha256=training_hash,
        actual_training_max=training_max,
        key_sha256=population["key_sha256"],
        fit_seconds=fit_seconds,
        transform_seconds=transform_seconds,
        model_fit_seconds=model_seconds,
        predict_seconds=predict_seconds,
        raw_feature_count=len(features),
        transformed_feature_count=len(names),
        publication_availability_verified=False,
    )
    fit = {
        "features": features,
        "transformed_features": names,
        "transform": transform.metadata() if transform else {},
        "parameters": serializable(model.get_params()) if model else {},
        "training_only": True,
        "training_rows": training_rows,
        "training_key_sha256": training_hash,
    }
    scored[["STATION", "DATE", "target_date", "target_tmax", "TMAX"]].assign(
        prediction=np.asarray(prediction, dtype="float64"),
        signed_error=np.asarray(prediction, dtype="float64")
        - scored.target_tmax.to_numpy(dtype="float64"),
    ).to_parquet(out / "predictions.parquet", index=False)
    pd.DataFrame(station).to_parquet(out / "station_metrics.parquet", index=False)
    atomic_json(out / "metrics.json", metrics)
    atomic_json(out / "fit_metadata.json", fit)
    atomic_json(out / "season_metrics.json", seasons)


def accepted_cell(root, experiment_id, cell):
    # Verify a completed history cell before treating it as reusable.
    parent = (
        Path(root) / "cells" / cell["candidate_id"] / cell["fold"]["id"] / "attempts"
    )
    identity = cell_identity(experiment_id, cell)
    accepted = None
    history = []
    for attempt in sorted(parent.glob("*")):
        if not attempt.is_dir():
            continue
        state = recover_attempt(attempt, identity)
        history.append({**state, "attempt": str(attempt)})
        if state["status"] == "deferred":
            raise WorkflowError("Undeclared feature002 budget deferral")
        if state["status"] == "completed":
            validate_cell_completion(
                attempt,
                identity,
                experiment_id,
                cell["candidate_id"],
                cell["fold"]["id"],
            )
            m = read_json(attempt / "metrics.json")
            pop = read_json(
                Path(root) / "population" / (population_name(cell) + ".json")
            )
            if (
                m["candidate_id"] != cell["candidate_id"]
                or m["fold_id"] != cell["fold"]["id"]
                or m["key_sha256"] != pop["key_sha256"]
                or m["n"] != pop["scored_rows"]
                or m["training_key_sha256"] != pop["training_key_sha256"]
            ):
                raise WorkflowError("Completed cell disagrees with frozen population")
            if accepted:
                raise WorkflowError("Multiple accepted completions for one cell")
            accepted = {
                "metrics": m,
                "resources": read_json(attempt / "resources.json"),
                "attempt": str(attempt),
                "reused": True,
            }
    state = {
        "candidate_id": cell["candidate_id"],
        "fold_id": cell["fold"]["id"],
        "status": (
            "completed" if accepted else history[-1]["status"] if history else "pending"
        ),
        "attempt": (
            accepted["attempt"]
            if accepted
            else history[-1]["attempt"] if history else None
        ),
        "attempt_history": history,
    }
    return accepted, state


def execute_cell(root, experiment_id, cfg, table, cell, extra=None):
    # Run or resume one history cell with immutable attempt records.
    accepted, _ = accepted_cell(root, experiment_id, cell)
    if accepted:
        return accepted
    parent = (
        Path(root) / "cells" / cell["candidate_id"] / cell["fold"]["id"] / "attempts"
    )
    parent.mkdir(parents=True, exist_ok=True)
    attempt = parent / f"{len(list(parent.iterdir()))+1:04d}"
    attempt.mkdir()
    experiment = read_json(Path(root) / "experiment.json")
    identity = cell_identity(experiment_id, cell)
    request = {
        **cell,
        "config": cfg,
        "table": str(table),
        "attempt": str(attempt),
        "keys": str(Path(root) / "population" / (population_name(cell) + ".parquet")),
        "cell_identity": identity,
        "implementation_sha256": experiment["provenance"]["implementation_sha256"],
        "expected_table_sha256": experiment["history_table_sha256"],
        **(extra or {}),
    }
    atomic_json(attempt / "request.json", request)
    atomic_json(
        attempt / "status.json", {"status": "running", "owner": process_identity()}
    )
    print(
        f"Running {cell['candidate_id']} / {cell['fold']['id']}",
        file=sys.stderr,
        flush=True,
    )
    try:
        code, _, resources = supervised_history_worker(
            [
                sys.executable,
                str(ROOT / "scripts/run_history_experiments.py"),
                "--_worker",
                str(attempt / "request.json"),
            ],
            cfg,
            attempt,
            cwd=ROOT,
        )
        if code:
            raise WorkflowError(
                f"Cell worker failed; see {attempt}/failure.json",
                code if code in [2, 3, 4, 5] else 5,
                "worker_failed",
            )
        if (
            implementation_fingerprint() != request["implementation_sha256"]
            or file_hash(table) != request["expected_table_sha256"]
        ):
            raise WorkflowError("Scientific implementation or table changed during fit")
        publish_manifest(
            attempt,
            "completion.json",
            identity,
            CELL_ARTIFACTS,
            {
                "experiment_id": experiment_id,
                "candidate_id": cell["candidate_id"],
                "fold_id": cell["fold"]["id"],
                "scientific_checks": {
                    "ordered_keys": True,
                    "finite_predictions": True,
                    "training_only": True,
                },
            },
        )
        atomic_json(attempt / "status.json", {"status": "completed"})
        return {
            "metrics": read_json(attempt / "metrics.json"),
            "resources": resources,
            "attempt": str(attempt),
            "reused": False,
        }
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


def collect_cells(root, experiment_id, cfg):
    # Collect verified history cells and preserve incomplete attempt states.
    cells = []
    states = []
    for cell in matrix(cfg):
        accepted, state = accepted_cell(root, experiment_id, cell)
        states.append(state)
        if accepted:
            cells.append(accepted)
    return cells, states


def pilot_projection(cells, populations, cfg):
    # Project full runtime from the measured pilot cells and contingency.
    measured = {
        (c["metrics"]["representation"], c["metrics"]["fold_id"]): c for c in cells
    }
    estimates = []
    if len(measured) != 9:
        raise WorkflowError("Nine original-budget pilot cells required")
    pops = {(p["fold"]["id"], p["history_start"]): p for p in populations}
    for c in matrix(cfg):
        rep = c["representation"]
        fold = c["fold"]
        base = measured.get(
            (rep, "fold3" if fold["id"] == "fold3" else "fold1"),
            measured[(rep, "fold1")],
        )
        m = base["metrics"]
        p = pops[(fold["id"], fold["train_start"])]
        # Fit, transform, prediction and measured worker overhead are kept separate.
        tr = p["training_rows"] / m["training_rows"]
        er = p["scored_rows"] / m["n"]
        overhead = max(
            0,
            base["resources"]["elapsed_seconds"]
            - m["fit_seconds"]
            - m["predict_seconds"],
        )
        transform = m["transform_seconds"] * tr
        model = m["model_fit_seconds"] * tr
        prediction = m["predict_seconds"] * er
        estimates.append(
            {
                "candidate_id": c["candidate_id"],
                "fold_id": fold["id"],
                "transform_seconds": transform,
                "model_fit_seconds": model,
                "prediction_seconds": prediction,
                "overhead_seconds": overhead,
                "estimated_seconds": transform + model + prediction + overhead,
            }
        )
    total = (
        sum(e["estimated_seconds"] for e in estimates)
        * cfg["resources"]["projection_contingency"]
    )
    return {
        "schema_version": 1,
        "measured_cells": 9,
        "projected_seconds": total,
        "limit_seconds": cfg["resources"]["max_projected_budget_seconds"],
        "passed": total <= cfg["resources"]["max_projected_budget_seconds"],
        "contingency": 1.25,
        "estimates": estimates,
        "measurements": [
            {"metrics": c["metrics"], "resources": c["resources"]} for c in cells
        ],
        "formula": "sum(transform*training_row_ratio + model_fit*training_row_ratio + prediction*scored_row_ratio + worker_overhead)*1.25",
        "limitation": "Policy projection, not a complexity or runtime guarantee; original settings and all33 cells retained.",
    }


def summarize(root, experiment_id, cfg, reports_root, reporter=None):
    from .experiments import aggregate_metrics

    # Compare completed history candidates using their common validation keys.
    cells, states = collect_cells(root, experiment_id, cfg)
    baseline = {
        c["metrics"]["fold_id"]: c["metrics"]
        for c in cells
        if c["metrics"]["candidate_id"] == "persistence"
    }
    candidates = []
    for cid in dict.fromkeys(c["candidate_id"] for c in matrix(cfg)):
        available = [c for c in cells if c["metrics"]["candidate_id"] == cid]
        folds = [c["metrics"]["fold_id"] for c in available]
        eligible = len(available) == 3 and set(folds) == {"fold1", "fold2", "fold3"}
        row = {
            "candidate_id": cid,
            "status": (
                "completed" if eligible else "partial" if available else "pending"
            ),
            "eligible_for_selection": eligible and cid != "persistence",
            "folds": folds,
            "fit_seconds": sum(c["metrics"]["fit_seconds"] for c in available),
            "cells": available,
        }
        if available:
            bs = [baseline[f] for f in folds if f in baseline]
            if len(bs) != len(folds):
                raise WorkflowError("Comparison lacks shared persistence evidence")
            row["metrics"] = aggregate_metrics(
                [c["metrics"] for c in available], aggregate_metrics(bs)["mae_c"]
            )
        candidates.append(row)
    ranking = rank_completed([r for r in candidates if "metrics" in r])
    out = Path(reports_root) / experiment_id
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "status": "completed" if len(cells) == 33 else "partial",
        "completed_cells": len(cells),
        "declared_cells": 33,
        "candidates": candidates,
        "ranking": ranking,
        "cell_states": states,
        "selection_policy": cfg["selection"],
        "final_test_scored": False,
        "original_producer": read_json(Path(root) / "experiment.json")["provenance"],
    }
    from .artifacts import provenance

    atomic_json(
        out / "reporting_provenance.json",
        {
            "schema_version": 1,
            "original_fit_provenance": result["original_producer"],
            "reporter": reporter or provenance(cfg, cfg["parent_source_sha256"]),
            "refitted_models": False,
        },
    )
    atomic_json(out / "ablation.json", result)
    lines = [
        "# Historical feature ablation",
        "",
        "| Candidate | State | MAE (C) | RMSE (C) | Bias (C) | MAE skill | Output features by fold | Fit seconds | Predict seconds | Peak RSS (GiB) |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in candidates:
        m = r.get("metrics", {})
        dims = ",".join(
            str(c["metrics"]["transformed_feature_count"]) for c in r["cells"]
        )
        predict = sum(c["metrics"]["predict_seconds"] for c in r["cells"])
        peak = (
            max(
                (c["resources"]["sampled_peak_rss_bytes"] or 0 for c in r["cells"]),
                default=0,
            )
            / 2**30
        )
        lines.append(
            f"| {r['candidate_id']} | {r['status']} | {m.get('mae_c')} | {m.get('rmse_c')} | {m.get('bias_c')} | {m.get('mae_skill')} | {dims} | {r['fit_seconds']:.3f} | {predict:.3f} | {peak:.3f} |"
        )
    (out / "ablation.md").write_text("\n".join(lines) + "\n")
    return {
        **{
            k: result[k]
            for k in ["status", "experiment_id", "completed_cells", "declared_cells"]
        },
        "run_directory": str(root),
        "report_directory": str(out),
    }


def contextual_metrics(frame, station_universe=None):
    import numpy as np
    from .experiments import aggregate_metrics, error_sums
    from .experiments import prediction_metrics

    # Recompute paired metrics on the requested saved-prediction subset.
    if frame.duplicated(["STATION", "target_date"]).any():
        raise WorkflowError("Context contains duplicate scored keys")
    frame = frame.sort_values(["STATION", "target_date"]).reset_index(drop=True)
    metrics, stations, seasons = prediction_metrics(
        frame.assign(TMAX=frame.prediction),
        frame.prediction,
        frame[["STATION", "target_date"]],
    )
    observed = list(stations)
    if station_universe is not None:
        universe = {str(x) for x in station_universe}
        present = {r["STATION"] for r in stations}
        if not present <= universe:
            raise WorkflowError(
                "Scored station is absent from declared coverage universe"
            )
        stations = [{**r, "status": "observed"} for r in stations]
        stations.extend(
            {
                "STATION": sid,
                "status": "absent",
                "n": 0,
                "sum_abs_error": 0.0,
                "sum_squared_error": 0.0,
                "sum_error": 0.0,
                "mae_c": None,
                "rmse_c": None,
                "bias_c": None,
            }
            for sid in sorted(universe - present)
        )
        stations.sort(key=lambda r: r["STATION"])
    if sum(r["n"] for r in stations) != len(frame) or sum(
        r["n"] for r in seasons
    ) != len(frame):
        raise WorkflowError("Context counts fail reconciliation")
    return {
        "pooled": {
            k: v
            for k, v in metrics.items()
            if k not in ["mae_skill", "skill_undefined_reason"]
        },
        "stations": stations,
        "seasons": [
            {**r, "status": "observed" if r["n"] else "absent"} for r in seasons
        ],
        "mean_station_mae_c": float(np.mean([r["mae_c"] for r in observed])),
    }


def confirmation_contexts(cells, population, paths):
    import pandas as pd

    # Build confirmation summaries without another estimator fit.
    coverage = pd.read_parquet(
        Path(paths["feature_audit"]).parent / "station_year_coverage.parquet"
    )
    fold = population["fold"]
    universe = set(
        coverage.loc[
            coverage.year.between(
                int(fold["evaluation_start"][:4]), int(fold["evaluation_end"][:4])
            ),
            "STATION",
        ]
    )
    return {
        c["metrics"]["candidate_id"]: contextual_metrics(
            pd.read_parquet(Path(c["attempt"]) / "predictions.parquet"),
            station_universe=universe,
        )
        for c in cells
    }


def timing_subset(clocks, fold_counts, availability_established=False):
    import re

    # Check whether the documented timing subset meets the fixed coverage policy.
    def valid(token):
        return isinstance(token, str) and bool(
            re.fullmatch(r"(?:[01][0-9]|2[0-3])[0-5][0-9]|2400", token)
        )

    good = (
        clocks.TMIN_time_token.map(valid)
        & clocks.TMAX_time_token.map(valid)
        & (clocks.TMIN_time_token == clocks.TMAX_time_token)
    )
    stations = int(clocks.loc[good, "STATION"].nunique())
    feasible = bool(
        availability_established
        and stations >= 30
        and fold_counts
        and all(
            f["subset_stations"] >= 30
            and f["primary_rows"] > 0
            and f["subset_rows"] / f["primary_rows"] >= 0.8
            for f in fold_counts
        )
    )
    return {
        "feasible": feasible,
        "availability_established": bool(availability_established),
        "agreeing_clock_stations": stations,
        "clock_rows": len(clocks),
        "agreeing_clock_rows": int(good.sum()),
        "unknown_or_conflicting_rows": int((~good).sum()),
        "fold_counts": fold_counts,
        "additional_fits": 0,
        "time_predictor_used": False,
        "limitation": "Daily observation clocks do not establish reporting-window or publication availability; missing clocks remain unknown.",
    }


def timing_context(cells, cfg, paths, root):
    """Use only hash-bound clock metadata and documented availability evidence."""
    import re
    import pandas as pd
    from .history_splits import history_paths

    manifest_path = Path(
        read_json(Path(root) / "input_paths.json")["history_manifest"]
    ).resolve()
    manifest, bound = history_paths(manifest_path)
    if bound["feature_audit"].resolve() != Path(paths["feature_audit"]).resolve():
        raise WorkflowError("Context audit is not bound to the experiment history")
    directory = bound["feature_audit"].parent

    def sidecar(name):
        path = directory / name
        rel = str(path.relative_to(manifest_path.parent))
        return path if rel in manifest["artifacts"] else None

    audit = read_json(bound["feature_audit"])
    timing = audit["timing"]

    # Require documented availability rather than inferring it from clock tokens.
    assessment_path = sidecar("reporting_availability.json")
    assessment = (
        read_json(assessment_path)
        if assessment_path
        else {
            "schema_version": 1,
            "status": "unestablished",
            "basis": "No manifest-bound reporting-window/publication assessment.",
            "station_years": [],
        }
    )
    if (
        assessment.get("schema_version") != 1
        or assessment.get("status") not in ["established", "unestablished"]
        or not isinstance(assessment.get("station_years"), list)
    ):
        raise WorkflowError("Invalid reporting availability assessment")
    established = assessment["status"] == "established"
    proof = assessment["station_years"]
    if established and (
        not isinstance(assessment.get("basis"), str)
        or not assessment["basis"].strip()
        or not proof
    ):
        raise WorkflowError(
            "Established availability requires documented evidence and station-years"
        )
    for row in proof:
        if (
            not isinstance(row.get("STATION"), str)
            or type(row.get("year")) is not int
            or any(
                not isinstance(row.get(k), str) or not row[k].strip()
                for k in ["reporting_window", "availability"]
            )
        ):
            raise WorkflowError(
                "Incomplete station-year reporting/availability evidence"
            )

    # Require unique station/year availability records.
    proof_keys = pd.DataFrame(proof, columns=["STATION", "year"]).drop_duplicates()
    if len(proof_keys) != len(proof):
        raise WorkflowError("Ambiguous duplicate availability station-years")
    clocks_path = sidecar("timing_observations.parquet")
    clocks = pd.DataFrame(
        columns=["STATION", "DATE", "TMIN_time_token", "TMAX_time_token"]
    )
    if clocks_path:
        clocks = pd.read_parquet(clocks_path, columns=list(clocks.columns))
        if clocks.duplicated(["STATION", "DATE"]).any():
            raise WorkflowError("Duplicate daily timing metadata")

    def valid(token):
        return isinstance(token, str) and bool(
            re.fullmatch(r"(?:[01][0-9]|2[0-3])[0-5][0-9]|2400", token)
        )

    # Restrict timing sensitivity to proven availability and agreeing daily clocks.
    qualified = clocks.iloc[:0][["STATION", "DATE"]].assign(
        clock=pd.Series(dtype="str")
    )
    if established and len(clocks):
        clocks["year"] = pd.to_datetime(clocks.DATE).dt.year
        agreed = (
            clocks.TMIN_time_token.map(valid)
            & clocks.TMAX_time_token.map(valid)
            & (clocks.TMIN_time_token == clocks.TMAX_time_token)
        )
        qualified = (
            clocks.loc[agreed]
            .merge(
                proof_keys, on=["STATION", "year"], how="inner", validate="many_to_one"
            )[["STATION", "DATE", "TMIN_time_token"]]
            .rename(columns={"TMIN_time_token": "clock"})
        )

    # Measure subset coverage using the already-saved tuning predictions.
    counts = []
    restricted = {}
    for cell in cells:
        m = cell["metrics"]
        if m["candidate_id"] != "persistence":
            continue
        frame = pd.read_parquet(
            Path(cell["attempt"]) / "predictions.parquet",
            columns=["STATION", "DATE", "target_date"],
        )
        if len(qualified):
            subset = frame.merge(
                qualified, on=["STATION", "DATE"], how="inner", validate="one_to_one"
            )
            target = qualified.rename(
                columns={"DATE": "target_date", "clock": "target_clock"}
            )
            subset = subset.merge(
                target,
                on=["STATION", "target_date"],
                how="inner",
                validate="one_to_one",
            )
            subset = subset.loc[subset.clock == subset.target_clock]
        else:
            subset = frame.iloc[:0]
        keys = (
            subset[["STATION", "target_date"]]
            .sort_values(["STATION", "target_date"])
            .reset_index(drop=True)
        )
        restricted[m["fold_id"]] = keys
        counts.append(
            {
                "fold_id": m["fold_id"],
                "primary_rows": len(frame),
                "subset_rows": len(keys),
                "subset_stations": int(keys.STATION.nunique()),
                "fraction": len(keys) / len(frame) if len(frame) else 0.0,
            }
        )
    result = timing_subset(
        clocks, counts, availability_established=established and clocks_path is not None
    )
    all_folds = {r["fold_id"] for r in counts} == {f["id"] for f in cfg["tuning_folds"]}
    result["feasible"] = result["feasible"] and all_folds
    required = {
        (rep + "_1950", f["id"])
        for rep in ["compact", "expanded"]
        for f in cfg["tuning_folds"]
    }
    available = {(c["metrics"]["candidate_id"], c["metrics"]["fold_id"]) for c in cells}
    result["sensitivity_metrics"] = (
        saved_timing_sensitivity(cells, restricted, result)
        if result["feasible"] and required <= available
        else []
    )
    result["sensitivity_status"] = (
        "completed"
        if result["sensitivity_metrics"]
        else "pending_primary_predictions" if result["feasible"] else "not_feasible"
    )

    # Describe timing coverage across years without changing predictors.
    years_path = sidecar("observation_time_station_year.parquet")
    temporal = []
    if years_path:
        years = pd.read_parquet(years_path)
        for (year, element), part in years.groupby(["year", "element"], sort=True):
            temporal.append(
                {
                    "year": int(year),
                    "element": element,
                    "stations": int(part.STATION.nunique()),
                    **{
                        k: int(part[k].sum())
                        for k in [
                            "rows",
                            "known_clock",
                            "end_of_day_2400",
                            "missing",
                            "malformed",
                            "usable_measurements",
                        ]
                    },
                }
            )
    token_coverage = []
    if len(clocks):
        for year, part in clocks.groupby(
            pd.to_datetime(clocks.DATE).dt.year, sort=True
        ):
            for element in ["TMIN", "TMAX"]:
                tokens = (
                    part[element + "_time_token"].fillna("").value_counts().sort_index()
                )
                token_coverage.append(
                    {
                        "year": int(year),
                        "element": element,
                        "tokens": [
                            {"token": str(token), "rows": int(n)}
                            for token, n in tokens.items()
                        ],
                    }
                )
    known = (
        timing["clock_categories"]["known_clock"]
        + timing["clock_categories"]["end_of_day_2400"]
    )
    reason = (
        "Coverage and established station-year availability satisfy the predeclared criteria."
        if result["feasible"]
        else (
            "No interpretable clocks in the accepted source."
            if known == 0
            else (
                "Reporting-window/publication availability is not established."
                if not established
                else "Daily metadata or complete primary coverage does not meet every fold threshold."
            )
        )
    )
    result.update(
        schema_version=1,
        known_clock_measurements=timing["clock_categories"]["known_clock"],
        end_of_day_2400_measurements=timing["clock_categories"]["end_of_day_2400"],
        unknown_measurements=timing["clock_categories"]["missing"],
        malformed_measurements=timing["clock_categories"]["malformed"],
        station_day_agreement=timing["agreement"],
        thresholds=cfg["timing_subset"],
        availability_assessment=assessment,
        daily_metadata_available=clocks_path is not None,
        temporal_coverage=temporal,
        clock_token_coverage=token_coverage,
        reason=reason,
    )
    return result


def context_reports(root, experiment_id, cfg, paths, reports_root):
    import pandas as pd
    from .history_splits import history_paths

    # Publish timing, station-coverage, and seasonal context from saved evidence.
    cells, _ = collect_cells(root, experiment_id, cfg)
    groups = {}
    for c in cells:
        groups.setdefault(c["metrics"]["candidate_id"], []).append(c)
    # Audit sidecars were copied into the immutable history attempt and bound by its manifest.
    directory = paths["feature_audit"].parent

    # Describe station coverage alongside saved candidate performance.
    coverage = pd.read_parquet(directory / "station_year_coverage.parquet")
    context = {}
    for cid, group in groups.items():
        folds = [
            f
            for f in cfg["tuning_folds"]
            if f["id"] in {c["metrics"]["fold_id"] for c in group}
        ]
        universe = set()
        for fold in folds:
            universe.update(
                coverage.loc[
                    coverage.year.between(
                        int(fold["evaluation_start"][:4]),
                        int(fold["evaluation_end"][:4]),
                    ),
                    "STATION",
                ]
            )
        frame = pd.concat(
            [
                pd.read_parquet(Path(c["attempt"]) / "predictions.parquet")
                for c in group
            ],
            ignore_index=True,
        )
        context[cid] = contextual_metrics(frame, station_universe=universe)
        context[cid]["station_universe"] = {
            "basis": "manifest-bound source station-year coverage in declared evaluation years",
            "stations": len(universe),
            "periods": [
                {"start": f["evaluation_start"], "end": f["evaluation_end"]}
                for f in folds
            ],
        }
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
                    col: int(part[col].sum())
                    for col in [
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
    audit = read_json(paths["feature_audit"])
    timing = audit["timing"]
    out = Path(reports_root) / experiment_id

    # Report whether the fixed timing-sensitivity policy is actually feasible.
    feasibility = timing_context(cells, cfg, paths, root)
    atomic_json(
        out / "context.json",
        {
            "schema_version": 1,
            "candidates": context,
            "station_year_coverage": eras,
            "interpretation": "Changing station and location coverage can confound the training-history comparison; scores describe the shared evaluation populations, not fixed station composition. Source coverage is descriptive and does not select features or settings.",
            "availability_assumption": timing,
        },
    )
    atomic_json(out / "timing_feasibility.json", feasibility)
    confirmation_marker = Path(root) / "confirmation_completion.json"
    if confirmation_marker.exists():
        validate_manifest(confirmation_marker, experiment_id)
        freeze = validate_freeze(root, experiment_id)
        population = read_json(
            Path(root)
            / "population"
            / ("confirmation_" + freeze["training_start"][:4] + ".json")
        )
        confirmed = []
        for cid, rep in [
            ("persistence", "persistence"),
            (freeze["selected_candidate_id"], freeze["representation"]),
        ]:
            cell, _ = accepted_cell(
                root,
                experiment_id,
                {
                    "candidate_id": cid,
                    "representation": rep,
                    "fold": population["fold"],
                },
            )
            if cell is None:
                raise WorkflowError(
                    "Saved confirmation context lacks accepted predictions"
                )
            confirmed.append(cell)
        atomic_json(
            out / "confirmation_context.json",
            {
                "schema_version": 1,
                "experiment_id": experiment_id,
                "confirmation_completion_sha256": file_hash(confirmation_marker),
                "reporting_provenance": "reporting_provenance.json",
                "candidates": confirmation_contexts(confirmed, population, paths),
                "new_fits": 0,
                "new_exposures": 0,
            },
        )
    return context, feasibility


def utc_now():
    from datetime import datetime, timezone

    # Timestamp durable exposure records in UTC.
    return datetime.now(timezone.utc).isoformat()


def read_exposures(root):
    import json

    # Verify the sequence and hashes of confirmation exposure events.
    path = Path(root) / "exposures.jsonl"
    if not path.exists():
        return []
    events = []
    previous = None
    for line in path.read_text().splitlines():
        try:
            event = json.loads(line)
        except ValueError as e:
            raise WorkflowError(
                "Incomplete exposure journal; preserve and reconcile before retry"
            ) from e
        digest = event.pop("event_sha256", None)
        if (
            event.get("sequence") != len(events) + 1
            or event.get("previous_sha256") != previous
            or hash_object(event) != digest
        ):
            raise WorkflowError("Exposure journal integrity failure")
        event["event_sha256"] = digest
        events.append(event)
        previous = digest
    return events


def _write_exposure(root, event):
    import os

    # Append one hash-linked confirmation exposure event.
    events = read_exposures(root)
    value = {
        **event,
        "schema_version": 1,
        "sequence": len(events) + 1,
        "previous_sha256": events[-1]["event_sha256"] if events else None,
        "timestamp_utc": utc_now(),
    }
    value["event_sha256"] = hash_object(value)
    # Caller holds the exclusive experiment lock. fsync completes before any read
    # of confirmation populations or targets can begin.
    path = Path(root) / "exposures.jsonl"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        with os.fdopen(fd, "ab") as f:
            from .artifacts import canonical

            f.write(canonical(value) + b"\n")
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        raise
    return value


def reserve_exposure(root, freeze, revision_reason=None):
    import uuid

    # Reserve confirmation access before reading later target observations.
    if read_json(Path(root) / "frozen_selection.json") != freeze:
        raise WorkflowError("Reservation requires the persisted immutable freeze")
    digest = hash_object(freeze)
    events = read_exposures(root)
    same = [e for e in events if e["freeze_hash"] == digest]
    if (
        events
        and not same
        and not (isinstance(revision_reason, str) and revision_reason.strip())
    ):
        raise WorkflowError(
            "New freeze requires an explicit revision reason and new exposure"
        )
    eid = same[0]["exposure_id"] if same else uuid.uuid4().hex
    if same and same[-1]["state"] == "completed":
        return eid
    _write_exposure(
        root,
        {
            "exposure_id": eid,
            "attempt_id": uuid.uuid4().hex,
            "state": "reserved",
            "freeze_hash": digest,
            "source_sha256": freeze["source_sha256"],
            "history_identity": freeze["history_identity"],
            "boundaries": freeze["confirmation"],
            "population_status": "pending",
            "population_hash": None,
            "retry_of_attempt": same[-1]["attempt_id"] if same else None,
            "revision_reason": revision_reason,
        },
    )
    return eid


def exposure_event(root, eid):
    # Find the latest saved event for the requested reservation token.
    events = [e for e in read_exposures(root) if e["exposure_id"] == eid]
    if not events:
        raise WorkflowError("Missing confirmation exposure reservation")
    return events[-1]


def require_reserved_exposure(root, eid, freeze_hash):
    # Require a valid reservation before confirmation population access.
    e = exposure_event(root, eid)
    if (
        e["state"] != "reserved"
        or e["freeze_hash"] != freeze_hash
        or e["population_hash"] is not None
    ):
        raise WorkflowError(
            "Confirmation population requires a pending reserved exposure"
        )
    if hash_object(read_json(Path(root) / "frozen_selection.json")) != freeze_hash:
        raise WorkflowError("Freeze changed after reservation")
    return e


def bind_exposure(root, eid, population):
    # Bind the reservation to the exact eligible confirmation keys.
    e = exposure_event(root, eid)
    require_reserved_exposure(root, eid, e["freeze_hash"])
    if not population.get("key_sha256") or population.get("scored_rows", 0) <= 0:
        raise WorkflowError("Cannot bind empty/unverified population")
    digest = hash_object({k: population[k] for k in ["key_sha256", "scored_rows"]})
    previous = [
        x["population_hash"]
        for x in read_exposures(root)
        if x["exposure_id"] == eid and x["state"] == "population_bound"
    ]
    if previous and any(p != digest for p in previous):
        raise WorkflowError("Retry population differs from original exposure")
    _write_exposure(
        root,
        {
            **{
                k: v
                for k, v in e.items()
                if k
                not in ["sequence", "previous_sha256", "timestamp_utc", "event_sha256"]
            },
            "state": "population_bound",
            "population_status": "verified",
            "population_hash": digest,
        },
    )


def require_bound_exposure(root, eid, freeze_hash):
    # Require the declared confirmation population before scoring.
    e = exposure_event(root, eid)
    if (
        e["freeze_hash"] != freeze_hash
        or e["state"] not in ["population_bound", "running"]
        or e["population_status"] != "verified"
        or not e["population_hash"]
    ):
        raise WorkflowError("Scoring requires a verified population_bound exposure")
    if hash_object(read_json(Path(root) / "frozen_selection.json")) != freeze_hash:
        raise WorkflowError("Freeze changed after population binding")
    return e


def append_exposure(root, eid, state):
    # Validate and append the confirmation lifecycle transition.
    e = exposure_event(root, eid)
    if state not in [
        "running",
        "completed",
        "failed",
        "interrupted",
        "possibly_exposed",
    ]:
        raise WorkflowError("Invalid exposure state")
    if state in ["running", "completed"]:
        require_bound_exposure(root, eid, e["freeze_hash"])
    if state == "completed" and e["state"] != "running":
        raise WorkflowError("Completion requires running exposure")
    _write_exposure(
        root,
        {
            **{
                k: v
                for k, v in e.items()
                if k
                not in ["sequence", "previous_sha256", "timestamp_utc", "event_sha256"]
            },
            "state": state,
        },
    )


def freeze_selection(root, experiment_id, cfg, paths, reports_root):
    from .history_config import EXPANDED, COMPACT

    # Freeze the winning historical representation before confirmation access.
    validate_manifest(Path(root) / "completion.json", experiment_id)
    summarize(root, experiment_id, cfg, reports_root)
    context_reports(root, experiment_id, cfg, paths, reports_root)
    report = Path(reports_root) / experiment_id
    ablation = read_json(report / "ablation.json")
    if ablation["completed_cells"] != 33 or not ablation["ranking"]:
        raise WorkflowError("Freeze requires complete reconciled tuning evidence")
    winner = ablation["ranking"][0]
    row = next(r for r in ablation["candidates"] if r["candidate_id"] == winner)
    if not row["eligible_for_selection"]:
        raise WorkflowError("Selected candidate lacks all three folds")
    rep, year = winner.rsplit("_", 1)
    experiment = read_json(Path(root) / "experiment.json")
    evidence = {
        str(p.resolve()): file_hash(p)
        for p in [
            report / "ablation.json",
            report / "context.json",
            report / "timing_feasibility.json",
            Path(root) / "completion.json",
        ]
    }
    freeze = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "selected_candidate_id": winner,
        "representation": rep,
        "training_start": year + "-01-01",
        "source_sha256": cfg["parent_source_sha256"],
        "history_identity": experiment["history_identity"],
        "config": cfg,
        "config_sha256": hash_object(cfg),
        "provenance": experiment["provenance"],
        "features": COMPACT if rep == "compact" else EXPANDED,
        "selection": cfg["selection"],
        "selection_metrics": row["metrics"],
        "ranking": ablation["ranking"],
        "rationale": "All three tuning folds completed; lowest unrounded count-weighted MAE, exact ties by total fit seconds then candidate ID. Confirmation outcomes not accessed.",
        "confirmation": cfg["confirmation"],
        "tuning_evidence": evidence,
        "population_manifest_sha256": file_hash(
            Path(root) / "population/completion.json"
        ),
        "final_test_scored": False,
    }
    path = Path(root) / "frozen_selection.json"
    if path.exists():
        if read_json(path) != freeze:
            raise WorkflowError(
                "Immutable selection differs; explicit revision workflow required"
            )
    else:
        atomic_json(path, freeze)
    if (Path(root) / "freeze_completion.json").exists():
        validate_manifest(Path(root) / "freeze_completion.json", hash_object(freeze))
    else:
        publish_manifest(
            root,
            "freeze_completion.json",
            hash_object(freeze),
            ["frozen_selection.json"],
        )
    return freeze


def validate_freeze(root, experiment_id):
    # Check frozen selection bytes and their accepted input identities.
    path = Path(root) / "frozen_selection.json"
    if not path.exists():
        raise WorkflowError("Confirmation requires a persisted tuning-selected freeze")
    freeze = read_json(path)
    validate_manifest(Path(root) / "freeze_completion.json", hash_object(freeze))
    if freeze["experiment_id"] != experiment_id:
        raise WorkflowError("Freeze experiment mismatch")
    for path, digest in freeze["tuning_evidence"].items():
        if file_hash(path) != digest:
            raise WorkflowError("Frozen tuning evidence changed")
    return freeze


def require_passed_verification(result):
    # Require a passed independent scientific check before publication.
    if not isinstance(result, dict) or result.get("status") != "passed":
        raise WorkflowError("Independent confirmation verification did not pass")
    return result


def validate_confirmation_exposure(root, freeze, population, eid, allow_running=False):
    # Reconcile the confirmation score with its reservation and journal.
    events = read_exposures(root)
    part = [e for e in events if e["exposure_id"] == eid]
    digest = hash_object(freeze)
    population_hash = hash_object(
        {k: population[k] for k in ["key_sha256", "scored_rows"]}
    )
    if (
        not part
        or population.get("freeze_hash") != digest
        or population.get("exposure_id") != eid
    ):
        raise WorkflowError("Confirmation exposure/population identity mismatch")
    bound = False
    running = False
    phase = None
    for e in part:
        if (
            e["freeze_hash"] != digest
            or e["source_sha256"] != freeze["source_sha256"]
            or e["history_identity"] != freeze["history_identity"]
            or e["boundaries"] != freeze["confirmation"]
        ):
            raise WorkflowError("Confirmation journal differs from frozen experiment")
        state = e["state"]
        if state == "reserved":
            if phase == "completed":
                raise WorkflowError("Completed exposure cannot be reserved again")
            if e["population_status"] != "pending" or e["population_hash"] is not None:
                raise WorkflowError("Reservation has premature population binding")
            bound = running = False
        elif state == "population_bound":
            if phase != "reserved":
                raise WorkflowError("Population binding requires a pending reservation")
            if (
                e["population_status"] != "verified"
                or e["population_hash"] != population_hash
            ):
                raise WorkflowError("Confirmation population binding mismatch")
            bound = True
        elif state == "running":
            if phase != "population_bound":
                raise WorkflowError(
                    "Running exposure requires an ordered population binding"
                )
            if not bound or e["population_hash"] != population_hash:
                raise WorkflowError(
                    "Running exposure lacks matching population binding"
                )
            running = True
        elif state == "completed":
            if phase != "running":
                raise WorkflowError("Completion requires an ordered running state")
            if not running or e["population_hash"] != population_hash:
                raise WorkflowError("Completed exposure lacks verified scoring history")
        elif state not in ["failed", "interrupted", "possibly_exposed"]:
            raise WorkflowError("Invalid confirmation exposure state")
        elif phase not in ["reserved", "population_bound", "running"]:
            raise WorkflowError("Invalid exposure failure transition")
        phase = state
    if part[-1]["state"] not in (
        ["running", "completed"] if allow_running else ["completed"]
    ):
        raise WorkflowError("Confirmation exposure is not successfully completed")
    return events


def freeze_or_confirm(stage, root, experiment_id, cfg, paths, reports_root):
    # Coordinate frozen selection, reserved confirmation, and recovery.
    if stage == "freeze":
        f = freeze_selection(root, experiment_id, cfg, paths, reports_root)
        return {
            "status": "completed",
            "stage": "freeze",
            "experiment_id": experiment_id,
            "selected_candidate_id": f["selected_candidate_id"],
            "run_directory": str(root),
        }
    from .history_splits import materialize_confirmation_population
    import pandas as pd

    root = Path(root)
    freeze = validate_freeze(root, experiment_id)
    digest = hash_object(freeze)
    report = Path(reports_root) / experiment_id
    completed = root / "confirmation_completion.json"
    selected_marker = root / "selected_completion.json"

    # Reuse accepted confirmation only after checking its frozen evidence.
    if completed.exists() and selected_marker.exists():
        validate_manifest(completed, experiment_id)
        validate_manifest(selected_marker, experiment_id)
        require_passed_verification(
            verify_saved_evidence(root, experiment_id, cfg, reports_root)
        )
        selected = read_json(root / "selected_configuration.json")
        if selected["complete_exposure_log"] != read_exposures(root):
            raise WorkflowError(
                "Selected handoff exposure snapshot differs from verified journal"
            )
        return {
            "status": "completed",
            "stage": "confirm",
            "experiment_id": experiment_id,
            "run_directory": str(root),
            "reused": True,
        }

    # Review the exposure journal before reserving confirmation access.
    previous = [e for e in read_exposures(root) if e["freeze_hash"] == digest]
    already_scored = bool(previous and previous[-1]["state"] == "completed")
    if completed.exists() and not already_scored:
        raise WorkflowError(
            "Published confirmation has no completed exposure; preserve for reconciliation"
        )
    eid = (
        previous[-1]["exposure_id"]
        if already_scored
        else reserve_exposure(root, freeze)
    )

    # Bind the reserved population before running the selected confirmation cell.
    try:
        name = "confirmation_" + freeze["training_start"][:4]
        marker = root / "confirmation_population_completion.json"
        if marker.exists():
            validate_manifest(marker, digest)
            pop = read_json(root / "population" / (name + ".json"))
            if pop["exposure_id"] != eid or pop["freeze_hash"] != digest:
                raise WorkflowError("Confirmation population exposure mismatch")
        else:
            manifest = read_json(root / "input_paths.json")["history_manifest"]
            pop = materialize_confirmation_population(manifest, cfg, freeze, root, eid)
            publish_manifest(
                root,
                "confirmation_population_completion.json",
                digest,
                ["population/" + name + ".json", "population/" + name + ".parquet"],
            )
        if not already_scored:
            bind_exposure(root, eid, pop)
            append_exposure(root, eid, "running")
        cells = []
        for cid, rep in [
            ("persistence", "persistence"),
            (freeze["selected_candidate_id"], freeze["representation"]),
        ]:
            cell = {"candidate_id": cid, "representation": rep, "fold": pop["fold"]}
            if already_scored:
                accepted, _ = accepted_cell(root, experiment_id, cell)
                if not accepted:
                    raise WorkflowError(
                        "Completed exposure lacks accepted cells; preserve for reconciliation"
                    )
                cells.append(accepted)
            else:
                cells.append(
                    execute_cell(
                        root,
                        experiment_id,
                        cfg,
                        paths["history_table"],
                        cell,
                        {
                            "run_directory": str(root),
                            "exposure_id": eid,
                            "freeze_hash": digest,
                        },
                    )
                )
        # No confirmed report, selected handoff or completion marker exists until
        # independent scientific checks pass. A publication crash can reuse cells.
        verification = require_passed_verification(
            verify_saved_evidence(
                root,
                experiment_id,
                cfg,
                reports_root,
                confirmation_cells=cells,
                allow_running_exposure=not already_scored,
                write=False,
            )
        )
        if not already_scored:
            append_exposure(root, eid, "completed")
        events = validate_confirmation_exposure(root, freeze, pop, eid)
        stable_cells = [
            {k: c[k] for k in ["metrics", "resources", "attempt"]} for c in cells
        ]
        result_path = root / "confirmation_result.json"
        if completed.exists():
            validate_manifest(completed, experiment_id)
            result = (
                read_json(result_path)
                if result_path.exists()
                else read_json(root / "selected_configuration.json")["confirmation"]
            )
            if (
                result["model"] != cells[1]["metrics"]
                or result["persistence"] != cells[0]["metrics"]
                or result["exposures"] != events
            ):
                raise WorkflowError(
                    "Published confirmation differs from verified cells/journal"
                )
        else:
            metrics = [c["metrics"] for c in cells]
            result = {
                "schema_version": 1,
                "experiment_id": experiment_id,
                "selected_candidate_id": freeze["selected_candidate_id"],
                "freeze_hash": digest,
                "exposure_id": eid,
                "population": pop,
                "cells": stable_cells,
                "model": metrics[1],
                "persistence": metrics[0],
                "contexts": confirmation_contexts(cells, pop, paths),
                "exposures": events,
                "final_test_scored": False,
                "availability_limitation": "Retrospective after-issue-summary availability assumed; publication times unverified.",
                "interpretation": "Confirmation is a single held-out comparison; a negative improvement does not authorize new tuning.",
            }
            atomic_json(result_path, result)
        report.mkdir(parents=True, exist_ok=True)
        atomic_json(report / "confirmation.json", result)
        selected = {
            "schema_version": 1,
            "experiment_id": experiment_id,
            "frozen_selection": freeze,
            "confirmation": result,
            "complete_exposure_log": events,
            "final_test_scored": False,
            "refit_through_2020": False,
            "feature003_handoff": "Use these immutable rules for final evaluation; feature002 does not refit through2020 or score2021–2025.",
        }
        atomic_json(root / "selected_configuration.json", selected)
        atomic_json(report / "selected_configuration.json", selected)
        verification.update(exposure_order="passed", exposure_state="completed")
        atomic_json(report / "acceptance.json", verification)
        if not completed.exists():
            publish_manifest(
                root,
                "confirmation_completion.json",
                experiment_id,
                [
                    "frozen_selection.json",
                    "confirmation_population_completion.json",
                    "confirmation_result.json",
                    *[
                        str((Path(c["attempt"]) / "completion.json").relative_to(root))
                        for c in cells
                    ],
                ],
                {"exposure_id": eid},
            )
        publish_manifest(
            root,
            "selected_completion.json",
            experiment_id,
            ["selected_configuration.json", "confirmation_completion.json"],
        )
        return {
            "status": "completed",
            "stage": "confirm",
            "experiment_id": experiment_id,
            "run_directory": str(root),
            "report_directory": str(report),
            "reused": False,
        }
    except BaseException as e:
        # A completed scientific exposure remains completed if only publication
        # failed. Its repair must not reserve an exposure or execute workers again.
        if exposure_event(root, eid)["state"] != "completed":
            append_exposure(
                root,
                eid,
                (
                    "interrupted"
                    if isinstance(e, KeyboardInterrupt)
                    or getattr(e, "code", 0) in [130, 143]
                    else "failed"
                ),
            )
        raise


def compare_saved_metrics(actual, expected, label):
    import numpy as np

    # Recompute error totals and compare them with stored metrics.
    keys = [
        "n",
        "sum_abs_error",
        "sum_squared_error",
        "sum_error",
        "mae_c",
        "rmse_c",
        "bias_c",
    ]
    if "mae_skill" in expected:
        keys.append("mae_skill")
    for key in keys:
        if key not in actual:
            # Version1 absent seasons had no stored sums. Their mathematical sums
            # are zero; nonempty groups must always carry all error sums.
            if expected["n"] == 0 and key.startswith("sum_"):
                value = 0.0
            else:
                raise WorkflowError(f"Missing {label} metric: {key}")
        else:
            value = actual[key]
        wanted = expected[key]
        if wanted is None:
            valid = value is None
        elif key == "n":
            valid = type(value) is int and value == wanted
        else:
            try:
                valid = bool(
                    np.isfinite(value)
                    and np.isclose(value, wanted, rtol=1e-12, atol=1e-9)
                )
            except TypeError:
                valid = False
        if not valid:
            raise WorkflowError(f"{label} metric mismatch: {key}")
    if "mae_skill" in expected and actual.get("skill_undefined_reason") != expected.get(
        "skill_undefined_reason"
    ):
        raise WorkflowError(f"{label} undefined skill reason mismatch")


def verify_saved_evidence(
    root,
    experiment_id,
    cfg,
    reports_root,
    confirmation_cells=None,
    allow_running_exposure=False,
    write=True,
):
    """Independently recompute acceptance from immutable saved prediction tables."""
    import numpy as np, pandas as pd
    from .experiments import error_sums, aggregate_metrics

    cells, states = collect_cells(root, experiment_id, cfg)
    confirmation = list(confirmation_cells or [])
    if (
        confirmation_cells is None
        and (Path(root) / "confirmation_completion.json").exists()
    ):
        validate_manifest(Path(root) / "confirmation_completion.json", experiment_id)
        freeze = validate_freeze(root, experiment_id)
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
        for cid, rep in [
            ("persistence", "persistence"),
            (freeze["selected_candidate_id"], freeze["representation"]),
        ]:
            cell, _ = accepted_cell(
                root,
                experiment_id,
                {"candidate_id": cid, "representation": rep, "fold": fold},
            )
            if not cell:
                raise WorkflowError("Incomplete confirmation evidence")
            confirmation.append(cell)
    checks = []
    pooled = {}

    # Recompute each saved cell's keys, preprocessing checks, and metrics.
    for cell in [*cells, *confirmation]:
        m = cell["metrics"]
        p = Path(cell["attempt"])
        frame = pd.read_parquet(p / "predictions.parquet")
        name = m["fold_id"] + "_" + m["history_start"][:4]
        population = read_json(Path(root) / "population" / (name + ".json"))
        fold = population["fold"]
        keys = pd.read_parquet(Path(root) / "population" / (name + ".parquet"))
        actual = frame[["STATION", "target_date"]].reset_index(drop=True)
        if (
            not actual.equals(keys)
            or len(frame) != population["scored_rows"]
            or frame.target_date.max()
            > pd.Timestamp(
                "2020-12-31" if m["fold_id"] == "confirmation" else "2015-12-31"
            )
        ):
            raise WorkflowError("Saved evaluation keys/dates differ")
        if (
            not (frame.DATE + pd.Timedelta(days=1)).equals(frame.target_date)
            or m["actual_training_max"] >= fold["first_issue_day"]
            or m["training_key_sha256"] != population["training_key_sha256"]
        ):
            raise WorkflowError("Saved training/calendar identity differs")
        sums = error_sums(frame.target_tmax, frame.prediction)
        baseline = aggregate_metrics([error_sums(frame.target_tmax, frame.TMAX)])
        compare_saved_metrics(m, aggregate_metrics([sums], baseline["mae_c"]), "fold")
        if not np.array_equal(
            (frame.prediction - frame.target_tmax).to_numpy(),
            frame.signed_error.to_numpy(),
        ):
            raise WorkflowError("Saved signed error mismatch")
        context = contextual_metrics(frame)
        stored_station = (
            pd.read_parquet(p / "station_metrics.parquet")
            .sort_values("STATION")
            .reset_index(drop=True)
        )
        recomputed = (
            pd.DataFrame(context["stations"])
            .sort_values("STATION")
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(stored_station, recomputed, check_exact=True)
        if not np.isclose(
            m["mean_station_mae_c"],
            context["mean_station_mae_c"],
            rtol=1e-12,
            atol=1e-9,
        ):
            raise WorkflowError("Mean station MAE mismatch")
        stored_seasons = read_json(p / "season_metrics.json")
        if (
            not isinstance(stored_seasons, list)
            or len(stored_seasons) != 4
            or {r.get("season") for r in stored_seasons} != {"DJF", "MAM", "JJA", "SON"}
        ):
            raise WorkflowError(
                "Saved seasons must contain exactly four unique seasons"
            )
        expected_seasons = {r["season"]: r for r in context["seasons"]}
        for season in stored_seasons:
            expected = expected_seasons[season["season"]]
            if expected["n"] == 0:
                expected = {
                    **expected,
                    "sum_abs_error": 0.0,
                    "sum_squared_error": 0.0,
                    "sum_error": 0.0,
                }
            compare_saved_metrics(season, expected, "season " + season["season"])
        fit = read_json(p / "fit_metadata.json")
        resource = cell["resources"]
        if (
            fit["training_rows"] != population["training_rows"]
            or fit["training_key_sha256"] != population["training_key_sha256"]
            or fit["training_only"] is not True
        ):
            raise WorkflowError("Fit metadata not training-bound")
        if (
            resource["termination_reason"] is not None
            or resource["sampled_peak_rss_bytes"] is None
            or resource["sampled_peak_rss_bytes"]
            > cfg["resources"]["max_tree_rss_bytes"]
            or resource["elapsed_seconds"] > cfg["resources"]["max_cell_seconds"]
        ):
            raise WorkflowError("Accepted cell fails declared resources")
        for k, limit in [
            ("available_memory_bytes", "min_available_memory_bytes"),
            ("free_staging_bytes", "min_free_staging_bytes"),
        ]:
            if resource["preflight"][k] < cfg["resources"][limit]:
                raise WorkflowError("Accepted cell failed resource preflight")
        if m["transformed_feature_count"] != len(fit["transformed_features"]):
            raise WorkflowError("Reported feature dimension mismatch")
        if (
            m["representation"].startswith("pca")
            and m["transformed_feature_count"]
            != len(fit["transform"]["components"]) + 11
        ):
            raise WorkflowError("PCA dimension mismatch")
        if m["fold_id"] != "confirmation":
            pooled.setdefault(m["candidate_id"], []).append(sums)
        checks.append(
            {
                "candidate_id": m["candidate_id"],
                "fold_id": m["fold_id"],
                "n": len(frame),
                "key_sha256": m["key_sha256"],
                "training_key_sha256": m["training_key_sha256"],
                "raw_features": m["raw_feature_count"],
                "transformed_features": m["transformed_feature_count"],
                "sum_recomputation": "passed",
                "calendar": "passed",
                "context_reconciliation": "passed",
                "resource_gate": "passed",
            }
        )

    # Reconcile pooled comparisons with the published ablation report.
    ablation = read_json(Path(reports_root) / experiment_id / "ablation.json")
    for row in ablation["candidates"]:
        if row["candidate_id"] in pooled:
            recomputed = aggregate_metrics(pooled[row["candidate_id"]])
            for k in ["n", "mae_c", "rmse_c", "bias_c"]:
                if not np.isclose(
                    recomputed[k], row["metrics"][k], rtol=1e-12, atol=1e-10
                ):
                    raise WorkflowError("Pooled metric mismatch")

    # Verify reservation order and population binding for confirmation access.
    events = read_exposures(root)
    if confirmation:
        freeze = validate_freeze(root, experiment_id)
        pop = read_json(
            Path(root)
            / "population"
            / ("confirmation_" + freeze["training_start"][:4] + ".json")
        )
        events = validate_confirmation_exposure(
            root, freeze, pop, pop["exposure_id"], allow_running_exposure
        )
    for eid in dict.fromkeys(e["exposure_id"] for e in events):
        part = [e for e in events if e["exposure_id"] == eid]
        bound = False
        for e in part:
            if e["state"] == "reserved":
                if (
                    e["population_status"] != "pending"
                    or e["population_hash"] is not None
                ):
                    raise WorkflowError("Reservation has premature population binding")
                bound = False
            if e["state"] == "population_bound":
                if not e["population_hash"] or e["population_status"] != "verified":
                    raise WorkflowError("Invalid population binding")
                bound = True
            if e["state"] in ["running", "completed"] and not bound:
                raise WorkflowError("Exposure ordering invalid")
    complete = (
        len(cells) == 33
        and len(confirmation) == 2
        and bool(events)
        and events[-1]["state"]
        in (["running", "completed"] if allow_running_exposure else ["completed"])
    )
    mapping = {
        "FR-001": "Verified parent/history manifest and original001 key hashes; tests.test_history_cli",
        "FR-002": "history_features; tests.test_history.HistoryCalendarTests; feature_audit.json",
        "FR-003": "77 temperature/6 coverage/5 context schema; transform metadata",
        "FR-004": "Exact calendar fixtures and future-observation mutation test; fixed issue boundaries",
        "FR-005": "matrix33; ablation.json; every declared cell disposition",
        "FR-006": "RepresentationTransform selected; training-key-bound medians/masks; held-out mutation fixtures",
        "FR-007": "Float64 training PCA, raw covariance spectra, fitted components and reference fixtures",
        "FR-008": "Two target-date fitting histories; population training hashes; same evaluation keys",
        "FR-009": "Training-only fit API; empty-column adapter; fitted medians/scales/components fixtures",
        "FR-010": "Recomputed float64 fold/pooled errors, dimensions and measured resources",
        "FR-011": "Recomputed target-date season/station groups; context.json coverage eras",
        "FR-012": "Manifest-bound timing audit, quantified unknowns; timing_feasibility.json",
        "FR-013": "No clock predictor; unestablished reporting/publication timing documented",
        "FR-014": "freeze_completion.json binds completed tuning evidence before confirmation reservation",
        "FR-015": "Hash-chained fsynced exposure journal; retry and idempotent confirmation fixtures",
        "FR-016": "ablation/context/timing/confirmation/selected_configuration and ignored local reports",
        "SC-001": "Calendar fixtures cover offsets1–30, all windows/minima/ddof and gaps",
        "SC-002": "33 completed tuning cells; 10 eligible learned alternatives and shared persistence",
        "SC-003": "Exact keys and training population hashes validated for every cell",
        "SC-004": "Every saved prediction reconciles once per season/station; timing infeasibility quantified",
        "SC-005": "Frozen tuning-only selection;2 confirmed cells; final_test_scored=false",
    }
    result = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "status": "passed" if complete else "partial",
        "tuning_cells": len(cells),
        "confirmation_cells": len(confirmation),
        "cell_checks": checks,
        "pooled_recomputation": {
            cid: aggregate_metrics(rows) for cid, rows in pooled.items()
        },
        "requirement_evidence": mapping,
        "story_criteria": {
            "US1": "Exact past-only features and common primary populations",
            "US2": "Five representations × two histories × three folds; training-only transforms",
            "US3": "Reconciled context, timing limitations, immutable freeze and ordered confirmation exposures",
        },
        "exposure_order": "passed" if events else "not_yet_exposed",
        "final_test_scored": False,
        "refit_through_2020": False,
    }
    if write:
        atomic_json(Path(reports_root) / experiment_id / "acceptance.json", result)
    return result


def saved_timing_sensitivity(cells, restricted_keys, feasibility):
    """Six paired subset evaluations, conditional on predeclared audit feasibility."""
    import pandas as pd
    from .experiments import aggregate_metrics, error_sums

    if not feasibility["feasible"]:
        return []
    results = []
    for fold in ["fold1", "fold2", "fold3"]:
        keys = (
            restricted_keys[fold]
            .sort_values(["STATION", "target_date"])
            .reset_index(drop=True)
        )
        if (
            keys.duplicated(["STATION", "target_date"]).any()
            or keys.STATION.nunique() < 30
        ):
            raise WorkflowError("Timing subset lacks unique keys or30 stations")
        digest = key_hash(zip(keys.STATION, keys.target_date.dt.strftime("%Y-%m-%d")))
        for rep in ["compact", "expanded"]:
            matching = [
                c
                for c in cells
                if c["metrics"]["candidate_id"] == rep + "_1950"
                and c["metrics"]["fold_id"] == fold
            ]
            if len(matching) != 1:
                raise WorkflowError(
                    "Timing sensitivity requires both saved full-history pipelines in every fold"
                )
            frame = pd.read_parquet(
                Path(matching[0]["attempt"]) / "predictions.parquet"
            )
            subset = (
                frame.merge(
                    keys,
                    on=["STATION", "target_date"],
                    how="inner",
                    validate="one_to_one",
                )
                .sort_values(["STATION", "target_date"])
                .reset_index(drop=True)
            )
            if (
                not subset[["STATION", "target_date"]].equals(keys)
                or len(subset) / len(frame) < 0.8
            ):
                raise WorkflowError("Timing sensitivity fails common-key80% threshold")
            baseline = aggregate_metrics([error_sums(subset.target_tmax, subset.TMAX)])
            results.append(
                {
                    "candidate_id": rep + "_1950",
                    "fold_id": fold,
                    "key_sha256": digest,
                    "primary_rows": len(frame),
                    "fraction": len(subset) / len(frame),
                    "metrics": aggregate_metrics(
                        [error_sums(subset.target_tmax, subset.prediction)],
                        baseline["mae_c"],
                    ),
                    "additional_fits": 0,
                }
            )
    return results


def history_runtime_provenance(manifest, cfg, current, stage):
    # Record the implementation and configuration used by the history runner.
    if manifest.get("source_sha256") != cfg["parent_source_sha256"] or manifest.get(
        "config_sha256"
    ) != hash_object(cfg):
        raise WorkflowError(
            "History source/configuration mismatch", 2, "identity_mismatch"
        )
    original = manifest["producer"]["provenance"]
    if original != current and stage != "summarize":
        raise WorkflowError(
            "History producer is incompatible with current scientific runtime; regenerate in a new directory",
            2,
            "identity_mismatch",
        )
    return original
