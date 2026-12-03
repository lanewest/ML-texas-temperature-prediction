"""Training-only definitions and saved-prediction final statistics; no graphics."""

import math
from pathlib import Path
import numpy as np
import pandas as pd
from .artifacts import WorkflowError, key_hash


def training_statistics(frame, cfg):
    # Derive extreme thresholds and representative stations from training only.
    split = cfg["split"]
    rule = cfg["representatives"]
    extreme = cfg["extremes"]
    if (
        frame.empty
        or not frame.target_date.between(
            pd.Timestamp(split["training_start"]),
            pd.Timestamp(split["training_target_end"]),
        ).all()
        or frame.target_date.max() >= pd.Timestamp(split["first_issue_day"])
    ):
        raise WorkflowError(
            "Training statistics crossed the permitted cutoff",
            5,
            "training_availability",
        )
    if not np.isfinite(frame.target_tmax).all() or not np.isfinite(frame.TMAX).all():
        raise WorkflowError(
            "Training statistic population is not eligible", 5, "training_availability"
        )
    if frame.duplicated(["STATION", "target_date"]).any():
        raise WorkflowError("Duplicate statistic training keys")
    ordered = frame.sort_values(["STATION", "target_date"])
    digest = key_hash(
        zip(ordered.STATION.astype(str), ordered.target_date.dt.strftime("%Y-%m-%d"))
    )
    values = frame.target_tmax.to_numpy(dtype="float64")

    # Learn pooled extreme thresholds before the final test is accessed.
    q05, q95 = np.quantile(values, extreme["quantiles"], method=extreme["method"])
    thresholds = {
        "q05_c": float(q05),
        "q95_c": float(q95),
        "quantiles": extreme["quantiles"],
        "method": extreme["method"],
        "pooling": extreme["pooling"],
        "cold_operator": "<=",
        "hot_operator": ">=",
        "training_rows": len(frame),
        "training_key_sha256": digest,
        "declared_training_target_end": split["training_target_end"],
        "units": "degrees Celsius",
    }

    # Choose representative stations by training coverage and location only.
    coordinates = frame.groupby("STATION", sort=True)[
        ["LATITUDE", "LONGITUDE"]
    ].median()
    missing = coordinates.index[coordinates.isna().any(axis=1)].astype(str).tolist()
    coordinates = coordinates.dropna().reset_index()
    recent = (
        frame.loc[
            frame.target_date.between(
                pd.Timestamp(rule["coverage_start"]), pd.Timestamp(rule["coverage_end"])
            )
        ]
        .groupby("STATION")
        .size()
    )
    denominator = (
        pd.Timestamp(rule["coverage_end"]) - pd.Timestamp(rule["coverage_start"])
    ).days + 1
    coordinates["recent_training_rows"] = (
        coordinates.STATION.map(recent).fillna(0).astype(int)
    )
    coordinates["coverage_fraction"] = coordinates.recent_training_rows / denominator
    selected = []
    lat = lon = None

    # Rank coverage deterministically within geographic quadrants.
    if len(coordinates):
        lat = float(coordinates.LATITUDE.median())
        lon = float(coordinates.LONGITUDE.median())
        coordinates["quadrant"] = np.where(
            coordinates.LATITUDE >= lat, "N", "S"
        ) + np.where(coordinates.LONGITUDE >= lon, "E", "W")
        ranked = coordinates.sort_values(
            ["coverage_fraction", "STATION"], ascending=[False, True]
        )
        for quadrant in ["NE", "NW", "SE", "SW"]:
            group = ranked[ranked.quadrant == quadrant]
            if len(group):
                selected.append(str(group.iloc[0].STATION))
        for sid in ranked.STATION.astype(str):
            if len(selected) >= rule["stations"]:
                break
            if sid not in selected:
                selected.append(sid)
    rows = [
        coordinates.loc[coordinates.STATION == sid].iloc[0].to_dict()
        for sid in selected
    ]
    representatives = {
        "stations": selected,
        "selected": rows,
        "excluded_missing_coordinates": missing,
        "coordinate_split": {"latitude": lat, "longitude": lon},
        "coverage_start": rule["coverage_start"],
        "coverage_end": rule["coverage_end"],
        "coverage_denominator_days": denominator,
        "display_start": rule["display_start"],
        "display_end": rule["display_end"],
        "training_only": True,
        "training_key_sha256": digest,
    }
    return {
        "thresholds": thresholds,
        "representatives": representatives,
        "training_rows": len(frame),
        "training_key_sha256": digest,
    }


METHODS = ["selected", "persistence"]


def group_metrics(frame):
    from .experiments import error_sums, aggregate_metrics

    # Calculate paired model and persistence errors for one observed or absent group.
    n = len(frame)
    digest = key_hash(
        zip(frame.STATION.astype(str), frame.target_date.dt.strftime("%Y-%m-%d"))
    )
    if not n:
        empty = {
            "n": 0,
            "sum_abs_error": 0.0,
            "sum_squared_error": 0.0,
            "sum_error": 0.0,
            "mae_c": None,
            "rmse_c": None,
            "bias_c": None,
            "mae_skill": None,
            "skill_undefined_reason": "no_eligible_rows",
        }
        return {
            "status": "absent",
            "n": 0,
            "key_sha256": digest,
            "methods": {method: dict(empty) for method in METHODS},
        }
    baseline = aggregate_metrics(
        [error_sums(frame.target_tmax, frame.persistence_prediction)]
    )["mae_c"]
    methods = {
        method: aggregate_metrics(
            [error_sums(frame.target_tmax, frame[method + "_prediction"])], baseline
        )
        for method in METHODS
    }
    return {"status": "observed", "n": n, "key_sha256": digest, "methods": methods}


def paired_summary(frame, cfg, station_universe=None, thresholds=None):
    # Validate saved paired predictions before grouping errors by date and station.
    required = [
        "STATION",
        "DATE",
        "target_date",
        "target_tmax",
        "current_tmax",
        *[m + "_prediction" for m in METHODS],
        *[m + "_signed_error" for m in METHODS],
    ]
    if (
        not set(required) <= set(frame.columns)
        or frame.empty
        or frame.duplicated(["STATION", "target_date"]).any()
    ):
        raise WorkflowError(
            "Invalid/empty paired prediction schema/keys", 5, "metric_validation"
        )
    if (
        not (frame.DATE + pd.Timedelta(days=1)).equals(frame.target_date)
        or not frame.target_date.between(
            pd.Timestamp(cfg["split"]["evaluation_start"]),
            pd.Timestamp(cfg["split"]["evaluation_end"]),
        ).all()
    ):
        raise WorkflowError(
            "Prediction horizon/period mismatch", 5, "metric_validation"
        )
    for name in required[3:]:
        if not np.isfinite(frame[name]).all():
            raise WorkflowError(
                "Nonfinite paired values: " + name, 5, "metric_validation"
            )
    if not np.array_equal(
        frame.current_tmax.to_numpy(dtype="float64"),
        frame.persistence_prediction.to_numpy(dtype="float64"),
    ):
        raise WorkflowError("Persistence is not current TMAX", 5, "metric_validation")

    # Require each saved signed error to equal prediction minus observation.
    for method in METHODS:
        if not np.array_equal(
            frame[method + "_signed_error"].to_numpy(dtype="float64"),
            frame[method + "_prediction"].to_numpy(dtype="float64")
            - frame.target_tmax.to_numpy(dtype="float64"),
        ):
            raise WorkflowError(
                "Prediction-minus-observation signed error mismatch",
                5,
                "metric_validation",
            )
    frame = frame.sort_values(["STATION", "target_date"]).reset_index(drop=True)
    universe = sorted(
        set(frame.STATION.astype(str))
        if station_universe is None
        else set(map(str, station_universe))
    )
    if not set(frame.STATION.astype(str)) <= set(universe):
        raise WorkflowError(
            "Prediction station absent from declared source universe",
            5,
            "metric_validation",
        )

    # Keep observation-weighted, seasonal, yearly, and station summaries separate.
    overall = group_metrics(frame)
    years = [
        {"year": year, **group_metrics(frame.loc[frame.target_date.dt.year == year])}
        for year in range(
            int(cfg["split"]["evaluation_start"][:4]),
            int(cfg["split"]["evaluation_end"][:4]) + 1,
        )
    ]
    seasons = [
        {
            "season": season,
            **group_metrics(frame.loc[frame.target_date.dt.month.isin(months)]),
        }
        for season, months in [
            ("DJF", [12, 1, 2]),
            ("MAM", [3, 4, 5]),
            ("JJA", [6, 7, 8]),
            ("SON", [9, 10, 11]),
        ]
    ]
    by_station = {str(sid): part for sid, part in frame.groupby("STATION", sort=True)}
    stations = [
        {"STATION": sid, **group_metrics(by_station.get(sid, frame.iloc[:0]))}
        for sid in universe
    ]
    for groups in [years, seasons, stations]:
        if sum(g["n"] for g in groups) != len(frame):
            raise WorkflowError(
                "Group counts do not partition the scored population",
                5,
                "metric_validation",
            )
    means = {
        method: float(
            np.mean([g["methods"][method]["mae_c"] for g in stations if g["n"]])
        )
        for method in METHODS
    }
    extremes = None

    # Apply training-derived tail thresholds without learning from final outcomes.
    if thresholds is not None:
        if (
            thresholds["training_rows"] < 1
            or thresholds["declared_training_target_end"]
            != cfg["split"]["training_target_end"]
            or thresholds["q05_c"] > thresholds["q95_c"]
        ):
            raise WorkflowError(
                "Extreme thresholds are not valid pretest statistics",
                5,
                "metric_validation",
            )
        cold = frame.target_tmax <= thresholds["q05_c"]
        hot = frame.target_tmax >= thresholds["q95_c"]
        extremes = {
            "thresholds": thresholds,
            "cold": group_metrics(frame.loc[cold]),
            "hot": group_metrics(frame.loc[hot]),
            "intersection_rows": int((cold & hot).sum()),
            "interpretation": "Pooled training-defined regional absolute tails; subsets may overlap and are not a partition.",
        }
    return {
        "schema_version": 1,
        "n": len(frame),
        "key_sha256": overall["key_sha256"],
        "overall": overall,
        "years": years,
        "seasons": seasons,
        "stations": stations,
        "mean_station_mae_c": means,
        "extremes": extremes,
        "availability": cfg["availability"],
        "eligibility": cfg["eligibility"],
    }


def compare_evidence(actual, expected, label="evidence"):
    # Compare recomputed scientific evidence with its saved representation.
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise WorkflowError(label + " field set differs", 5, "metric_verification")
        for k in expected:
            compare_evidence(actual[k], expected[k], label + "." + k)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise WorkflowError(label + " list differs", 5, "metric_verification")
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare_evidence(a, b, label + f"[{i}]")
    elif type(expected) is float:
        if (
            type(actual) not in (int, float)
            or not np.isfinite(actual)
            or not np.isclose(actual, expected, rtol=1e-12, atol=1e-9)
        ):
            raise WorkflowError(
                label + " numeric value differs", 5, "metric_verification"
            )
    elif type(actual) is not type(expected) or actual != expected:
        raise WorkflowError(label + " value differs", 5, "metric_verification")


def format_scientific_value(value, kind, reporting_policy):
    # Apply the declared display precision while preserving raw evidence.
    if value is None:
        return "N/A"
    if type(value) not in (int, float) or not math.isfinite(value):
        raise WorkflowError(
            "Displayed scientific value is nonfinite/unsupported", 5, "claim_format"
        )
    if kind == "count":
        if type(value) is not int:
            raise WorkflowError("Count must be an integer", 5, "claim_format")
        return str(value)
    # Normalize displayed negative zero at the requested precision.
    decimals = (
        reporting_policy["fraction_decimals"]
        if kind == "fraction"
        else (
            reporting_policy["percentage_decimals"]
            if kind == "percentage"
            else reporting_policy["temperature_and_error_decimals"]
        )
    )
    if round(value * (100 if kind == "percentage" else 1), decimals) == 0:
        value = 0.0
    if kind in ["temperature", "error"]:
        return f"{value:.{reporting_policy['temperature_and_error_decimals']}f}"
    if kind in ["number", "duration", "memory"]:
        return f"{value:.{reporting_policy['temperature_and_error_decimals']}f}"
    if kind == "fraction":
        return f"{value:.{reporting_policy['fraction_decimals']}f}"
    if kind == "percentage":
        return f"{100*value:.{reporting_policy['percentage_decimals']}f}%"
    raise WorkflowError("Unknown scientific display kind", 5, "claim_format")


def quantile_interval(values, policy):
    # Calculate the configured percentile interval from finite bootstrap samples.
    q = policy["quantile_probabilities"]
    if q != [0.025, 0.975] or policy["quantile_method"] != "linear":
        raise WorkflowError(
            "Unknown probability scale or quantile method", 2, "bootstrap_policy"
        )
    low, high = np.quantile(
        np.asarray(values, dtype="float64"), q, method=policy["quantile_method"]
    )
    if not np.isfinite([low, high]).all():
        raise WorkflowError("Nonfinite bootstrap interval", 5, "bootstrap_statistics")
    return float(low), float(high)


def diagnostic_cases(frame, cfg, representatives, features=None, feature_frame=None):
    # Select the declared representative series and largest saved model errors.
    features = features or []
    rule = cfg["representatives"]
    calendar = pd.date_range(rule["display_start"], rule["display_end"])
    series = []

    # Keep the preselected stations and fixed display calendar, including gaps.
    for sid in representatives["stations"]:
        part = frame.loc[
            (frame.STATION.astype(str) == sid)
            & frame.target_date.between(calendar[0], calendar[-1])
        ].set_index("target_date")
        if part.index.duplicated().any():
            raise WorkflowError(
                "Duplicate representative series date", 5, "case_validation"
            )
        display = part.reindex(calendar)
        rows = []
        for day, row in display.iterrows():
            values = {
                "observed_c": row.target_tmax,
                "selected_prediction_c": row.selected_prediction,
                "persistence_prediction_c": row.persistence_prediction,
            }
            rows.append(
                {
                    "target_date": str(day.date()),
                    **{k: None if pd.isna(v) else float(v) for k, v in values.items()},
                }
            )
        series.append(
            {
                "STATION": sid,
                "status": "observed" if len(part) else "absent",
                "n": len(part),
                "missing_dates": len(calendar) - len(part),
                "display_start": rule["display_start"],
                "display_end": rule["display_end"],
                "rows": rows,
                "selection_basis": "pretest coverage/geographic rule; no outcome-driven replacement",
            }
        )

    # Rank the largest saved model errors using the fixed diagnostic rule.
    worst = (
        frame.assign(
            selected_absolute_error=np.abs(
                frame.selected_prediction - frame.target_tmax
            )
        )
        .sort_values(
            ["selected_absolute_error", "STATION", "target_date"],
            ascending=[False, True, True],
        )
        .head(cfg["large_errors"]["count"])
    )
    if (
        feature_frame is not None
        and feature_frame.duplicated(["STATION", "DATE"]).any()
    ):
        raise WorkflowError("Ambiguous raw case features", 5, "case_validation")
    cases = []
    for row in worst.itertuples():
        missing = None
        if feature_frame is not None:
            raw = feature_frame.loc[
                (feature_frame.STATION == row.STATION)
                & (feature_frame.DATE == row.DATE)
            ]
            if len(raw) != 1 or not set(features) <= set(raw.columns):
                raise WorkflowError(
                    "Raw case features do not match issue keys", 5, "case_validation"
                )
            missing = [name for name in features if pd.isna(raw.iloc[0][name])]
        cases.append(
            {
                "STATION": str(row.STATION),
                "DATE": str(row.DATE.date()),
                "target_date": str(row.target_date.date()),
                "observed_c": float(row.target_tmax),
                "selected_prediction_c": float(row.selected_prediction),
                "persistence_prediction_c": float(row.persistence_prediction),
                "selected_signed_error_c": float(row.selected_signed_error),
                "persistence_signed_error_c": float(row.persistence_signed_error),
                "selected_absolute_error_c": float(abs(row.selected_signed_error)),
                "persistence_absolute_error_c": float(
                    abs(row.persistence_signed_error)
                ),
                "missing_predictor_count": None if missing is None else len(missing),
                "missing_predictors": missing,
                "missingness_reason": (
                    None
                    if missing is not None
                    else "Raw feature missingness was not supplied."
                ),
                "limitation": "Worst-error diagnostic, not typical performance; daily reporting/publication timing remains unverified.",
            }
        )
    return {
        "schema_version": 1,
        "representative_selection": representatives,
        "representative_series": series,
        "worst_errors": cases,
        "case_rule": cfg["large_errors"],
        "interpretation": "Predeclared illustrative cases do not authorize model changes.",
    }


def daily_sufficient_statistics(frame, cfg):
    # Pool both methods by calendar day for paired block resampling.
    for name in ["target_tmax", "selected_prediction", "persistence_prediction"]:
        if not np.isfinite(frame[name]).all():
            raise WorkflowError("Invalid daily error data", 5, "bootstrap_statistics")
    if frame.duplicated(["STATION", "target_date"]).any():
        raise WorkflowError("Duplicate daily keys", 5, "bootstrap_statistics")
    calendar = pd.date_range(
        cfg["split"]["evaluation_start"], cfg["split"]["evaluation_end"]
    )
    work = pd.DataFrame(
        {
            "target_date": frame.target_date,
            "n": 1,
            "selected_sum_abs_error": np.abs(
                frame.selected_prediction.to_numpy(dtype="float64")
                - frame.target_tmax.to_numpy(dtype="float64")
            ),
            "persistence_sum_abs_error": np.abs(
                frame.persistence_prediction.to_numpy(dtype="float64")
                - frame.target_tmax.to_numpy(dtype="float64")
            ),
        }
    )
    daily = work.groupby("target_date", sort=True).sum().reindex(calendar, fill_value=0)
    daily.index.name = "target_date"
    daily = daily.reset_index()
    daily["n"] = daily.n.astype("int64")
    if int(daily.n.sum()) != len(frame):
        raise WorkflowError(
            "Daily calendar lost scored rows", 5, "bootstrap_statistics"
        )
    return daily


def draw_calendar_indices(rng, n, block_days):
    # Draw complete calendar blocks so stations and methods stay paired.
    if type(n) is not int or type(block_days) is not int or not 1 <= block_days <= n:
        raise WorkflowError("Invalid calendar block dimensions", 2, "bootstrap_policy")
    starts = rng.integers(
        0, n - block_days + 1, size=(n + block_days - 1) // block_days
    )
    return (starts[:, None] + np.arange(block_days)[None, :]).reshape(-1)[:n]


def bootstrap_estimate(daily, indices):
    # Convert resampled daily totals into paired error and skill estimates.
    counts = daily["n"].to_numpy(dtype="int64")
    n = int(counts[indices].sum())
    if not n:
        return {
            k: None
            for k in [
                "selected_minus_persistence_mae_c",
                "selected_mae_c",
                "persistence_mae_c",
                "mae_skill",
            ]
        }
    selected = float(
        daily["selected_sum_abs_error"].to_numpy(dtype="float64")[indices].sum() / n
    )
    baseline = float(
        daily["persistence_sum_abs_error"].to_numpy(dtype="float64")[indices].sum() / n
    )
    return {
        "selected_minus_persistence_mae_c": selected - baseline,
        "selected_mae_c": selected,
        "persistence_mae_c": baseline,
        "mae_skill": 1 - selected / baseline if baseline > 0 else None,
    }


def bootstrap_statistics(
    daily,
    cfg,
    checkpoint=None,
    stop_after=None,
    aggregation_seconds=0.0,
    clock=None,
    input_identity=None,
):
    import hashlib, time
    from .artifacts import hash_object, read_json, atomic_json
    from .final_config import validate_final_config

    # Resample saved daily statistics using the fixed generator and block policy.
    validate_final_config(cfg)
    policy = cfg["bootstrap"]
    clock = clock or time.monotonic
    if stop_after is not None and not cfg.get("fixture"):
        raise WorkflowError(
            "Partial bootstrap controls are fixture-only", 2, "fixture_only"
        )
    records = daily.assign(
        target_date=daily.target_date.dt.strftime("%Y-%m-%d")
    ).to_dict("records")
    identity = hash_object(
        {"policy": policy, "daily": records, "input_identity": input_identity}
    )

    # Use the declared seeded generator so checkpoint replay is reproducible.
    rng = np.random.Generator(np.random.PCG64(policy["seed"]))
    estimands = policy["estimands"]
    state = {
        "identity": identity,
        "next_replicate": 0,
        "replicate_values": {k: [] for k in estimands},
        "date_draw_sha256": [],
        "undefined_reasons": {"zero_scored_rows": 0, "zero_persistence_mae": 0},
        "profile": None,
        "elapsed_seconds": 0.0,
    }

    # Restore generator state and accepted samples before drawing more blocks.
    if checkpoint is not None and Path(checkpoint).exists():
        state = read_json(checkpoint)
        if state["identity"] != identity:
            raise WorkflowError(
                "Bootstrap checkpoint input/policy changed", 2, "identity_mismatch"
            )
        rng.bit_generator.state = state["rng_state"]
    initial_elapsed = state["elapsed_seconds"]
    start = clock()

    def save():
        state["rng_state"] = rng.bit_generator.state
        if checkpoint is not None:
            atomic_json(checkpoint, state)

    if state["profile"] is not None and not state["profile"]["passed"]:
        return {
            "schema_version": 1,
            "status": "not_feasible",
            "completed_replicates": state["next_replicate"],
            "profile": state["profile"],
            "reason": "Measured bootstrap projection exceeds the declared budget.",
            "additional_fits": 0,
        }

    # Resample whole calendar blocks, keeping methods and stations paired.
    for replicate in range(state["next_replicate"], policy["replicates"]):
        indices = draw_calendar_indices(rng, len(daily), policy["block_days"])
        values = bootstrap_estimate(daily, indices)
        for k in estimands:
            state["replicate_values"][k].append(values[k])
        state["date_draw_sha256"].append(
            hashlib.sha256(indices.astype("<i8", copy=False).tobytes()).hexdigest()
        )
        if values["selected_mae_c"] is None:
            state["undefined_reasons"]["zero_scored_rows"] += 1
        elif values["persistence_mae_c"] == 0:
            state["undefined_reasons"]["zero_persistence_mae"] += 1
        state["next_replicate"] = replicate + 1
        if (
            state["next_replicate"] == policy["pilot_replicates"]
            and state["profile"] is None
        ):
            pilot = clock() - start + initial_elapsed
            projected = (
                aggregation_seconds
                + pilot * policy["replicates"] / policy["pilot_replicates"]
            ) * policy["projection_contingency"]
            state["profile"] = {
                "pilot_replicates": policy["pilot_replicates"],
                "pilot_seconds": pilot,
                "aggregation_seconds": aggregation_seconds,
                "projected_seconds": projected,
                "limit_seconds": policy["max_seconds"],
                "contingency": 1.25,
                "formula": "(aggregation_seconds+pilot_seconds*20)*1.25",
                "passed": projected <= policy["max_seconds"],
            }
            state["elapsed_seconds"] = pilot
            save()
            if not state["profile"]["passed"]:
                return {
                    "schema_version": 1,
                    "status": "not_feasible",
                    "completed_replicates": state["next_replicate"],
                    "profile": state["profile"],
                    "reason": "Measured bootstrap projection exceeds the declared budget.",
                    "additional_fits": 0,
                }
        if state["next_replicate"] % 100 == 0:
            state["elapsed_seconds"] = initial_elapsed + clock() - start
            save()
        if stop_after is not None and state["next_replicate"] >= stop_after:
            save()
            return {
                "status": "partial",
                "completed_replicates": state["next_replicate"],
            }

    # Convert completed bootstrap samples into the declared percentile intervals.
    intervals = {}
    valid = {}
    for name in estimands:
        values = [v for v in state["replicate_values"][name] if v is not None]
        valid[name] = len(values)
        if len(values) / policy["replicates"] >= policy["min_valid_fraction"]:
            low, high = quantile_interval(values, policy)
            intervals[name] = {"lower": low, "upper": high, "reason": None}
        else:
            intervals[name] = {
                "lower": None,
                "upper": None,
                "reason": "insufficient_valid_replicates",
            }
    state["elapsed_seconds"] = initial_elapsed + clock() - start
    save()
    return {
        "schema_version": 1,
        "status": "completed",
        "policy": policy,
        "completed_replicates": state["next_replicate"],
        "point_estimates": bootstrap_estimate(daily, np.arange(len(daily))),
        "intervals": intervals,
        "valid_replicates": valid,
        "undefined_reasons": state["undefined_reasons"],
        "replicate_values": state["replicate_values"],
        "date_draw_sha256": state["date_draw_sha256"],
        "profile": state["profile"],
        "elapsed_seconds": state["elapsed_seconds"],
        "additional_fits": 0,
        "interpretation": "Descriptive paired intervals conditional on this frozen model and observed station network.",
        "limitations": [
            "Non-circular blocks underweight calendar endpoints.",
            "Thirty-day blocks do not remove longer dependence or annual seasonality.",
            "Historical climate/coverage change and a five-year sample limit stationarity assumptions.",
            "Intervals do not quantify model-retraining uncertainty, new stations or guaranteed coverage.",
        ],
    }


def compare_reproduction(primary, replay, cfg, primary_metrics, replay_metrics):
    """Compare fixed predictions and the values actually published, never fit time."""
    a = primary.sort_values(["STATION", "target_date"]).reset_index(drop=True)
    b = replay.sort_values(["STATION", "target_date"]).reset_index(drop=True)
    for name in ["STATION", "DATE", "target_date", "target_tmax", "current_tmax"]:
        if not a[name].equals(b[name]):
            raise WorkflowError(
                "Replay keys/observations differ: " + name, 5, "reproduction_mismatch"
            )
    for method in METHODS:
        if not np.allclose(
            a[method + "_prediction"],
            b[method + "_prediction"],
            rtol=cfg["reproduction"]["prediction_rtol"],
            atol=cfg["reproduction"]["prediction_atol"],
        ):
            raise WorkflowError("Replay predictions differ", 5, "reproduction_mismatch")

    def walk(x, y, key=""):
        if isinstance(x, dict):
            if not isinstance(y, dict) or set(x) != set(y):
                raise WorkflowError("Replay metric fields differ")
            for k in x:
                if not k.startswith("sum_"):
                    walk(x[k], y[k], k)
        elif isinstance(x, list):
            if not isinstance(y, list) or len(x) != len(y):
                raise WorkflowError("Replay metric groups differ")
            for p, q in zip(x, y):
                walk(p, q, key)
        elif isinstance(x, float) or (x is None and key.endswith(("_c", "skill"))):
            kind = "fraction" if "skill" in key or "fraction" in key else "error"
            if format_scientific_value(
                x, kind, cfg["reporting"]
            ) != format_scientific_value(y, kind, cfg["reporting"]):
                raise WorkflowError(
                    "Published replay value differs: " + key, 5, "reproduction_mismatch"
                )
        elif x != y:
            raise WorkflowError(
                "Replay metric context differs: " + key, 5, "reproduction_mismatch"
            )

    walk(primary_metrics, replay_metrics)
    return {
        "status": "passed",
        "exact_keys": True,
        "prediction_tolerances": cfg["reproduction"],
        "published_metric_strings_match": True,
    }
