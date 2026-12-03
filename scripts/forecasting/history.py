"""Manifest-bound feature002 source resolution and chronological history."""

from pathlib import Path
from .artifacts import validate_manifest, read_json, WorkflowError, file_hash


def resolve_parent(manifest_path, reference_run, cfg):
    # Bind history construction to the accepted preparation and baseline evidence.
    manifest_path = Path(manifest_path).resolve()
    root = manifest_path.parent
    m = validate_manifest(manifest_path)
    reference = Path(reference_run).resolve()
    if m.get("audit_only") or m.get("source_sha256") != cfg["parent_source_sha256"]:
        raise WorkflowError("Wrong parent source or audit-only checkpoint")
    names = [
        "audit/observations.parquet",
        "forecast_examples.parquet",
        "audit_report.json",
        "audit/target_eligibility_by_date.parquet",
    ]
    if not set(names) <= set(m["artifacts"]):
        raise WorkflowError("Parent missing required history/audit artifacts")

    # Require a completed baseline whose prepared input matches this source.
    validate_manifest(reference / "completion.json")
    e = read_json(reference / "experiment.json")
    validate_manifest(reference / "population/completion.json", e["identity"])
    if (
        e["preparation_identity"] != m["identity"]
        or e["prepared_sha256"] != m["artifacts"]["forecast_examples.parquet"]
    ):
        raise WorkflowError("Reference and parent disagree")
    audit = read_json(root / "audit_report.json")
    if (
        audit["scientific_checks"]["schema_quality_selection"] != "passed"
        or audit["source_scope"]["units"] != "degrees Celsius"
    ):
        raise WorkflowError("Unestablished parent quality/units")
    return {
        "manifest": m,
        "reference": e,
        "paths": {n: root / n for n in names},
        "reference_run": reference,
        "audit": audit,
    }


def history_features(frame):
    import numpy as np
    import pandas as pd
    from .data import station_features
    from .history_config import EXPANDED

    # Build longer temperature history using calendar dates within one station.
    frame = frame.copy()
    frame["DATE"] = pd.to_datetime(frame.DATE)
    if frame.STATION.nunique() != 1 or frame.DATE.duplicated().any():
        raise WorkflowError(
            "History must contain exactly one station with unique dates"
        )
    frame = frame.sort_values("DATE").reset_index(drop=True)
    for t in ["TMIN", "TMAX", "LATITUDE", "LONGITUDE", "ELEVATION"]:
        frame[t] = frame[t].astype("float32")

    # Reuse compact features so the expanded representation preserves their values.
    base = station_features(frame.to_dict("records")).set_index("DATE")
    source = frame.set_index("DATE")
    dates = base.index
    values = {}
    for t in ["TMIN", "TMAX"]:
        values[t] = source[t].reindex(dates).to_numpy()

    # Resolve every lag by its exact date within this station.
    for lag in range(1, 31):
        for t in ["TMIN", "TMAX"]:
            values[f"{t.lower()}_lag_{lag}d"] = (
                source[t].reindex(dates - pd.Timedelta(days=lag)).to_numpy()
            )

    # Compute backward-looking calendar windows with the declared minimum coverage.
    for w, min_count in [(7, 6), (14, 12), (30, 24)]:
        for t in ["TMIN", "TMAX"]:
            roll = source[t].rolling(f"{w}D", min_periods=min_count)
            values[f"{t.lower()}_rolling_{w}d_mean"] = (
                roll.mean().reindex(dates).to_numpy()
            )
            values[f"{t.lower()}_rolling_{w}d_std"] = (
                roll.std(ddof=0).reindex(dates).to_numpy()
            )
            values[f"{t.lower()}_rolling_{w}d_count"] = (
                source[t]
                .rolling(f"{w}D", min_periods=0)
                .count()
                .reindex(dates)
                .to_numpy()
            )

    # Describe within-day range and one-day changes separately from rolling history.
    values["temperature_range"] = values["TMAX"] - values["TMIN"]
    for t in ["tmin", "tmax"]:
        values[f"{t}_change_1d"] = values[t.upper()] - values[f"{t}_lag_1d"]

    # Pass through known season and location features without learning summaries.
    for t in ["season_sin", "season_cos", "LATITUDE", "LONGITUDE", "ELEVATION"]:
        values[t] = base[t].to_numpy()

    # Write predictors in the declared schema order using float32 storage.
    result = pd.DataFrame({c: np.asarray(values[c], dtype="float32") for c in EXPANDED})
    result.insert(0, "target_tmax", base.target_tmax.to_numpy())
    result.insert(0, "target_date", base.target_date.to_numpy())
    result.insert(0, "DATE", dates)
    result.insert(0, "STATION", base.STATION.to_numpy())
    if (
        not np.isfinite(result.target_tmax).all()
        or np.isinf(result[EXPANDED].to_numpy()).any()
    ):
        raise WorkflowError("Invalid history numeric values")
    return result


def build_history(parent_manifest, reference_run, cfg, output):
    import shutil
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from .data import Writer
    from .history_config import EXPANDED, COMPACT, TEMPERATURE, COVERAGE, CONTEXT
    from .artifacts import atomic_json

    # Write station-wise history features and preserve the parent audit sidecars.
    inputs = resolve_parent(parent_manifest, reference_run, cfg)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    observations = inputs["paths"]["audit/observations.parquet"]
    examples = inputs["paths"]["forecast_examples.parquet"]
    stations = (
        pq.read_table(observations, columns=["STATION"]).column(0).unique().to_pylist()
    )

    # Stream one station at a time to bound feature-construction memory.
    writer = Writer(out / "history_examples.parquet")
    rows = 0
    missing = {c: 0 for c in EXPANDED}
    try:
        for index, sid in enumerate(sorted(stations)):
            frame = pd.read_parquet(
                observations,
                columns=[
                    "STATION",
                    "DATE",
                    "TMIN",
                    "TMAX",
                    "LATITUDE",
                    "LONGITUDE",
                    "ELEVATION",
                ],
                filters=[("STATION", "==", sid)],
            )
            got = history_features(frame)
            expected = (
                pd.read_parquet(
                    examples,
                    columns=["STATION", "DATE", "target_date", "target_tmax", *COMPACT],
                    filters=[("STATION", "==", sid)],
                )
                .sort_values("DATE")
                .reset_index(drop=True)
            )

            # Require expanded history to preserve the parent compact values exactly.
            pd.testing.assert_frame_equal(
                got[["STATION", "DATE", "target_date", "target_tmax", *COMPACT]],
                expected,
                check_dtype=False,
                check_exact=True,
            )
            writer.write(got)
            rows += len(got)
            for c in EXPANDED:
                missing[c] += int(got[c].isna().sum())
            if (index + 1) % 50 == 0:
                print(
                    f"History prepared {index+1}/{len(stations)} stations",
                    file=__import__("sys").stderr,
                    flush=True,
                )
    finally:
        writer.close()

    # Reconcile output target counts before publishing feature metadata.
    if rows != inputs["audit"]["forecast_examples"]:
        raise WorkflowError("History target count differs from parent")
    shutil.copyfile(
        inputs["paths"]["audit/target_eligibility_by_date.parquet"],
        out / "target_eligibility_by_date.parquet",
    )
    atomic_json(
        out / "feature_schema.json",
        {
            "schema_version": 1,
            "columns": EXPANDED,
            "temperature": TEMPERATURE,
            "coverage": COVERAGE,
            "context": CONTEXT,
            "definitions": cfg["history"],
        },
    )
    atomic_json(
        out / "feature_audit.json",
        {
            "schema_version": 1,
            "rows": rows,
            "stations": len(stations),
            "missingness": missing,
            "parent_compact_values_exact": True,
            "availability": "retrospective_after_issue_day_summary_available",
            "publication_availability_verified": False,
            "timing": inputs["audit"]["timing"],
        },
    )

    # Copy descriptive coverage and timing evidence from the accepted parent.
    for name in [
        "station_year_coverage.parquet",
        "observation_time_station_year.parquet",
        "time_tokens.json",
        "reporting_transitions.json",
    ]:
        rel = "audit/" + name
        if rel not in inputs["manifest"]["artifacts"]:
            raise WorkflowError("Missing context audit: " + rel)
        shutil.copyfile(
            inputs["paths"]["audit/observations.parquet"].parent / name, out / name
        )
    # Daily clocks and availability documentation remain descriptive sidecars;
    # they never enter predictors or fitted statistics.
    clock_writer = Writer(out / "timing_observations.parquet")
    try:
        for batch in pq.ParquetFile(observations).iter_batches(
            batch_size=100000,
            columns=["STATION", "DATE", "TMIN_time_token", "TMAX_time_token"],
        ):
            clock_writer.write(batch.to_pandas())
    finally:
        clock_writer.close()
    assessment_rel = "audit/reporting_availability.json"
    if assessment_rel in inputs["manifest"]["artifacts"]:
        shutil.copyfile(
            Path(parent_manifest).resolve().parent / assessment_rel,
            out / "reporting_availability.json",
        )
    else:
        atomic_json(
            out / "reporting_availability.json",
            {
                "schema_version": 1,
                "status": "unestablished",
                "basis": "Source audit does not establish reporting-window or publication availability.",
                "station_years": [],
            },
        )
    atomic_json(
        out / "parent_provenance.json",
        {
            "preparation_identity": inputs["manifest"]["identity"],
            "source_sha256": inputs["manifest"]["source_sha256"],
            "reference_identity": inputs["reference"]["identity"],
            "parent_artifacts": inputs["manifest"]["artifacts"],
        },
    )
    return rows
