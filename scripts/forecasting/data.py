"""Bounded station-day preparation with auditable cleaning before features."""

from __future__ import annotations
from collections import Counter, defaultdict
import csv
from datetime import date
import gzip
import json
import math
from pathlib import Path
import sqlite3
import sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from .artifacts import WorkflowError, file_hash, atomic_json

FIELDS = [
    "STATION",
    "NAME",
    "LATITUDE",
    "LONGITUDE",
    "ELEVATION",
    "DATE",
    "TMIN",
    "TMAX",
    "TMIN_ATTRIBUTES",
    "TMAX_ATTRIBUTES",
]
TEMPS = ["TMIN", "TMAX"]


def parse_attributes(raw):
    # Separate NOAA quality flags from the observation-time token.
    raw = raw or ""
    parts = raw.split(",")
    if len(parts) > 4:
        raise WorkflowError("Uninterpretable NOAA attribute layout")

    # Keep quality/source flags separate from the optional daily clock.
    flags = (parts + ["", "", ""])[:3]
    token = parts[3].strip() if len(parts) == 4 else ""

    # Classify missing, end-of-day, valid, and malformed clock tokens.
    if not token:
        kind = "missing"
    elif token == "2400":
        kind = "end_of_day_2400"
    elif (
        len(token) == 4
        and token.isdigit()
        and int(token[:2]) < 24
        and int(token[2:]) < 60
    ):
        kind = "known_clock"
    else:
        kind = "malformed"
    return {
        "raw": raw,
        "measurement": flags[0],
        "quality": flags[1],
        "source": flags[2],
        "time_token": token,
        "time_class": kind,
        "quality_interpretable": len(parts) >= 3,
    }


def clean_observation(raw, cfg):
    # Validate one station-day and mark unusable measurements as missing.
    station = raw["STATION"]
    if not station or any(c in station for c in "\t\r\n"):
        raise WorkflowError("Missing or invalid station identifier")
    try:
        day = date.fromisoformat(raw["DATE"])
        if day.isoformat() != raw["DATE"]:
            raise ValueError("noncanonical date")
    except (ValueError, TypeError) as e:
        raise WorkflowError("Invalid observation date") from e
    if not cfg["source"]["start_date"] <= day.isoformat() <= cfg["source"]["end_date"]:
        raise WorkflowError("Observation outside selected dates")

    # Keep station metadata even when individual temperatures are unusable.
    result = {"STATION": station, "DATE": day.isoformat(), "NAME": raw.get("NAME", "")}
    for name in ["LATITUDE", "LONGITUDE", "ELEVATION"]:
        try:
            number = float(raw.get(name, ""))
        except (ValueError, TypeError):
            number = float("nan")
        result[name] = number if math.isfinite(number) else float("nan")
    bounds = cfg["source"]["bounds"]
    if (
        math.isfinite(result["LATITUDE"])
        and not bounds["south"] <= result["LATITUDE"] <= bounds["north"]
    ):
        raise WorkflowError("Latitude outside selected region")
    if (
        math.isfinite(result["LONGITUDE"])
        and not bounds["west"] <= result["LONGITUDE"] <= bounds["east"]
    ):
        raise WorkflowError("Longitude outside selected region")

    # Apply quality flags and record why each rejected temperature is missing.
    for name in TEMPS:
        attr = parse_attributes(raw.get(name + "_ATTRIBUTES", ""))
        result[name + "_attributes"] = attr
        value = (raw.get(name) or "").strip()
        reason = None
        try:
            number = float(value)
        except (ValueError, TypeError):
            number = float("nan")
            reason = "missing" if not value else "nonnumeric"
        if reason is None and (
            not math.isfinite(number) or abs(number) > np.finfo("float32").max
        ):
            reason = "nonfinite"
        if number == -9999:
            reason = "sentinel"
        if (
            math.isfinite(number)
            and reason is None
            and not attr["quality_interpretable"]
        ):
            raise WorkflowError("Unestablished measurement quality provenance")
        if attr["quality"].strip():
            reason = reason or "quality_flag"
        result[name] = number if reason is None else float("nan")
        result[name + "_reason"] = reason
        result[name + "_raw"] = raw.get(name, "")
        result[name + "_ATTRIBUTES"] = raw.get(name + "_ATTRIBUTES", "")

    # Reject both extrema when the daily minimum exceeds the maximum.
    result["pair_invalidated"] = bool(result["TMIN"] > result["TMAX"])
    if result["pair_invalidated"]:
        for name in TEMPS:
            result[name] = float("nan")
            result[name + "_reason"] = "inconsistent_extrema"
    return result


def station_features(records, target_coverage=None):
    # Build next-day targets and exact-date lags for one station.
    frame = (
        pd.DataFrame(records).sort_values("DATE", kind="stable").reset_index(drop=True)
    )
    frame["DATE"] = pd.to_datetime(frame["DATE"])
    for c in ["TMIN", "TMAX", "LATITUDE", "LONGITUDE", "ELEVATION"]:
        frame[c] = frame[c].astype("float32")
    frame["target_date"] = frame["DATE"] + pd.Timedelta(days=1)

    # Match tomorrow by calendar date; the next row may skip missing days.
    history = frame.set_index("DATE")[TEMPS]
    frame["target_tmax"] = history["TMAX"].reindex(frame["target_date"]).to_numpy()
    if target_coverage is not None:
        categories = np.where(
            frame.target_tmax.notna(),
            "usable_target_rows",
            np.where(
                frame.target_date.isin(history.index),
                "unusable_target_measurement",
                "missing_target_observation",
            ),
        )
        target_coverage.update(
            zip(frame.target_date.dt.strftime("%Y-%m-%d"), categories)
        )

    # Look up each earlier date without shifting across calendar gaps.
    for lag in (1, 2, 3):
        old = history.reindex(frame["DATE"] - pd.Timedelta(days=lag))
        for name in TEMPS:
            frame[f"{name.lower()}_lag_{lag}d"] = old[name].to_numpy()

    # Encode the known target day as a repeating annual cycle.
    phase = 2 * np.pi * (frame["target_date"].dt.dayofyear - 1) / 365.2425
    frame["season_sin"] = np.sin(phase).astype("float32")
    frame["season_cos"] = np.cos(phase).astype("float32")
    columns = [
        "STATION",
        "DATE",
        "LATITUDE",
        "LONGITUDE",
        "ELEVATION",
        "TMIN",
        "TMAX",
        "target_date",
        "target_tmax",
        *[f"{t}_lag_{d}d" for d in (1, 2, 3) for t in ("tmin", "tmax")],
        "season_sin",
        "season_cos",
    ]

    # Retain only examples with an observed usable next-day target.
    return frame.loc[frame.target_tmax.notna(), columns].copy()


class Writer:
    def __init__(self, path):
        # Delay creating the Parquet writer until the first nonempty frame.
        self.path = Path(path)
        self.writer = None

    def write(self, frame):
        # Append a nonempty frame using the first batch's schema.
        if frame.empty:
            return
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.path, table.schema, compression="zstd")
        self.writer.write_table(table)

    def close(self):
        # Close the Parquet file only if a batch opened it.
        if self.writer:
            self.writer.close()


def prepare_data(source, output, cfg, audit_only=False):
    # Stage station-days on disk, then clean and audit one station at a time.
    source = Path(source)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if file_hash(source) != cfg["source"]["expected_sha256"]:
        raise WorkflowError("Source SHA256 differs from declared snapshot")
    auditdir = output / "audit"
    auditdir.mkdir(exist_ok=True)

    # Use disk-backed staging to keep the full source out of RAM.
    dbpath = output / "staging.sqlite"
    db = sqlite3.connect(dbpath)
    db.execute("PRAGMA cache_size=-32768")
    db.execute(
        "CREATE TABLE observations(station TEXT, day TEXT, ordinal INTEGER, record TEXT, PRIMARY KEY(station,day)) WITHOUT ROWID"
    )

    # Track data quality, geographic coverage, and reporting-time evidence.
    counts = Counter()
    raw_nonblank = Counter()
    stations = set()
    ranges = {}
    missing = Counter()
    rejections = Counter()
    target_coverage = Counter()
    coverage = {}
    timegroups = {}
    agreement = Counter()
    timefreq = Counter()
    transitions = Counter()
    last_time = {}
    duplicate_log = (auditdir / "duplicate_exclusions.jsonl").open("w")
    opener = gzip.open if source.suffix == ".gz" else open

    # Ingest raw rows first so duplicate handling uses original field strings.
    try:
        with opener(source, "rt", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not set(FIELDS).issubset(reader.fieldnames or []) or len(
                reader.fieldnames
            ) != len(set(reader.fieldnames)):
                raise WorkflowError(
                    "Missing required source columns/quality attributes"
                )
            for ordinal, raw in enumerate(reader, 1):
                if None in raw or any(v is None for v in raw.values()):
                    raise WorkflowError("Malformed source CSV row")
                # Validate identity/selection before the row can affect global deduplication.
                sid = raw["STATION"]
                day = raw["DATE"]
                if not sid or any(c in sid for c in "\t\r\n"):
                    raise WorkflowError("Invalid station identifier")
                try:
                    if date.fromisoformat(day).isoformat() != day:
                        raise ValueError()
                except ValueError as e:
                    raise WorkflowError("Invalid observation date") from e
                payload = json.dumps(
                    {k: raw[k] for k in FIELDS},
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
                counts["source_rows"] += 1
                for t in TEMPS:
                    raw_nonblank[t] += bool(raw[t].strip())
                try:
                    db.execute(
                        "INSERT INTO observations VALUES(?,?,?,?)",
                        (sid, day, ordinal, payload),
                    )

                # Keep the first row and log every later identical or conflicting duplicate.
                except sqlite3.IntegrityError:
                    first, pos = db.execute(
                        "SELECT record,ordinal FROM observations WHERE station=? AND day=?",
                        (sid, day),
                    ).fetchone()
                    previous = json.loads(first)
                    diff = [k for k in FIELDS if previous[k] != raw[k]]
                    kind = "conflicting" if diff else "identical"
                    counts["duplicate_" + kind + "_rows"] += 1
                    duplicate_log.write(
                        json.dumps(
                            {
                                "station": sid,
                                "date": day,
                                "classification": kind,
                                "retained_row": pos,
                                "discarded_row": ordinal,
                                "source_sha256": cfg["source"]["expected_sha256"],
                                "differing_fields": diff,
                                "retained": previous,
                                "discarded": {k: raw[k] for k in FIELDS},
                            }
                        )
                        + "\n"
                    )
                if ordinal % cfg["preparation"]["chunk_rows"] == 0:
                    db.commit()
                    print(
                        f"Ingested {ordinal:,} source rows", file=sys.stderr, flush=True
                    )
        db.commit()
        duplicate_log.close()
        writer = Writer(output / "forecast_examples.parquet")
        observations_writer = Writer(auditdir / "observations.parquet")

        # Read stations in a stable order and process their dates independently.
        station_list = [
            r[0]
            for r in db.execute(
                "SELECT DISTINCT station FROM observations ORDER BY station"
            )
        ]
        try:
            for index, sid in enumerate(station_list):
                records = []
                sidecars = []
                for day, ordinal, payload in db.execute(
                    "SELECT day,ordinal,record FROM observations WHERE station=? ORDER BY day",
                    (sid,),
                ):
                    raw = json.loads(payload)

                    # Clean retained measurements before features or audit totals use them.
                    r = clean_observation(raw, cfg)
                    records.append(r)
                    stations.add(sid)
                    counts["retained_rows"] += 1
                    year = int(day[:4])
                    group = (sid, year)
                    cov = coverage.setdefault(
                        group,
                        {
                            "STATION": sid,
                            "year": year,
                            "station_days": 0,
                            "valid_tmin": 0,
                            "valid_tmax": 0,
                            "missing_latitude": 0,
                            "missing_longitude": 0,
                            "missing_elevation": 0,
                        },
                    )
                    cov["station_days"] += 1
                    counts["station_days_with_tmin_above_tmax"] += r["pair_invalidated"]
                    counts["pair_invalidated_measurements"] += 2 * r["pair_invalidated"]
                    for name in ["TMIN", "TMAX", "LATITUDE", "LONGITUDE", "ELEVATION"]:
                        value = r[name]
                        if math.isfinite(value):
                            counts["valid_temperature_values"] += int(name in TEMPS)
                            if name in TEMPS:
                                cov["valid_" + name.lower()] += 1
                            if name not in ranges:
                                ranges[name] = {"min": value, "max": value}
                            else:
                                ranges[name] = {
                                    "min": min(ranges[name]["min"], value),
                                    "max": max(ranges[name]["max"], value),
                                }
                        else:
                            missing[name] += 1
                            if name not in TEMPS:
                                cov["missing_" + name.lower()] += 1

                    # Describe daily reporting clocks without treating them as predictors.
                    attrs = []
                    for name in TEMPS:
                        attr = r[name + "_attributes"]
                        attrs.append(attr)
                        tg = timegroups.setdefault(
                            (sid, year, name),
                            {
                                "STATION": sid,
                                "year": year,
                                "element": name,
                                "rows": 0,
                                "known_clock": 0,
                                "end_of_day_2400": 0,
                                "missing": 0,
                                "malformed": 0,
                                "usable_measurements": 0,
                            },
                        )
                        tg["rows"] += 1
                        tg[attr["time_class"]] += 1
                        tg["usable_measurements"] += int(math.isfinite(r[name]))
                        timefreq[(name, attr["time_class"], attr["time_token"])] += 1
                        if r[name + "_reason"]:
                            rejections[(name, r[name + "_reason"])] += 1
                        prev = last_time.get((sid, name))
                        current = (attr["time_class"], attr["time_token"])
                        if prev is not None and prev != current:
                            transitions[(sid, name)] += 1
                        last_time[(sid, name)] = current
                    known = [
                        a["time_class"] in ("known_clock", "end_of_day_2400")
                        for a in attrs
                    ]

                    # Compare the two temperature clocks only when their times are known.
                    label = (
                        (
                            "agree"
                            if attrs[0]["time_token"] == attrs[1]["time_token"]
                            else "differ"
                        )
                        if all(known)
                        else ("one_unknown" if any(known) else "both_unknown")
                    )
                    agreement[label] += 1
                    sidecar = {
                        k: r[k]
                        for k in [
                            "STATION",
                            "DATE",
                            "NAME",
                            "LATITUDE",
                            "LONGITUDE",
                            "ELEVATION",
                            "TMIN",
                            "TMAX",
                            "TMIN_raw",
                            "TMAX_raw",
                            "TMIN_ATTRIBUTES",
                            "TMAX_ATTRIBUTES",
                            "pair_invalidated",
                        ]
                    } | {"source_row": ordinal}
                    for t in TEMPS:
                        attr = r[t + "_attributes"]
                        sidecar[t + "_rejection_reason"] = r[t + "_reason"] or ""
                        for field in [
                            "measurement",
                            "quality",
                            "source",
                            "time_token",
                            "time_class",
                        ]:
                            sidecar[t + "_" + field] = attr[field]
                        sidecar[t + "_hour"] = (
                            attr["time_token"][:2]
                            if attr["time_class"] == "known_clock"
                            else ""
                        )
                        sidecar[t + "_minute"] = (
                            attr["time_token"][2:]
                            if attr["time_class"] == "known_clock"
                            else ""
                        )
                    sidecars.append(sidecar)
                obs = pd.DataFrame(sidecars)
                obs["DATE"] = pd.to_datetime(obs.DATE)
                observations_writer.write(obs)

                # Build model examples only in full preparation mode.
                if not audit_only:
                    examples = station_features(records, target_coverage)
                    writer.write(examples)
                    counts["forecast_examples"] += len(examples)
                    counts["examples_with_persistence_input"] += int(
                        examples["TMAX"].notna().sum()
                    )
                if (index + 1) % 50 == 0:
                    print(
                        f"Prepared {index+1}/{len(station_list)} stations",
                        file=sys.stderr,
                        flush=True,
                    )
        finally:
            writer.close()
            observations_writer.close()
    finally:
        duplicate_log.close()
        db.close()
    if (
        counts["source_rows"]
        != counts["retained_rows"]
        + counts["duplicate_identical_rows"]
        + counts["duplicate_conflicting_rows"]
    ):
        raise WorkflowError("Row count reconciliation failed")
    if not stations:
        raise WorkflowError("No source observations")

    # Save coverage and timing sidecars independently of the model table.
    pd.DataFrame(coverage.values()).to_parquet(
        auditdir / "station_year_coverage.parquet", index=False
    )
    pd.DataFrame(timegroups.values()).to_parquet(
        auditdir / "observation_time_station_year.parquet", index=False
    )
    freq = [
        {"element": k[0], "classification": k[1], "token": k[2], "count": v}
        for k, v in sorted(timefreq.items())
    ]
    atomic_json(auditdir / "time_tokens.json", freq)
    atomic_json(
        auditdir / "reporting_transitions.json",
        [
            {"STATION": s, "element": e, "transitions": v}
            for (s, e), v in sorted(transitions.items())
        ],
    )

    # Aggregate station-year coverage into source-wide annual totals.
    yearly = {}
    for cov in coverage.values():
        y = cov["year"]
        a = yearly.setdefault(
            y,
            {
                "year": y,
                "station_days": 0,
                "stations": 0,
                "valid_tmin": 0,
                "valid_tmax": 0,
            },
        )
        for name in ["station_days", "valid_tmin", "valid_tmax"]:
            a[name] += cov[name]
        a["stations"] += 1

    # Collect cleaning counts, assumptions, and scientific checks in one audit.
    audit = {
        **{
            k: int(counts[k])
            for k in [
                "source_rows",
                "retained_rows",
                "duplicate_identical_rows",
                "duplicate_conflicting_rows",
                "valid_temperature_values",
                "station_days_with_tmin_above_tmax",
                "pair_invalidated_measurements",
                "forecast_examples",
                "examples_with_persistence_input",
            ]
        },
        "stations": len(stations),
        "duplicate_station_dates": counts["duplicate_identical_rows"]
        + counts["duplicate_conflicting_rows"],
        "raw_nonblank_measurements": dict(raw_nonblank),
        "missing_temperature_values": {t: missing[t] for t in TEMPS},
        "location_missingness": {
            t: missing[t] for t in ["LATITUDE", "LONGITUDE", "ELEVATION"]
        },
        "ranges": ranges,
        "rejections": [
            {"element": t, "reason": why, "count": v}
            for (t, why), v in sorted(rejections.items())
        ],
        "annual_coverage": [yearly[y] for y in sorted(yearly)],
        "source_sha256": cfg["source"]["expected_sha256"],
        "source_scope": cfg["source"],
        "retrieval_timestamp_known": False,
        "upstream_rejection_totals_known": False,
        "noaa_urls": [
            "https://www.ncei.noaa.gov/access/services/data/v1",
            "https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily",
        ],
        "timing": {
            "agreement": dict(agreement),
            "clock_categories": {
                k: sum(v for (el, cl, token), v in timefreq.items() if cl == k)
                for k in ["known_clock", "end_of_day_2400", "missing", "malformed"]
            },
            "publication_availability_verified": False,
            "assumption": cfg["availability"]["experiment"],
            "limitation": "Daily clock fields are not publication times; retrospective availability is assumed, not operationally verified.",
        },
        "scientific_checks": {
            "unique_cleaned_keys": True,
            "row_reconciliation": True,
            "exact_station_calendar_features": "defined and fixture-checked",
            "schema_quality_selection": "passed",
        },
        "audit_only": audit_only,
    }
    # Reconcile target exclusions separately from usable forecasting examples.
    if not audit_only:
        daily = {}
        for (day, kind), n in target_coverage.items():
            row = daily.setdefault(
                day,
                {
                    "target_date": day,
                    "candidate_issue_rows": 0,
                    "usable_target_rows": 0,
                    "unusable_target_measurement": 0,
                    "missing_target_observation": 0,
                },
            )
            row[kind] += n
            row["candidate_issue_rows"] += n
        daily_frame = pd.DataFrame([daily[day] for day in sorted(daily)])
        daily_frame["target_date"] = pd.to_datetime(daily_frame.target_date)
        daily_frame.to_parquet(
            auditdir / "target_eligibility_by_date.parquet", index=False
        )
        totals = {
            k: int(daily_frame[k].sum())
            for k in [
                "candidate_issue_rows",
                "usable_target_rows",
                "unusable_target_measurement",
                "missing_target_observation",
            ]
        }
        if (
            totals["candidate_issue_rows"] != audit["retained_rows"]
            or totals["usable_target_rows"] != audit["forecast_examples"]
        ):
            raise WorkflowError("Target eligibility reconciliation failed")
        audit["target_eligibility"] = {
            **totals,
            "scope": "Each retained issue station-day; target date is issue date plus one day, including absent targets and the trailing horizon outside source coverage.",
            "daily_sidecar": "audit/target_eligibility_by_date.parquet",
        }
        if (
            not (output / "forecast_examples.parquet").exists()
            or pq.read_metadata(output / "forecast_examples.parquet").num_rows
            != audit["forecast_examples"]
        ):
            raise WorkflowError("Forecast table count mismatch/no examples")

    # Publish the audit only after table and exclusion counts reconcile.
    atomic_json(output / "audit_report.json", audit)
    dbpath.unlink()  # Only this attempt's owned staging file, after successful output.
    return audit
