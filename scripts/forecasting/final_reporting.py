"""Saved-evidence claims, figures and a visually gated local report; never fits."""

import copy
import re
import shutil
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape
from .artifacts import (
    ROOT,
    WorkflowError,
    atomic_json,
    read_json,
    file_hash,
    hash_object,
)
from .final_statistics import format_scientific_value
from . import final_experiments as ex

UNITS = {
    "context": "descriptor",
    "temperature": "degrees Celsius",
    "error": "degrees Celsius",
    "fraction": "fraction",
    "percentage": "percent",
    "count": "count",
    "duration": "seconds",
    "memory": "bytes",
    "number": "dimensionless",
}


def pointer(document, selector):
    # Resolve a JSON pointer so every displayed claim has a precise source.
    if selector == "":
        return document
    if not selector.startswith("/"):
        raise WorkflowError("Claims require an absolute JSON pointer")
    node = document
    try:
        for part in selector[1:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            node = node[int(part)] if isinstance(node, list) else node[part]
        return node
    except (KeyError, IndexError, ValueError, TypeError) as e:
        raise WorkflowError("Claim selector does not resolve: " + selector) from e


class ClaimRegistry:
    def __init__(self, sources, policy, root):
        # Keep the reporting policy, evidence sources, and claim records together.
        self.sources = {k: Path(v).resolve() for k, v in sources.items()}
        self.policy = policy
        self.root = Path(root).resolve()
        self.records = []

    def resolve(self, name, role, selector, kind, units=None):
        # Check a claim's source, value type, units, and display precision.
        if kind not in UNITS or (units is not None and units != UNITS[kind]):
            raise WorkflowError("Claim units/kind mismatch")
        path = self.sources[role]
        doc = read_json(path)
        value = pointer(doc, selector)
        tokens = selector.split("/")
        method = tokens[tokens.index("methods") + 1] if "methods" in tokens else None
        population = doc.get("key_sha256")
        period = doc.get(
            "period",
            (
                {"start": "2021-01-01", "end": "2025-12-31"}
                if role in ["metrics", "bootstrap", "cases", "extremes"]
                else None
            ),
        )
        for i in range(1, len(tokens)):
            node = pointer(doc, "/".join(tokens[:i]))
            if isinstance(node, dict):
                if "key_sha256" in node:
                    population = node["key_sha256"]
                if "year" in node:
                    period = {
                        "start": str(node["year"]) + "-01-01",
                        "end": str(node["year"]) + "-12-31",
                    }
        if kind == "context" and type(value) not in (str, bool):
            raise WorkflowError("Context bindings cannot bypass numeric formatting")
        precision = (
            None
            if kind in ["count", "context"]
            else self.policy[
                (
                    "percentage_decimals"
                    if kind == "percentage"
                    else (
                        "fraction_decimals"
                        if kind == "fraction"
                        else "temperature_and_error_decimals"
                    )
                )
            ]
        )
        return {
            "name": name,
            "source_role": role,
            "artifact": str(path),
            "artifact_sha256": file_hash(path),
            "selector": selector,
            "population_sha256": population,
            "method": method,
            "period": period,
            "units": UNITS[kind],
            "kind": kind,
            "precision": precision,
            "full_value": value,
            "formatted_value": (
                str(value)
                if kind == "context"
                else format_scientific_value(value, kind, self.policy)
            ),
        }

    def add(self, name, role, selector, kind, units=None):
        # Record one resolved claim for later independent verification.
        if any(r["name"] == name for r in self.records):
            raise WorkflowError("Duplicate claim name")
        record = self.resolve(name, role, selector, kind, units)
        self.records.append(record)
        return record["formatted_value"]

    def verify(self, records=None):
        # Resolve every recorded claim again against the copied evidence.
        for record in self.records if records is None else records:
            expected = self.resolve(
                record["name"],
                record["source_role"],
                record["selector"],
                record["kind"],
            )
            if expected != record:
                raise WorkflowError(
                    "Claim source/context/format changed: " + record["name"],
                    5,
                    "claim_verification",
                )
        return {"status": "passed", "claims": len(self.records)}


def validate_visual_receipt(out, qa, receipt):
    # Require a review receipt bound to this exact PDF and page rendering.
    out = Path(out)
    if (
        not receipt.get("reviewer")
        or receipt.get("pdf_sha256") != qa["pdf_sha256"]
        or file_hash(out / "report.pdf") != qa["pdf_sha256"]
    ):
        raise WorkflowError("Visual review does not bind this PDF", 5, "visual_review")
    expected = [
        {"page": p["page"], "image_sha256": p["sha256"], "status": "passed"}
        for p in qa["pages"]
    ]
    if receipt.get("pages") != expected:
        raise WorkflowError(
            "Every rendered page requires passed visual review", 5, "visual_review"
        )
    for page in qa["pages"]:
        if file_hash(out / page["image"]) != page["sha256"]:
            raise WorkflowError("Reviewed page image changed", 5, "visual_review")
    return {
        "status": "passed",
        "reviewer": receipt["reviewer"],
        "pages_reviewed": len(expected),
    }


def render_qa(out):
    # Render every PDF page and save checksums for the visual-review step.
    out = Path(out)
    qa = out / "qa"
    qa.mkdir()
    tools = {name: shutil.which(name) for name in ["pdfinfo", "pdftotext", "pdftoppm"]}
    if not all(tools.values()):
        raise WorkflowError("Poppler is required for PDF acceptance")
    versions = {
        k: subprocess.run(
            [v, "-v"], capture_output=True, text=True, check=True
        ).stderr.splitlines()[0]
        for k, v in tools.items()
    }
    subprocess.run(
        [tools["pdftotext"], str(out / "report.pdf"), str(qa / "report.txt")],
        check=True,
    )
    text = (qa / "report.txt").read_text()
    for section in [
        "Provenance and preparation",
        "Temporal design",
        "Historical comparisons",
        "Final evaluation",
        "Limitations",
    ]:
        if section not in text:
            raise WorkflowError("PDF section missing: " + section)
    subprocess.run(
        [
            tools["pdftoppm"],
            "-scale-to",
            "1400",
            "-png",
            str(out / "report.pdf"),
            str(qa / "page"),
        ],
        check=True,
        capture_output=True,
    )
    pages = sorted(qa.glob("page-*.png"), key=lambda p: int(p.stem.split("-")[-1]))
    if not pages:
        raise WorkflowError("No rendered PDF pages")
    record = {
        "status": "awaiting_visual_review",
        "pdf_sha256": file_hash(out / "report.pdf"),
        "text_sha256": file_hash(qa / "report.txt"),
        "poppler": versions,
        "pages": [
            {"page": i + 1, "image": str(p.relative_to(out)), "sha256": file_hash(p)}
            for i, p in enumerate(pages)
        ],
    }
    atomic_json(qa / "rendering.json", record)
    return record


def figures(root, out, cfg, registry):
    import matplotlib

    # Generate figures from accepted predictions and descriptive evidence only.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    frame = pd.read_parquet(ex.get_score_attempt(root) / "predictions.parquet")
    metrics = read_json(registry.sources["metrics"])
    cases = read_json(registry.sources["cases"])
    folder = out / "figures"
    folder.mkdir()
    outputs = []

    def save(fig, name, source):
        fig.suptitle(
            "Full final population: "
            + format_scientific_value(metrics["n"], "count", cfg["reporting"])
            + " | targets 2021-2025",
            fontsize=9,
        )
        fig.tight_layout()
        fig.savefig(folder / (name + ".png"), dpi=cfg["reporting"]["figure_dpi"])
        fig.savefig(folder / (name + ".pdf"))
        plt.close(fig)
        atomic_json(
            folder / (name + ".json"),
            {
                "scientific_id": root.name,
                "population_sha256": metrics["key_sha256"],
                "n": metrics["n"],
                "period": cfg["split"],
                "units": "degrees Celsius",
                "methods": ["selected", "persistence"],
                "data": source,
                "predictions_sha256": file_hash(
                    ex.get_score_attempt(root) / "predictions.parquet"
                ),
                "png_sha256": file_hash(folder / (name + ".png")),
                "pdf_sha256": file_hash(folder / (name + ".pdf")),
            },
        )
        outputs.append(name)

    # Compare overall MAE using the accepted paired metrics.
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    values = [
        metrics["overall"]["methods"][m]["mae_c"] for m in ["selected", "persistence"]
    ]
    ax.bar(["Selected", "Persistence"], values, color=["#22658c", "#b1672f"])
    ax.set(
        ylabel="MAE (degrees Celsius)",
        title="Final evaluation: 2021-2025 (historical periods excluded)",
    )
    for i, m in enumerate(["selected", "persistence"]):
        ax.text(
            i,
            values[i],
            registry.add(
                "figure_mae_" + m,
                "metrics",
                "/overall/methods/" + m + "/mae_c",
                "error",
            ),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.margins(y=0.22)
    save(fig, "final-comparison", metrics["overall"])

    # Show every saved prediction through density bins rather than sampling rows.
    fig, ax = plt.subplots(figsize=(7.2, 4))
    mesh = ax.hexbin(
        frame.target_tmax,
        frame.selected_prediction,
        gridsize=cfg["reporting"]["hexbin_gridsize"],
        mincnt=1,
        bins="log",
        cmap="viridis",
    )
    fig.colorbar(mesh, ax=ax, label="Station-day count (log color scale)")
    low = min(frame.target_tmax.min(), frame.selected_prediction.min())
    high = max(frame.target_tmax.max(), frame.selected_prediction.max())
    ax.plot([low, high], [low, high], color="orange", lw=1)
    ax.set(
        xlabel="Observed maximum (degrees Celsius)",
        ylabel="Selected prediction (degrees Celsius)",
        title="All eligible final station-days; no sampling",
    )
    save(
        fig,
        "predicted-observed",
        {
            "source": "accepted paired prediction table",
            "rows": len(frame),
            "sampling": False,
        },
    )
    fig, ax = plt.subplots(figsize=(7.2, 3.5))

    # Compare both methods within the fixed calendar seasons.
    x = np.arange(4)
    for j, m in enumerate(["selected", "persistence"]):
        ax.bar(
            x + (j - 0.5) * 0.34,
            [g["methods"][m]["mae_c"] if g["n"] else 0 for g in metrics["seasons"]],
            0.34,
            label=m,
        )
    for i, g in enumerate(metrics["seasons"]):
        if not g["n"]:
            ax.text(i, 0, "Absent", ha="center")
    ax.set(
        xticks=x,
        xticklabels=["DJF", "MAM", "JJA", "SON"],
        ylabel="MAE (degrees Celsius)",
        title="Final errors by target season (2021-2025)",
    )
    ax.legend()
    save(fig, "seasonal-errors", metrics["seasons"])

    # Plot the training-selected stations on their fixed display calendar.
    series = cases["representative_series"]
    fig, axes = plt.subplots(
        max(1, len(series)), 1, figsize=(7.2, 2.0 * max(1, len(series))), squeeze=False
    )
    if not series:
        axes[0, 0].text(0.5, 0.5, "No pretest coordinate-bearing stations", ha="center")
    for i, (ax, s) in enumerate(zip(axes[:, 0], series)):
        for key, label in [
            ("observed_c", "Observed"),
            ("selected_prediction_c", "Selected"),
            ("persistence_prediction_c", "Persistence"),
        ]:
            ax.plot(
                pd.to_datetime([r["target_date"] for r in s["rows"]]),
                [np.nan if r[key] is None else r[key] for r in s["rows"]],
                label=label,
                lw=0.7,
            )
        import matplotlib.dates as mdates

        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.tick_params(axis="x", labelsize=8)
        ax.set_title(
            s["STATION"]
            + " - "
            + s["status"]
            + "; 2023; plotted n="
            + registry.add(
                "series_n_" + str(i),
                "cases",
                "/representative_series/" + str(i) + "/n",
                "count",
            ),
            fontsize=10,
        )
        ax.set_ylabel("Celsius")
        ax.legend(fontsize=7, ncol=3)
    save(fig, "representative-series", series)
    return outputs


def build_report(root, reports_output, receipt_path=None, config_path=None):
    import pandas as pd
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Image,
        PageBreak,
        Table,
        TableStyle,
        KeepTogether,
    )
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors

    # Assemble a source-bound report and keep visual acceptance as a separate step.
    root = Path(root).resolve()
    freeze, bundle = ex.load_frozen(root)
    cfg = freeze["config"]
    if config_path:
        from .final_config import load_final_config, scientific_policy

        cfg = load_final_config(config_path)
        if scientific_policy(cfg) != scientific_policy(freeze["config"]):
            raise WorkflowError("Report config changes scientific policy")
    out = Path(reports_output).resolve() / root.name
    ex.verify_final(root, cfg)

    # Accept visual review only when the receipt matches this exact rendering.
    if receipt_path:
        ex.validate_manifest(out / "render_completion.json")
        qa = read_json(out / "qa/rendering.json")
        checks = validate_visual_receipt(out, qa, read_json(receipt_path))
        registry_data = read_json(out / "claims.json")

        # Bind every displayed scientific value to its copied JSON source.
        registry = ClaimRegistry(registry_data["sources"], cfg["reporting"], out)
        registry.records = registry_data["claims"]

        # Re-resolve all registered claims before writing final report artifacts.
        registry.verify()
        atomic_json(out / "qa/visual_review.json", read_json(receipt_path))
        files = [
            str(p.relative_to(out))
            for p in out.rglob("*")
            if p.is_file()
            and p.name
            not in ["report_completion.json", "report_completion_verification.json"]
        ]
        ex.publish_checkpoint(
            out,
            "report_completion.json",
            hash_object(
                {
                    "science": root.name,
                    "reporter": read_json(out / "reporting_provenance.json"),
                }
            ),
            files,
            checks,
        )
        return {
            "status": "completed",
            "report_directory": str(out),
            "pages": len(qa["pages"]),
        }
    if out.exists():
        raise WorkflowError(
            "Report builder requires a fresh destination", 2, "occupied_output"
        )
    out.mkdir(parents=True)

    # Copy immutable evidence into the report before creating displayed claims.
    inputs = out / "evidence"
    inputs.mkdir()
    diag = ex.diagnostic_reference(root)
    fit = ex.get_fit_attempt(root, "primary")
    sources = {}
    for name in ["metrics", "context", "extremes", "cases", "bootstrap"]:
        shutil.copyfile(diag / (name + ".json"), inputs / (name + ".json"))
        sources[name] = inputs / (name + ".json")
    for name in [
        "training_population",
        "training_thresholds",
        "representative_stations",
        "fit_metadata",
        "resources",
        "projection",
        "resolved_parameters",
    ]:
        shutil.copyfile(fit / (name + ".json"), inputs / (name + ".json"))
        sources[name] = inputs / (name + ".json")
    for name in ["reproduction", "verification", "final_freeze"]:
        shutil.copyfile(root / (name + ".json"), inputs / (name + ".json"))
        sources[name] = inputs / (name + ".json")

    # Collect stage-specific measurements for both primary and replay runs.
    execution_resources = []
    for kind in ["primary", "reproducibility_replay"]:
        for stage, attempt in [
            ("refit", ex.get_fit_attempt(root, kind)),
            ("score", ex.get_score_attempt(root, kind)),
        ]:
            execution_resources.append(
                {
                    "stage": kind + "_" + stage,
                    "resource": read_json(attempt / "resources.json"),
                    "source_sha256": file_hash(attempt / "resources.json"),
                }
            )
        saved = ex.diagnostic_reference(root, kind)
        reference = read_json(saved / "bootstrap_reference.json")
        attempt = saved / reference["attempt"]
        execution_resources.append(
            {
                "stage": kind + "_bootstrap",
                "resource": read_json(attempt / "resources.json"),
                "source_sha256": file_hash(attempt / "resources.json"),
            }
        )
    atomic_json(
        inputs / "execution_resources.json", {"executions": execution_resources}
    )
    sources["execution_resources"] = inputs / "execution_resources.json"
    paths = ex.execution_paths(root, bundle)
    prep = Path(paths["preparation_manifest"]).parent / "audit_report.json"
    shutil.copyfile(prep, inputs / "source_audit.json")
    sources["source_audit"] = inputs / "source_audit.json"
    # Reconstruct historical comparisons directly from manifest-validated cell evidence.
    # Recover historical comparisons from accepted saved cell metrics.
    history = []
    for phase, run in [
        ("comparison", Path(paths["comparison_run"])),
        ("history", Path(paths["selection_run"])),
    ]:
        for marker in sorted(run.rglob("completion.json")):
            if (
                marker.parent.name.startswith("00")
                and (marker.parent / "metrics.json").exists()
            ):
                try:
                    manifest = ex.validate_manifest(marker)
                    m = read_json(marker.parent / "metrics.json")
                    history.append(
                        {
                            "phase": phase,
                            "cell": str(marker.parent.relative_to(run)),
                            "metrics": m,
                            "fit_metadata": (
                                read_json(marker.parent / "fit_metadata.json")
                                if (marker.parent / "fit_metadata.json").exists()
                                else {}
                            ),
                            "manifest_sha256": file_hash(marker),
                        }
                    )
                except WorkflowError:
                    raise
    from .experiments import aggregate_metrics

    groups = {}
    for cell in history:
        key = (
            cell["phase"]
            + ":"
            + cell["metrics"].get("candidate_id", "unknown")
            + (":confirmation" if "confirmation" in cell["cell"] else ":tuning")
        )
        groups.setdefault(key, []).append(cell["metrics"])
    aggregates = [
        {
            "label": key,
            "metrics": aggregate_metrics(values),
            "cells": len(values),
            "fit_seconds": sum(v.get("fit_seconds", 0) for v in values),
            "dimensions": sorted(
                set(v.get("transformed_feature_count", 0) for v in values)
            ),
        }
        for key, values in sorted(groups.items())
    ]
    atomic_json(
        inputs / "historical.json", {"cells": history, "aggregates": aggregates}
    )
    sources["historical"] = inputs / "historical.json"
    comparison_design = (
        read_json(Path(paths["comparison_run"]) / "experiment.json")["config"]
        if not cfg.get("fixture")
        else {"folds": []}
    )
    history_design = (
        read_json(Path(paths["selection_run"]) / "experiment.json")["config"]
        if not cfg.get("fixture")
        else {"confirmation": {}}
    )
    atomic_json(
        inputs / "historical_design.json",
        {
            "folds": comparison_design["folds"],
            "confirmation": history_design["confirmation"],
        },
    )
    sources["historical_design"] = inputs / "historical_design.json"
    registry = ClaimRegistry(sources, cfg["reporting"], out)
    m = read_json(sources["metrics"])
    audit = read_json(sources["source_audit"])

    def claim(name, role, ptr, kind):
        return registry.add(name, role, ptr, kind)

    blocks = []

    def paragraph(title, text):
        blocks.append(("text", title, text))

    paragraph(
        "Texas daily maximum temperature forecasting",
        "Retrospective next-calendar-day forecasting from NOAA GHCN daily records. "
        + (
            "CONTROLLED FIXTURE: these are not real evaluation results."
            if cfg.get("fixture")
            else "The selected configuration was fixed before final evaluation."
        ),
    )

    # Describe raw measurements separately from eligible modeling examples.
    source_counts = []
    for key in [
        "source_rows",
        "retained_rows",
        "valid_temperature_values",
        "stations",
        "forecast_examples",
        "duplicate_identical_rows",
        "duplicate_conflicting_rows",
        "missing_temperature_values",
        "pair_invalidated_measurements",
    ]:
        if type(audit.get(key)) is int:
            source_counts.append(
                key.replace("_", " ")
                + ": "
                + claim("source_" + key, "source_audit", "/" + key, "count")
            )
    paragraph(
        "Provenance and preparation",
        "Publisher: NOAA Global Historical Climatology Network daily observations; Central/eastern Texas into Louisiana. Source SHA-256: "
        + bundle["source_sha256"]
        + ". "
        + "; ".join(source_counts)
        + ". Exact station-calendar targets and historical features avoid row-shift errors. Identical duplicates collapse; conflicting later duplicate records are discarded by the documented first-record policy. Quality flags, invalid values and inconsistent daily extrema are audited; rejected/missing targets are excluded. Predictors other than current TMAX may remain missing for training-fitted handling. Measurement counts exclude repeated lag-window copies and identifiers.",
    )
    context = read_json(sources["context"])

    # Disclose clock coverage and the retrospective availability assumption.
    clock_counts = []
    for key in context["timing"]["clock_categories"]:
        clock_counts.append(
            key
            + ": "
            + claim(
                "clock_" + key, "context", "/timing/clock_categories/" + key, "count"
            )
        )
    paragraph(
        "Observation-time coverage",
        "Measurement clock categories: "
        + "; ".join(clock_counts)
        + ". Timing sensitivity disposition: "
        + context["timing_sensitivity"]["status"]
        + ". Unknown clocks do not establish daily reporting windows or publication availability.",
    )
    coverage = [
        ["Source period", "Stations", "Station-days", "Valid TMIN", "Valid TMAX"]
    ]
    for i, era in enumerate(context["station_year_coverage"]):
        coverage.append(
            [
                str(era["start"]) + "-" + str(era["end"]),
                *[
                    claim(
                        "coverage" + str(i) + key,
                        "context",
                        "/station_year_coverage/" + str(i) + "/" + key,
                        "count",
                    )
                    for key in ["stations", "station_days", "valid_tmin", "valid_tmax"]
                ],
            ]
        )
    blocks.append(("table", coverage))
    paragraph(
        "Temporal design",
        "Target-date training: "
        + cfg["split"]["training_start"]
        + " through "
        + cfg["split"]["training_target_end"]
        + "; first forecast issue "
        + cfg["split"]["first_issue_day"]
        + "; final targets "
        + cfg["split"]["evaluation_start"]
        + " through "
        + cfg["split"]["evaluation_end"]
        + ". Training rows: "
        + claim("train_n", "training_population", "/n", "count")
        + "; evaluation rows: "
        + claim("final_n", "metrics", "/n", "count")
        + ". Historical tuning used expanding windows with calendar boundaries shared by all stations; confirmation preceded this held-out period. All learned preprocessing and choices use training data. Training targets precede the first validation/test issue day. The model remains fixed during evaluation.",
    )

    # Describe the shared chronological cutoffs used by the experiments.
    fold_descriptions = []
    for i, fold in enumerate(comparison_design["folds"]):
        values = {
            key: claim(
                "fold" + str(i) + key,
                "historical_design",
                "/folds/" + str(i) + "/" + key,
                "context",
            )
            for key in [
                "train_start",
                "train_target_end",
                "first_issue_day",
                "evaluation_start",
                "evaluation_end",
            ]
        }
        fold_descriptions.append(
            "Train "
            + values["train_start"]
            + " to "
            + values["train_target_end"]
            + "; first issue "
            + values["first_issue_day"]
            + "; validate "
            + values["evaluation_start"]
            + " to "
            + values["evaluation_end"]
        )
    if fold_descriptions:
        confirmation = {
            key: claim(
                "confirmation_" + key,
                "historical_design",
                "/confirmation/" + key,
                "context",
            )
            for key in [
                "train_target_end",
                "first_issue_day",
                "evaluation_start",
                "evaluation_end",
            ]
        }
        paragraph(
            "Chronological validation boundaries",
            " | ".join(fold_descriptions)
            + ". Confirmation training ends "
            + confirmation["train_target_end"]
            + "; first issue "
            + confirmation["first_issue_day"]
            + "; evaluation "
            + confirmation["evaluation_start"]
            + " to "
            + confirmation["evaluation_end"]
            + ". These calendar boundaries apply across all stations. Full/recent history ablations retain the same validation keys. Transform fitting and tuning stay inside these training windows.",
        )

    # Record selected estimator settings without introducing another search.
    setting_labels = []
    for key, value in freeze["selected_settings"]["boosting"].items():
        kind = (
            "context"
            if type(value) is bool
            else (
                "count"
                if key in ["max_iter", "max_leaf_nodes", "random_state"]
                else "number"
            )
        )
        setting_labels.append(
            key
            + "="
            + claim(
                "setting_" + key,
                "final_freeze",
                "/selected_settings/boosting/" + key,
                kind,
            )
        )
    bootstrap_labels = []
    for key in [
        "block_days",
        "replicates",
        "pilot_replicates",
        "seed",
        "min_valid_fraction",
        "max_seconds",
    ]:
        kind = (
            "count"
            if key in ["block_days", "replicates", "pilot_replicates", "seed"]
            else "percentage" if key == "min_valid_fraction" else "duration"
        )
        bootstrap_labels.append(
            key
            + "="
            + claim(
                "bootstrap_policy_" + key,
                "final_freeze",
                "/config/bootstrap/" + key,
                kind,
            )
        )
    settings = freeze["selected_settings"]
    paragraph(
        "Features and selected model",
        "Selected candidate: "
        + cfg["accepted_selection"]["candidate_id"]
        + ". Raw predictors: "
        + ", ".join(settings["features"])
        + ". Gradient boosting settings: "
        + ", ".join(setting_labels)
        + ". Fresh pretest fit; no early stopping or warm start. Missing/empty-column handling is fitted on training data; calendar seasonality and latitude/longitude/elevation pass through the expanded representation. Ordered definitions remain bound to the accepted history manifest.",
    )
    paragraph(
        "Historical comparisons",
        "Compact ridge and gradient boosting comparisons preceded expanded history experiments. Selection/PCA were trained inside chronological folds; seasonal/location predictors pass through separately. Historical periods are separate from final scores. Compact ridge was an unsuccessful alternative to boosting. Feature selection retained all input dimensions and did not provide a selected improvement; PCA did not justify replacing the expanded unreduced model. The complete manifest-validated historical cell evidence is retained in evidence/historical.json; no new candidate was tried on final outcomes.",
    )
    if aggregates:
        historical_rows = [
            [
                "Historical candidate / period",
                "n",
                "MAE (C)",
                "Fit seconds",
                "Dimensions",
            ]
        ]
        for i, item in enumerate(aggregates):
            prefix = "/aggregates/" + str(i)
            historical_rows.append(
                [
                    item["label"],
                    claim(
                        "hist_n" + str(i), "historical", prefix + "/metrics/n", "count"
                    ),
                    claim(
                        "hist_mae" + str(i),
                        "historical",
                        prefix + "/metrics/mae_c",
                        "error",
                    ),
                    claim(
                        "hist_sec" + str(i),
                        "historical",
                        prefix + "/fit_seconds",
                        "duration",
                    ),
                    ", ".join(
                        claim(
                            "hist_dim" + str(i) + "_" + str(j),
                            "historical",
                            prefix + "/dimensions/" + str(j),
                            "count",
                        )
                        for j in range(len(item["dimensions"]))
                    ),
                ]
            )
        blocks.append(("table", historical_rows))

    # Display both methods using the same final scored population.
    for method in ["selected", "persistence"]:
        text = (
            method
            + ": "
            + ", ".join(
                key
                + " "
                + claim(
                    "final_" + method + "_" + key,
                    "metrics",
                    "/overall/methods/" + method + "/" + key,
                    "fraction" if key == "mae_skill" else "error",
                )
                for key in ["mae_c", "rmse_c", "bias_c", "mae_skill"]
            )
        )
        paragraph(
            "Final evaluation - " + method,
            text
            + ". Bias is prediction minus observation; skill is one minus model MAE divided by persistence MAE. Both methods use identical station-day keys.",
        )
    rows = [["Group", "n", "Selected MAE (C)", "Persistence MAE (C)", "Selected skill"]]
    for category in ["years", "seasons"]:
        for i, g in enumerate(m[category]):
            label = str(g.get("year", g.get("season")))
            prefix = "/" + category + "/" + str(i)
            rows.append(
                [
                    label,
                    claim(category + label + "n", "metrics", prefix + "/n", "count"),
                    claim(
                        category + label + "s",
                        "metrics",
                        prefix + "/methods/selected/mae_c",
                        "error",
                    ),
                    claim(
                        category + label + "p",
                        "metrics",
                        prefix + "/methods/persistence/mae_c",
                        "error",
                    ),
                    claim(
                        category + label + "k",
                        "metrics",
                        prefix + "/methods/selected/mae_skill",
                        "fraction",
                    ),
                ]
            )
    blocks.append(("table", rows))
    paragraph(
        "Station and extreme diagnostics",
        "Observation-weighted pooled errors differ from the equal-station average. Selected mean station MAE: "
        + claim("station_mae", "metrics", "/mean_station_mae_c/selected", "error")
        + " C; persistence mean station MAE: "
        + claim(
            "station_baseline_mae",
            "metrics",
            "/mean_station_mae_c/persistence",
            "error",
        )
        + " C. Full observed and absent station results are in metrics.json; absent groups retain zero counts and null errors with reasons. Training pooled cold threshold: "
        + claim("q05", "training_thresholds", "/q05_c", "temperature")
        + " C; hot threshold: "
        + claim("q95", "training_thresholds", "/q95_c", "temperature")
        + " C. Quantile levels: "
        + claim("cold_quantile", "training_thresholds", "/quantiles/0", "percentage")
        + " and "
        + claim("hot_quantile", "training_thresholds", "/quantiles/1", "percentage")
        + " using "
        + claim("threshold_method", "training_thresholds", "/method", "context")
        + " interpolation. Cold uses <= and hot >=; overlap count "
        + claim("tail_overlap", "extremes", "/intersection_rows", "count")
        + " is retained, not forced into a partition.",
    )

    # Keep extreme-temperature weaknesses visible alongside aggregate improvement.
    for tail in ["cold", "hot"]:
        paragraph(
            tail.capitalize() + " targets",
            "Count "
            + claim(tail + "n", "extremes", "/" + tail + "/n", "count")
            + "; selected MAE "
            + claim(
                tail + "mae",
                "extremes",
                "/" + tail + "/methods/selected/mae_c",
                "error",
            )
            + " C; persistence MAE "
            + claim(
                tail + "base",
                "extremes",
                "/" + tail + "/methods/persistence/mae_c",
                "error",
            )
            + " C; selected skill "
            + claim(
                tail + "skill",
                "extremes",
                "/" + tail + "/methods/selected/mae_skill",
                "fraction",
            )
            + ". Negative skill means persistence has lower MAE for this subset. Regional absolute thresholds do not define locally unusual weather for every station.",
        )

    # Describe paired uncertainty and its feasibility or completion status.
    bootstrap = read_json(sources["bootstrap"])
    uncertainty = "Disposition: " + bootstrap["status"] + ". "
    if bootstrap["status"] == "completed":
        for key in cfg["bootstrap"]["estimands"]:
            uncertainty += (
                key
                + ": ["
                + claim(
                    key + "lo",
                    "bootstrap",
                    "/intervals/" + key + "/lower",
                    "fraction" if key == "mae_skill" else "error",
                )
                + ", "
                + claim(
                    key + "hi",
                    "bootstrap",
                    "/intervals/" + key + "/upper",
                    "fraction" if key == "mae_skill" else "error",
                )
                + "]; "
            )
    uncertainty += (
        "Percentile probability levels "
        + claim(
            "interval_lower_probability",
            "final_freeze",
            "/config/bootstrap/quantile_probabilities/0",
            "percentage",
        )
        + " and "
        + claim(
            "interval_upper_probability",
            "final_freeze",
            "/config/bootstrap/quantile_probabilities/1",
            "percentage",
        )
        + "; interpolation "
        + claim(
            "interval_method",
            "final_freeze",
            "/config/bootstrap/quantile_method",
            "context",
        )
        + "; generator "
        + claim(
            "interval_generator",
            "final_freeze",
            "/config/bootstrap/generator",
            "context",
        )
        + ". MAE intervals use degrees Celsius and skill uses fractions. "
    )
    paragraph(
        "Paired uncertainty",
        uncertainty
        + "Non-circular date blocks carry all stations and both methods together; zero-row dates remain in the full calendar. Policy: "
        + ", ".join(bootstrap_labels)
        + ". Conditional on this fixed fitted model and observed station network; not model-selection, climate or spatial-generalization uncertainty.",
    )
    paragraph(
        "Resources and reproduction",
        "Measured primary refit elapsed seconds: "
        + claim("fit_seconds", "resources", "/elapsed_seconds", "duration")
        + "; sampled owned-worker tree peak bytes: "
        + claim("peak_memory", "resources", "/sampled_peak_rss_bytes", "memory")
        + ". Primary-plus-replay projection seconds: "
        + claim("projection", "projection", "/projected_seconds", "duration")
        + ". One independent clean pretest refit reproduced the primary predictions and published statistics at the declared tolerances. Primary evidence is retained. Complete score/bootstrap resources, all attempts and journal links remain in the scientific run and diagnostic checkpoints. Saved report rendering adds no model fits or exposures.",
    )

    # Report measured costs with their original stage and RSS definitions.
    resource_rows = [
        [
            "Measured owned-worker execution",
            "Elapsed seconds",
            "Sampled tree peak bytes",
        ]
    ]
    for i, item in enumerate(execution_resources):
        resource_rows.append(
            [
                item["stage"],
                claim(
                    "elapsed_" + str(i),
                    "execution_resources",
                    "/executions/" + str(i) + "/resource/elapsed_seconds",
                    "duration",
                ),
                claim(
                    "rss_" + str(i),
                    "execution_resources",
                    "/executions/" + str(i) + "/resource/sampled_peak_rss_bytes",
                    "memory",
                ),
            ]
        )
    blocks.append(("table", resource_rows))
    paragraph(
        "Limitations",
        "This is a retrospective daily-summary experiment assuming the issue-day summary is already available. Operational publication availability is not verified. Observation-time coverage and agreement were inspected; unknown clocks and changing daily reporting windows prevent an operational claim or an invented hour-of-day feature. Source context retains quantified timing feasibility and station-year coverage. Historical climate, instrumentation, missingness and station-network changes may shift distributions; pooled results weight denser station-days. Neighboring stations share weather, so these scores do not demonstrate performance at unseen locations. Autocorrelation may exceed the chosen bootstrap block. The worst errors are diagnostic extremes, not typical gains. Pretest representatives remain fixed even when absent in the display period.",
    )

    # Generate figures only after their claims and evidence sources are bound.
    names = figures(root, out, cfg, registry)
    for name in names:
        blocks.append(("figure", name))
    cases = read_json(sources["cases"])
    paragraph(
        "Largest errors",
        "Deterministic largest selected absolute errors, with ties broken by station and target date. Full issue-feature missingness and both methods are saved in cases.json. These cases describe failures rather than a representative sample.",
    )
    worst = cases["worst_errors"]
    if worst:
        table = [
            ["Station", "Target date", "Observed C", "Selected C", "Persistence C"]
        ]
        for i, row in enumerate(worst):
            table.append(
                [
                    row["STATION"],
                    row["target_date"],
                    *[
                        claim(
                            "case" + str(i) + k,
                            "cases",
                            "/worst_errors/" + str(i) + "/" + k,
                            "temperature",
                        )
                        for k in [
                            "observed_c",
                            "selected_prediction_c",
                            "persistence_prediction_c",
                        ]
                    ],
                ]
            )
        blocks.append(("table", table))
    registry.verify()
    atomic_json(
        out / "claims.json",
        {
            "sources": {k: str(v) for k, v in sources.items()},
            "claims": registry.records,
            "verification": registry.verify(),
        },
    )
    provenance = {
        "scientific_id": root.name,
        "original_refit_provenance": freeze["scientific_provenance"],
        "reporter": ex.reporter_provenance(cfg),
        "diagnostics_directory": str(diag),
        "fits_added": 0,
        "exposures_added": 0,
    }
    atomic_json(out / "reporting_provenance.json", provenance)

    # Build the human-readable PDF and Markdown from the same report blocks.
    styles = getSampleStyleSheet()
    styles["BodyText"].fontSize = 9
    styles["BodyText"].leading = 13
    styles["BodyText"].spaceAfter = 9
    story = []
    markdown = []
    for block in blocks:
        if block[0] == "text":
            _, title, text = block
            story.append(
                KeepTogether(
                    [
                        Paragraph(escape(title), styles["Heading2"]),
                        Paragraph(escape(text), styles["BodyText"]),
                    ]
                )
            )
            markdown.extend(["## " + title, "", text, ""])
        elif block[0] == "table":
            table_style = styles["BodyText"].clone(
                "TableText", fontSize=8, leading=10, spaceAfter=0
            )
            table = Table(
                [
                    [Paragraph(escape(str(c)), table_style) for c in row]
                    for row in block[1]
                ],
                colWidths=[520 / len(block[1][0])] * len(block[1][0]),
                repeatRows=1,
                hAlign="LEFT",
            )
            table.setStyle(
                TableStyle(
                    [
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 8),
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5eff5")),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                        ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                    ]
                )
            )
            story.extend([table, Spacer(1, 12)])
            markdown.extend([" | ".join(map(str, row)) for row in block[1]])
        else:
            name = block[1]
            story.append(PageBreak())
            story.append(Paragraph(name.replace("-", " ").title(), styles["Heading2"]))
            from PIL import Image as PILImage

            with PILImage.open(out / "figures" / (name + ".png")) as image:
                w, h = image.size
            width = min(480, 480 * 650 / h * w / 480) if h / w > 1.4 else 480
            height = width * h / w
            if height > 650:
                width *= 650 / height
                height = 650
            story.append(
                Image(
                    str(out / "figures" / (name + ".png")), width=width, height=height
                )
            )
            markdown.extend(["", f"![{name}](figures/{name}.png)", ""])

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.drawString(
            45,
            28,
            "NOAA daily retrospective evaluation | "
            + ("Fixture" if cfg.get("fixture") else "Final report"),
        )
        canvas.drawRightString(565, 28, str(doc.page))

    SimpleDocTemplate(
        str(out / "report.pdf"),
        pagesize=(612, 792),
        leftMargin=46,
        rightMargin=46,
        topMargin=40,
        bottomMargin=45,
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    (out / "report.md").write_text("\n".join(markdown))

    # Render all pages and leave visual acceptance to a bound review receipt.
    qa = render_qa(out)
    ex.publish_manifest(
        out,
        "render_completion.json",
        hash_object(provenance),
        [str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()],
    )
    return {
        "status": "awaiting_visual_review",
        "report_directory": str(out),
        "pages": len(qa["pages"]),
    }
