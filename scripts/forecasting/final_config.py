"""Strict final scientific policies with explicit fixture and reporting boundaries."""

import copy
import math
from .artifacts import WorkflowError, canonical, read_json

DEFAULT_CONFIG = {
    "schema_version": 1,
    "feature": "003-final-evaluation",
    "seed": 151,
    "accepted_selection": {
        "experiment_id": "e1c783b12dba5c3f1445eadc7ba8db99d5ea63cf99baa792229f9b7b9b38396a",
        "candidate_id": "expanded_1950",
        "history_identity": "261f6ac486c34cc7a4234a96b17e4c1e4a3bea97eea623f716bb297a057f8df5",
        "source_sha256": "a0b2d8faf12ffc8705436c5f8a590cc46168135d1dcb1a6c9ff951c498f4bead",
        "feature_and_model_policy": "copy_exactly_from_verified_handoff",
        "final_methods": ["persistence", "selected"],
    },
    "split": {
        "training_start": "1950-01-01",
        "training_target_end": "2020-12-30",
        "first_issue_day": "2020-12-31",
        "evaluation_start": "2021-01-01",
        "evaluation_end": "2025-12-31",
        "assignment": "target_date",
        "model_fixed_during_evaluation": True,
    },
    "eligibility": {
        "finite_current_tmax": True,
        "finite_exact_next_day_target": True,
        "drop_for_other_missing_predictors": False,
    },
    "availability": {
        "assumption": "retrospective_after_issue_day_daily_summary_available",
        "publication_availability_verified": False,
    },
    "extremes": {
        "population": "selected_eligible_training_targets",
        "pooling": "equal_station_day_row_weights",
        "quantiles": [0.05, 0.95],
        "method": "linear",
        "cold_operator": "<=",
        "hot_operator": ">=",
        "record_overlap": True,
    },
    "representatives": {
        "stations": 4,
        "coordinates": "eligible_training_station_medians",
        "quadrants": "unweighted_station_coordinate_medians",
        "equal_coordinate_side": "north_or_east",
        "rank": ["descending_recent_training_coverage", "ascending_station_id"],
        "coverage_start": "2016-01-01",
        "coverage_end": "2020-12-30",
        "coverage_denominator": "all_calendar_days_in_declared_interval",
        "fill": "remaining_coordinate_bearing_stations_same_rank",
        "display_start": "2023-01-01",
        "display_end": "2023-12-31",
        "replace_absent_after_test_access": False,
    },
    "large_errors": {
        "count": 10,
        "rank": [
            "descending_selected_absolute_error",
            "ascending_station_id",
            "ascending_target_date",
        ],
    },
    "bootstrap": {
        "method": "paired_non_circular_moving_calendar_blocks",
        "block_days": 30,
        "replicates": 2000,
        "pilot_replicates": 100,
        "generator": "PCG64",
        "seed": 151,
        "estimands": [
            "selected_minus_persistence_mae_c",
            "selected_mae_c",
            "persistence_mae_c",
            "mae_skill",
        ],
        "quantile_probabilities": [0.025, 0.975],
        "quantile_method": "linear",
        "min_valid_fraction": 0.99,
        "include_zero_row_dates": True,
        "all_stations_together": True,
        "additional_fits": 0,
        "max_seconds": 900,
        "projection_contingency": 1.25,
    },
    "reproduction": {
        "independent_replays": 1,
        "rebuild_pipeline": True,
        "linked_exposure_kind": "reproducibility_replay",
        "exact_training_and_scored_keys": True,
        "prediction_rtol": 1e-10,
        "prediction_atol": 1e-08,
        "published_metric_strings_match": True,
        "replace_primary": False,
    },
    "resources": {
        "workers": 1,
        "openmp_threads": 4,
        "blas_threads": 1,
        "batch_rows": 100000,
        "rss_sample_seconds": 0.1,
        "max_tree_rss_bytes": 10737418240,
        "min_available_memory_bytes": 3221225472,
        "min_free_staging_bytes": 10737418240,
        "max_refit_seconds": 5400,
        "max_score_seconds": 5400,
        "max_projected_scientific_seconds": 28800,
        "projection_contingency": 1.25,
        "automatic_sampling": False,
    },
    "reporting": {
        "temperature_and_error_decimals": 6,
        "fraction_decimals": 6,
        "percentage_decimals": 2,
        "counts": "integers",
        "scatter": "full_population_hexbin",
        "hexbin_gridsize": 60,
        "figure_dpi": 300,
        "pdf_visual_review_required": True,
        "generated_outputs_git_tracking_required": False,
    },
    "test_informed_changes": "reject_new_primary_require_separate_exploratory_scope",
}


def validate_final_config(value):
    # Reject unsupported final-test policies and invalid resource limits.
    try:
        c = copy.deepcopy(value)
        fixture = c.pop("fixture", False)
        if type(fixture) is not bool:
            raise ValueError("fixture must be boolean")
        expected = copy.deepcopy(DEFAULT_CONFIG)
        if fixture:
            a = c["accepted_selection"]
            for k in ["experiment_id", "history_identity", "source_sha256"]:
                if (
                    not isinstance(a[k], str)
                    or len(a[k]) != 64
                    or any(x not in "0123456789abcdef" for x in a[k])
                ):
                    raise ValueError("Invalid fixture identity: " + k)
                expected["accepted_selection"][k] = a[k]

            # Validate host budgets separately from fixed scientific policies.
            resources = c["resources"]
            if set(resources) != set(expected["resources"]):
                raise ValueError("Unknown fixture resource field")
            for k, v in resources.items():
                if k == "automatic_sampling":
                    if v is not False:
                        raise ValueError("Automatic sampling prohibited")
                elif type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
                    raise ValueError("Invalid fixture resource: " + k)
            if (
                resources["workers"] != 1
                or type(resources["workers"]) is not int
                or resources["blas_threads"] != 1
                or type(resources["openmp_threads"]) is not int
                or resources["openmp_threads"] > 4
            ):
                raise ValueError("Parallel science prohibited")
            expected["resources"] = resources
        reporting = c["reporting"]
        if set(reporting) != set(expected["reporting"]):
            raise ValueError("Unknown reporting field")
        for k in [
            "temperature_and_error_decimals",
            "fraction_decimals",
            "percentage_decimals",
        ]:
            if type(reporting[k]) is not int or not 0 <= reporting[k] <= 12:
                raise ValueError("Invalid display precision")
            expected["reporting"][k] = reporting[k]
        for k in ["hexbin_gridsize", "figure_dpi"]:
            if type(reporting[k]) is not int or reporting[k] < 1:
                raise ValueError("Invalid figure setting")
            expected["reporting"][k] = reporting[k]
        if canonical(c) != canonical(expected):
            raise ValueError("Unknown or changed final scientific policy")
        return copy.deepcopy(value)
    except (KeyError, TypeError, ValueError, OverflowError) as e:
        raise WorkflowError(str(e), 2, "invalid_final_configuration") from e


def load_final_config(path):
    # Load the configuration and require the supported final-test contract.
    return validate_final_config(read_json(path))


def scientific_policy(cfg):
    # Copy the frozen policy while excluding presentation-only settings.
    return {k: copy.deepcopy(v) for k, v in cfg.items() if k != "reporting"}


def require_real(cfg):
    # Block fixture-only configurations from real-data execution.
    if cfg.get("fixture"):
        raise WorkflowError(
            "Fixture output cannot be accepted as real evidence", 2, "fixture_only"
        )


def worker_resources(cfg, stage):
    # Resolve the resource limits for the requested execution stage.
    r = dict(cfg["resources"])
    r["max_cell_seconds"] = (
        cfg["bootstrap"]["max_seconds"]
        if stage == "bootstrap"
        else r["max_refit_seconds"] if stage == "refit" else r["max_score_seconds"]
    )
    return r
