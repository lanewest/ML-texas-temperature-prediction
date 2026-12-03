"""Strict feature002 schema; feature001 validators remain unchanged."""

import copy, math
from .artifacts import read_json, canonical, WorkflowError, re_full_sha, FEATURES

# Keep the approved history experiment explicit, including resource limits.
DEFAULT_CONFIG = {
    "schema_version": 1,
    "feature": "002-historical-experiments",
    "seed": 151,
    "parent_source_sha256": "a0b2d8faf12ffc8705436c5f8a590cc46168135d1dcb1a6c9ff951c498f4bead",
    "history": {
        "lags": [
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            24,
            25,
            26,
            27,
            28,
            29,
            30,
        ],
        "windows": [7, 14, 30],
        "min_counts": [6, 12, 24],
        "std_ddof": 0,
        "window_end": "issue_day_inclusive",
        "temperature_value_columns": 77,
        "coverage_columns": 6,
        "context_columns": 5,
        "expanded_columns": 88,
    },
    "selector": {
        "method": "unsupervised_greedy_absolute_pearson",
        "threshold": 0.98,
        "order": "feature_schema",
        "drop_empty_constant": True,
        "fit_uses_target": False,
    },
    "pca": {
        "variance": [0.9, 0.95],
        "solver": "covariance_eigh",
        "whiten": False,
        "fit_dtype": "float64",
        "temperature_columns_only": True,
        "numerical_acceptance": {
            "eigenvalue_atol": 1e-12,
            "eigenvalue_scale_rtol": 1e-10,
            "reference_rtol": 1e-08,
            "reference_atol": 1e-10,
            "negative_within_tolerance": "zero",
            "negative_beyond_tolerance": "fail",
            "raw_spectrum_before_clipping": True,
            "revision_before_real_validation_scores": True,
        },
    },
    "representations": ["compact", "expanded", "selected", "pca90", "pca95"],
    "training_starts": ["1950-01-01", "1980-01-01"],
    "boosting": {
        "learning_rate": 0.1,
        "max_iter": 150,
        "max_leaf_nodes": 31,
        "l2_regularization": 1,
        "early_stopping": False,
        "warm_start": False,
        "random_state": 151,
    },
    "empty_passthrough_policy": "training_empty_columns_to_zero",
    "selection": {
        "criterion": "pooled_unrounded_mae",
        "tolerance": 0,
        "ties": ["fit_seconds", "candidate_id"],
    },
    "confirmation": {
        "train_target_end": "2015-12-30",
        "first_issue_day": "2015-12-31",
        "evaluation_start": "2016-01-01",
        "evaluation_end": "2020-12-31",
        "exposure_reservation_before_target_access": True,
        "final_test_access": False,
        "exposure_states": [
            "reserved",
            "population_bound",
            "running",
            "completed",
            "failed",
            "interrupted",
            "possibly_exposed",
        ],
        "reserved_population_status": "pending",
        "reserved_population_hash": None,
        "population_bound_before_scoring": True,
    },
    "timing_subset": {
        "min_stations": 30,
        "min_primary_key_fraction_each_fold": 0.8,
        "requires_interpretable_agreeing_clocks_and_established_availability": True,
        "additional_fits": 0,
        "evaluation": "restricted_saved_primary_predictions",
    },
    "resources": {
        "workers": 1,
        "openmp_threads": 4,
        "blas_threads": 1,
        "rss_sample_seconds": 0.1,
        "max_tree_rss_bytes": 10737418240,
        "min_available_memory_bytes": 3221225472,
        "min_free_staging_bytes": 10737418240,
        "max_cell_seconds": 5400,
        "max_projected_budget_seconds": 28800,
        "projection_contingency": 1.25,
        "automatic_sampling": False,
    },
    "pilot": {
        "full_history_fold1": [
            "compact",
            "expanded",
            "selected",
            "pca90",
            "pca95",
            "persistence",
        ],
        "full_history_fold3": ["expanded", "pca95", "persistence"],
    },
    "outputs": {"reports_git_tracking_required": False},
    "tuning_folds": [
        {
            "id": "fold1",
            "train_start": "1950-01-01",
            "train_target_end": "1999-12-30",
            "first_issue_day": "1999-12-31",
            "evaluation_start": "2000-01-01",
            "evaluation_end": "2004-12-31",
        },
        {
            "id": "fold2",
            "train_start": "1950-01-01",
            "train_target_end": "2004-12-30",
            "first_issue_day": "2004-12-31",
            "evaluation_start": "2005-01-01",
            "evaluation_end": "2009-12-31",
        },
        {
            "id": "fold3",
            "train_start": "1950-01-01",
            "train_target_end": "2009-12-30",
            "first_issue_day": "2009-12-31",
            "evaluation_start": "2010-01-01",
            "evaluation_end": "2015-12-31",
        },
    ],
}
# Order the 77 temperature features before coverage and location context.
TEMPERATURE = [
    "TMIN",
    "TMAX",
    *[f"{t}_lag_{d}d" for d in range(1, 31) for t in ("tmin", "tmax")],
    *[
        f"{t}_rolling_{w}d_{stat}"
        for w in (7, 14, 30)
        for t in ("tmin", "tmax")
        for stat in ("mean", "std")
    ],
    "temperature_range",
    "tmin_change_1d",
    "tmax_change_1d",
]
COVERAGE = [f"{t}_rolling_{w}d_count" for w in (7, 14, 30) for t in ("tmin", "tmax")]
CONTEXT = ["season_sin", "season_cos", "LATITUDE", "LONGITUDE", "ELEVATION"]
EXPANDED = TEMPERATURE + COVERAGE + CONTEXT
COMPACT = FEATURES.copy()


def load_history_config(path):
    # Allow only the declared history experiment and supported resource settings.
    c = read_json(path)
    try:
        default = copy.deepcopy(DEFAULT_CONFIG)
        if not re_full_sha(c["parent_source_sha256"]):
            raise ValueError("Invalid source hash")
        default["parent_source_sha256"] = c["parent_source_sha256"]
        r = c["resources"]
        if set(r) != set(default["resources"]):
            raise ValueError("Unknown resource policy")
        for k, v in r.items():
            if k == "automatic_sampling":
                if v is not False:
                    raise ValueError("Automatic sampling forbidden")
            elif type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
                raise ValueError("Invalid resource limit")
        if (
            type(r["workers"]) is not int
            or r["workers"] != 1
            or type(r["openmp_threads"]) is not int
            or r["openmp_threads"] > 4
            or type(r["blas_threads"]) is not int
            or r["blas_threads"] != 1
        ):
            raise ValueError("Unsupported concurrency")
        if r["projection_contingency"] != 1.25:
            raise ValueError("Unsupported contingency")
        default["resources"] = r
        if canonical(c) != canonical(default):
            raise ValueError(
                "Unsupported feature002 policy or undeclared budget change"
            )
    except (KeyError, TypeError, ValueError) as e:
        raise WorkflowError(str(e), 2, "invalid_configuration") from e
    return c
