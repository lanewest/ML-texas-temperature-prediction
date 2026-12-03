"""Fresh fold-local estimators with explicit missingness and numerical policies."""

import math
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from .artifacts import FEATURES, WorkflowError


# Retain an audit of training-empty columns alongside sklearn imputation.
class RecordingImputer(SimpleImputer):
    def fit(self, X, y=None):
        # Record training-empty columns before learning median fill values.
        self.empty_training_columns_ = np.isnan(np.asarray(X)).all(axis=0)
        return super().fit(X, y)


def candidates(cfg):
    # Enumerate persistence, ridge penalties, and the declared boosting candidates.
    return (
        [{"id": "persistence", "family": "persistence", "params": {}}]
        + [
            {"id": f"ridge{a:g}", "family": "ridge", "params": {"alpha": a}}
            for a in cfg["ridge"]["alphas"]
        ]
        + [
            {
                "id": c["id"],
                "family": "boosting",
                "params": {k: v for k, v in c.items() if k != "id"},
            }
            for c in cfg["boosting"]["candidates"]
        ]
    )


def make_model(candidate, cfg):
    # Create a fresh estimator so preprocessing never leaks across folds.
    if candidate["family"] == "persistence":
        return None

    # Keep imputation and scaling inside the fold-fitted ridge pipeline.
    if candidate["family"] == "ridge":
        return Pipeline(
            [
                ("imputer", RecordingImputer(**cfg["ridge"]["imputer"])),
                ("scaler", StandardScaler()),
                (
                    "model",
                    Ridge(**candidate["params"], solver="cholesky", fit_intercept=True),
                ),
            ]
        )

    # Combine fixed boosting policy with this candidate's declared parameters.
    if candidate["family"] == "boosting":
        params = {k: v for k, v in cfg["boosting"].items() if k != "candidates"}
        return HistGradientBoostingRegressor(**params, **candidate["params"])
    raise WorkflowError("Unsupported model family")


def serializable(value):
    # Convert numerical parameters into values that JSON can record safely.
    if isinstance(value, dict):
        return {k: serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [serializable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def fit_metadata(model, candidate, features):
    from .artifacts import numerical_libraries

    # Record fitted preprocessing statistics and the exact estimator settings.
    meta = {
        "numerical_libraries": numerical_libraries(),
        "candidate": candidate,
        "raw_feature_count": len(features),
        "features": features,
        "all_empty_training_columns": [],
    }
    if model is None:
        return {
            **meta,
            "raw_feature_count": 1,
            "features": ["TMAX"],
            "transformed_feature_count": 1,
            "transformed_features": ["TMAX"],
            "resolved_parameters": {},
        }

    # Record training-only imputation and scaling statistics for reproducibility.
    if isinstance(model, Pipeline):
        imp = model.named_steps["imputer"]
        scaler = model.named_steps["scaler"]
        names = imp.get_feature_names_out(features).tolist()
        meta.update(
            transformed_feature_count=len(names),
            transformed_features=names,
            all_empty_training_columns=[
                features[i] for i, v in enumerate(imp.empty_training_columns_) if v
            ],
            imputer_statistics=imp.statistics_.tolist(),
            indicator_indices=imp.indicator_.features_.tolist(),
            scaler_mean=scaler.mean_.tolist(),
            scaler_scale=scaler.scale_.tolist(),
            resolved_parameters={
                name: serializable(step.get_params(deep=False))
                for name, step in model.steps
            },
        )
    else:
        meta.update(
            transformed_feature_count=len(features),
            resolved_parameters=serializable(model.get_params(deep=False)),
        )
    return meta


def validate_boosting_training(X, features):
    # Reject training columns unsupported by the pinned boosting implementation.
    empty = np.isnan(X).all(axis=0)
    if empty.any():
        names = [name for name, missing in zip(features, empty) if missing]
        raise WorkflowError(
            "Pinned scikit-learn 1.9.1 cannot bin entirely missing training columns: "
            + ", ".join(names)
            + "; no columns were dropped or imputed",
            5,
            "unsupported_all_missing_boosting",
        )
