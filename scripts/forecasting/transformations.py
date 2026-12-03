"""Training-only missing-column and dimensionality transforms."""

import numpy as np
from .artifacts import WorkflowError


class EmptyColumnAdapter:
    def fit(self, X, names):
        # Remember which predictor columns are entirely missing in this training fold.
        x = np.asarray(X)
        if x.ndim != 2 or x.shape[1] != len(names) or not len(x):
            raise WorkflowError("Invalid empty-column training input")
        self.empty_ = np.isnan(x).all(axis=0)
        self.empty_names_ = [n for n, v in zip(names, self.empty_) if v]
        return self

    def transform(self, X):
        # Zero only training-empty columns while preserving other missing values.
        x = np.asarray(X).copy()
        if x.ndim != 2 or x.shape[1] != len(self.empty_):
            raise WorkflowError("Adapter input schema mismatch")
        x[:, self.empty_] = 0
        return x


def validate_spectrum(values):
    """Validate the *unclipped* covariance spectrum, before sklearn clips roundoff."""
    e = np.asarray(values, dtype="float64").copy()
    if e.ndim != 1 or not len(e) or not np.isfinite(e).all():
        raise WorkflowError("Nonfinite or empty covariance spectrum")

    # Distinguish floating-point roundoff from a materially invalid covariance.
    tolerance = max(1e-12, 1e-10 * float(np.max(np.abs(e))))
    if e.min() < -tolerance:
        raise WorkflowError("Covariance has a materially negative eigenvalue")

    # Clip only accepted tiny negative eigenvalues before summing variance.
    e[e < 0] = 0
    if e.sum() <= 0:
        raise WorkflowError("Zero covariance variance")
    return e


class RepresentationTransform:
    """Fresh fold-local transform; fit deliberately accepts no labels or validation."""

    def __init__(self, representation):
        # Store the requested representation without fitting any statistics.
        self.representation = representation

    def fit(self, X, names):
        from .history_config import EXPANDED, TEMPERATURE, COMPACT
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA

        # Learn all representation statistics from this fold's training inputs only.
        x = np.asarray(X)
        self.names_ = list(names)

        # Require the fixed predictor order so numeric column positions stay meaningful.
        expected = COMPACT if self.representation == "compact" else EXPANDED
        if (
            self.names_ != expected
            or x.ndim != 2
            or x.shape[1] != len(expected)
            or len(x) < 2
            or np.isinf(x).any()
        ):
            raise WorkflowError("Invalid representation training schema or values")

        # Unreduced representations only adapt columns empty in training.
        if self.representation in ["compact", "expanded"]:
            self.adapter_ = EmptyColumnAdapter().fit(x, names)
            self.output_names_ = list(names)
            return self
        if self.representation not in ["selected", "pca90", "pca95"]:
            raise WorkflowError("Unknown representation")
        # One column at a time avoids a full-size median working copy.
        # Identify usable temperature columns and their training medians.
        medians = []
        usable = []
        dropped = {}
        for j, name in enumerate(TEMPERATURE):
            col = x[:, j]
            finite = col[np.isfinite(col)]
            if not len(finite):
                medians.append(0.0)
                dropped[name] = "all_empty"
            else:
                medians.append(float(np.median(finite.astype("float64"))))
                if finite.min() == finite.max():
                    dropped[name] = "exact_constant"
                else:
                    usable.append(j)
        if not usable:
            raise WorkflowError("No usable temperature dimensions")
        self.usable_ = np.asarray(usable)
        self.medians_ = np.asarray(medians)[self.usable_]
        self.dropped_ = dropped

        # The first 77 columns are temperatures; the remaining 11 pass through.
        self.pass_adapter_ = EmptyColumnAdapter().fit(x[:, 77:], names[77:])

        # Impute and standardize only the usable training temperature block.
        a = self._impute(x)
        self.scaler_ = StandardScaler(copy=False)

        # Fit scaling statistics in bounded batches without another full working copy.
        for start in range(0, len(a), 100000):
            self.scaler_.partial_fit(a[start : start + 100000])
        self.scaler_.transform(a, copy=False)

        # Select original temperature features using training correlations only.
        if self.representation == "selected":

            # Compute sample covariance from the standardized training temperatures.
            mean = a.mean(axis=0)
            cov = (a.T @ a - len(a) * np.outer(mean, mean)) / (len(a) - 1)
            sd = np.sqrt(np.diag(cov))
            corr = cov / np.outer(sd, sd)
            if not np.isfinite(corr).all():
                raise WorkflowError("Nonfinite training correlation")
            kept = []

            # Keep schema order and drop only correlations strictly above 0.98.
            for j in range(len(usable)):
                if any(abs(corr[j, k]) > 0.98 for k in kept):
                    dropped[names[usable[j]]] = "absolute_correlation_above_0.98"
                else:
                    kept.append(j)
            self.selected_ = self.usable_[kept]
            self.output_names_ = [names[j] for j in self.selected_] + names[77:]
        else:
            mean = a.mean(axis=0)
            cov = (a.T @ a - len(a) * np.outer(mean, mean)) / (len(a) - 1)

            # Validate eigenvalues before sklearn can hide invalid negatives by clipping.
            self.raw_spectrum_ = np.linalg.eigvalsh(cov)
            validate_spectrum(self.raw_spectrum_)

            # Fit the requested retained-variance projection on training inputs only.
            self.pca_ = PCA(
                n_components=0.9 if self.representation == "pca90" else 0.95,
                svd_solver="covariance_eigh",
                whiten=False,
                copy=False,
            ).fit(a)
            if (
                not 1 <= self.pca_.n_components_ <= min(a.shape)
                or not np.isfinite(self.pca_.components_).all()
                or self.pca_.explained_variance_.sum() <= 0
            ):
                raise WorkflowError("Invalid fitted PCA dimensions/variance")
            self.output_names_ = [
                f"PC{j+1}" for j in range(self.pca_.n_components_)
            ] + names[77:]
        del a
        return self

    def _impute(self, x):
        # Copy usable temperature inputs and fill gaps with training medians.
        a = np.array(x[:, self.usable_], dtype="float64", order="C", copy=True)
        for j, m in enumerate(self.medians_):
            a[np.isnan(a[:, j]), j] = m
        return a

    def transform(self, X):
        # Apply fitted training statistics without learning from new rows.
        x = np.asarray(X)
        if x.ndim != 2 or x.shape[1] != len(self.names_) or np.isinf(x).any():
            raise WorkflowError("Invalid representation transform input")
        if self.representation in ["compact", "expanded"]:
            return self.adapter_.transform(x).astype("float32", copy=False)

        # Reuse the learned adapter for context and count columns.
        tail = self.pass_adapter_.transform(x[:, 77:])
        if self.representation == "selected":
            head = x[:, self.selected_]
        else:
            a = self._impute(x)
            self.scaler_.transform(a, copy=False)
            head = self.pca_.transform(a)
            if not np.isfinite(head).all():
                raise WorkflowError("Nonfinite PCA projection")

        # Combine selected or projected temperatures with the pass-through columns.
        result = np.concatenate([head, tail], axis=1).astype("float32")
        if np.isinf(result).any():
            raise WorkflowError("Nonfinite projected float32 features")
        return result

    def metadata(self):
        from .history_config import DEFAULT_CONFIG

        # Record the learned transformation for independent verification.
        base = {
            "representation": self.representation,
            "input_names": self.names_,
            "output_names": self.output_names_,
            "training_only": True,
            "fit_uses_target": False,
            "no_reduction": len(self.output_names_) >= len(self.names_),
        }
        if self.representation in ["compact", "expanded"]:
            return {**base, "empty_training_columns": self.adapter_.empty_names_}
        base.update(
            empty_training_columns=self.pass_adapter_.empty_names_,
            temperature_drops=self.dropped_,
            usable_temperature_indices=self.usable_.tolist(),
            training_medians=self.medians_.tolist(),
            training_scale_mean=self.scaler_.mean_.tolist(),
            training_scale=self.scaler_.scale_.tolist(),
            training_variance=self.scaler_.var_.tolist(),
            correlation_threshold=0.98,
        )
        if self.representation == "selected":
            base["selected_temperature_indices"] = self.selected_.tolist()
        else:
            base.update(
                components=self.pca_.components_.tolist(),
                pca_mean=self.pca_.mean_.tolist(),
                explained_variance=self.pca_.explained_variance_.tolist(),
                explained_variance_ratio=self.pca_.explained_variance_ratio_.tolist(),
                raw_covariance_spectrum=self.raw_spectrum_.tolist(),
                numerical_acceptance=DEFAULT_CONFIG["pca"]["numerical_acceptance"],
            )
        return base
