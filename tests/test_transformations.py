"""Past-only adaptation and dimensionality transforms."""

import unittest
from scripts.forecasting.artifacts import WorkflowError
import numpy as np


class EmptyAdapterTests(unittest.TestCase):
    def test_training_only_empty_columns(self):
        from scripts.forecasting.transformations import EmptyColumnAdapter

        x = np.array([[np.nan, 1.0], [np.nan, np.nan]], dtype="float32")
        a = EmptyColumnAdapter().fit(x, ["empty", "partial"])
        out = a.transform(np.array([[99.0, np.nan]], dtype="float32"))
        self.assertEqual(a.empty_names_, ["empty"])
        self.assertEqual(out[0, 0], 0.0)
        self.assertTrue(np.isnan(out[0, 1]))
        self.assertTrue(np.isnan(x[0, 0]))


class RepresentationTests(unittest.TestCase):
    def fixture(self):
        from scripts.forecasting.history_config import EXPANDED

        # Create deterministic correlated, constant, and missing predictor columns.
        rng = np.random.default_rng(151)
        x = rng.normal(size=(240, len(EXPANDED)))
        x[:, 1] = x[:, 0]
        x[:, 2] = np.nan
        x[:, 3] = 4
        x[::9, 4] = np.nan
        x[:, 77] = np.nan
        return x, EXPANDED

    def test_selector_and_training_isolation(self):
        from scripts.forecasting.transformations import RepresentationTransform

        x, names = self.fixture()
        t = RepresentationTransform("selected").fit(x, names)
        self.assertIn(names[0], t.output_names_)
        self.assertNotIn(names[1], t.output_names_)
        self.assertNotIn(names[2], t.output_names_)
        self.assertNotIn(names[3], t.output_names_)
        self.assertEqual(t.output_names_[-11:], names[-11:])
        self.assertIn(names[77], t.metadata()["empty_training_columns"])
        before = t.metadata()

        # Change held-out inputs without allowing the transform to learn from them.
        held = x[:4].copy()
        held[:, 0] = 10000
        held[:, 77] = 999
        held[0, 4] = np.nan
        z = t.transform(held)
        self.assertEqual(z.dtype, np.float32)
        self.assertTrue(np.all(z[:, -11] == 0))
        self.assertEqual(t.metadata(), before)
        self.assertTrue(np.isnan(z[0, t.output_names_.index(names[4])]))

    def test_pca_reference_and_no_heldout_fit(self):
        from scripts.forecasting.transformations import RepresentationTransform
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        x, names = self.fixture()
        for mode, variance in [("pca90", 0.9), ("pca95", 0.95)]:
            t = RepresentationTransform(mode).fit(x, names)
            m = t.metadata()
            keep = t.usable_
            a = x[:, :77][:, keep].copy()
            median = np.nanmedian(a, axis=0)
            a = np.where(np.isnan(a), median, a)

            # Compare the fold-local PCA against an independent sklearn reference.
            ref = PCA(
                n_components=variance, svd_solver="covariance_eigh", whiten=False
            ).fit(StandardScaler().fit_transform(a))
            np.testing.assert_allclose(
                t.pca_.explained_variance_,
                ref.explained_variance_,
                rtol=1e-8,
                atol=1e-10,
            )
            np.testing.assert_allclose(
                t.pca_.components_.T @ t.pca_.components_,
                ref.components_.T @ ref.components_,
                rtol=1e-8,
                atol=1e-10,
            )
            self.assertGreaterEqual(sum(t.pca_.explained_variance_ratio_), variance)
            self.assertEqual(t.transform(x[:9]).shape, (9, t.pca_.n_components_ + 11))
            t.transform(x[:5] * 100)
            self.assertEqual(t.metadata(), m)
        for a in [
            np.ones((10, 88)),
            np.full((10, 88), np.nan),
            np.full((10, 88), np.inf),
        ]:
            with self.assertRaises(WorkflowError):
                RepresentationTransform("pca90").fit(a, names)

    def test_covariance_acceptance_and_tied_reconstruction(self):
        from scripts.forecasting.transformations import (
            validate_spectrum,
            RepresentationTransform,
        )

        np.testing.assert_array_equal(
            validate_spectrum(np.array([-1e-11, 1.0])), [0.0, 1.0]
        )
        for spectrum in [[-2e-10, 1.0], [0.0, 0.0], [float("nan"), 1.0]]:
            with self.assertRaises(WorkflowError):
                validate_spectrum(np.array(spectrum))
        # Repeated eigenvalues: compare the full retained-space reconstruction,
        # which is invariant to component signs and rotations within a tied block.
        x, names = self.fixture()
        t = RepresentationTransform("pca95").fit(x, names)
        v = t.pca_.components_
        np.testing.assert_allclose(
            (v.T @ v) @ (v.T @ v), v.T @ v, rtol=1e-8, atol=1e-10
        )

    def test_retained_variance_cutoff_inside_a_tied_eigenspace(self):
        from scipy.linalg import hadamard
        from scripts.forecasting.history_config import EXPANDED
        from scripts.forecasting.transformations import RepresentationTransform

        x = np.zeros((128, 88))
        x[:, :77] = hadamard(128)[:, 1:78]
        for mode in ["pca90", "pca95"]:
            t = RepresentationTransform(mode).fit(x, EXPANDED)
            a = t.scaler_.transform(t._impute(x))
            z = t.pca_.transform(a)
            reconstruction = t.pca_.inverse_transform(z)
            k = t.pca_.n_components_
            np.testing.assert_allclose(
                t.pca_.explained_variance_, np.full(k, 128 / 127), rtol=1e-8, atol=1e-10
            )
            self.assertAlmostEqual(
                np.square(a - reconstruction).sum() / np.square(a).sum(),
                (77 - k) / 77,
                places=10,
            )
            self.assertAlmostEqual(
                sum(t.pca_.explained_variance_ratio_), k / 77, places=10
            )
