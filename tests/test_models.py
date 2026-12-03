"""Fold-local preprocessing and estimator policy contracts."""

import unittest
from pathlib import Path
import numpy as np
from scripts.forecasting.artifacts import FEATURES, load_config, WorkflowError
from scripts.forecasting.models import make_model, candidates, fit_metadata

ROOT = Path(__file__).resolve().parents[1]


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "configs/model_comparison.json")

    def test_candidate_families_and_parameters(self):
        cs = candidates(self.cfg)
        self.assertEqual(
            [c["id"] for c in cs],
            ["persistence", "ridge1", "ridge10", "ridge100", "GB1", "GB2", "GB3"],
        )
        gb = make_model(cs[4], self.cfg)
        self.assertFalse(gb.early_stopping)
        self.assertFalse(gb.warm_start)
        self.assertIsNone(gb.categorical_features)
        self.assertEqual(gb.random_state, 151)
        self.assertEqual(gb.max_leaf_nodes, 15)

    def test_training_only_statistics_empty_and_late_missingness(self):
        c = candidates(self.cfg)[1]
        model = make_model(c, self.cfg)

        # Include an empty training column and a partially missing predictor.
        x = np.tile(np.arange(13, dtype="float32"), (30, 1))
        x[:, 0] = np.nan
        x[:, 1] = np.arange(30)
        x[0, 2] = np.nan
        y = np.arange(30, dtype="float32")
        model.fit(x, y)
        before = model.named_steps["imputer"].statistics_.copy()
        self.assertEqual(before[0], 0)

        # Use extreme held-out values to detect accidental preprocessing refits.
        z = np.full((3, 13), 1e6, dtype="float32")
        z[:, 3] = np.nan
        pred = model.predict(z)
        self.assertTrue(np.isfinite(pred).all())

        # Require validation prediction to leave training statistics unchanged.
        np.testing.assert_array_equal(before, model.named_steps["imputer"].statistics_)
        self.assertNotIn(3, model.named_steps["imputer"].indicator_.features_)
        meta = fit_metadata(model, c, FEATURES)
        self.assertIn("TMIN", meta["all_empty_training_columns"])
        self.assertEqual(meta["raw_feature_count"], 13)
        self.assertIsNot(model, make_model(c, self.cfg))

    def test_boosting_partial_missingness_and_explicit_empty_failure(self):
        from scripts.forecasting.models import validate_boosting_training

        x = np.tile(np.arange(13, dtype="float32"), (30, 1))
        x[0, 0] = np.nan
        validate_boosting_training(x, FEATURES)
        model = make_model(candidates(self.cfg)[4], self.cfg)
        model.fit(x, np.arange(30, dtype="float32"))
        self.assertTrue(np.isfinite(model.predict(x)).all())

        # Distinguish supported partial missingness from an entirely empty column.
        x[:, 0] = np.nan
        with self.assertRaisesRegex(WorkflowError, "entirely missing"):
            validate_boosting_training(x, FEATURES)
