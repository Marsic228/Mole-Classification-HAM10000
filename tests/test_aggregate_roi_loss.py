"""Statistical invariants for D28 aggregation, using small paired examples."""
import contextlib
import io
import unittest

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from evaluation.aggregate_roi_loss import (
    bootstrap, cluster_features, confusion, evaluate_features, metrics,
)


class AggregateRoiLossTests(unittest.TestCase):
    def test_fixed_class_metrics_include_absent_classes(self):
        labels = np.array([0, 0, 1, 2, 2])
        predictions = np.array([0, 1, 1, 1, 2])
        actual = metrics(labels, predictions)
        self.assertAlmostEqual(actual["macro_f1"], f1_score(
            labels, predictions, labels=list(range(7)), average="macro", zero_division=0))
        self.assertAlmostEqual(actual["accuracy"], accuracy_score(labels, predictions))
        self.assertEqual(actual["per_class"]["vasc"]["f1"], 0)

    def test_cluster_multiplicity_keeps_all_lesion_images(self):
        labels = np.array([0, 1, 2])
        predictions = np.array([[0, 1], [1, 1], [0, 2]])
        features = cluster_features(labels, predictions, np.array(["a", "a", "b"]))
        sampled = np.array([2, 0]) @ features
        repeated = np.array([0, 1, 0, 1])
        for index in range(2):
            np.testing.assert_array_equal(sampled[index * 49:(index + 1) * 49].reshape(7, 7),
                                          confusion(labels[repeated], predictions[repeated, index]))

    def test_geometry_keeps_pairing_and_opportunity_denominators(self):
        labels = np.array([0, 1, 2])
        predictions = np.tile(labels[:, None, None], (1, 3, 7))
        predictions[0, 1, 1:] = 1
        predictions[1, 2, 0] = 0
        features = cluster_features(labels, predictions.reshape(3, 21), np.array(["a", "a", "b"]), True)
        values, rates = evaluate_features(features.sum(axis=0), 21, True)
        self.assertAlmostEqual(values[0, 0, 1], 1)
        np.testing.assert_allclose(rates[1, :, 0], 1 / 3)
        np.testing.assert_allclose(rates[1, :, 1], 1 / 3)
        np.testing.assert_allclose(rates[2, :, 2], 1 / 3)
        with contextlib.redirect_stdout(io.StringIO()):
            result = bootstrap([(labels, predictions.reshape(3, 21), np.array(["a", "a", "b"]))] * 5,
                               20, 123, True)
        self.assertAlmostEqual(result["scaled_ce_minus_ce/all_variants/flip_rate"]["estimate"], 1 / 3)

    def test_paired_bootstrap_matches_independent_image_expansion(self):
        labels = np.array([0, 1, 2, 0])
        predictions = np.tile(labels[:, None], (1, 6))
        predictions[0, 3] = 1
        predictions[2, 5] = 0
        lesions = np.array(["a", "a", "b", "c"])
        with contextlib.redirect_stdout(io.StringIO()):
            actual = bootstrap([(labels, predictions, lesions)] * 5, 16, 123)
        rng = np.random.default_rng(123)
        fold_results = []
        for fold in range(5):
            weights = rng.multinomial(3, np.full(3, 1 / 3), size=16)
            differences = []
            for row in weights:
                indices = np.repeat(np.arange(4), row[[0, 0, 1, 2]])
                base = f1_score(labels[indices], predictions[indices, 1], labels=list(range(7)),
                                average="macro", zero_division=0)
                new = f1_score(labels[indices], predictions[indices, 3], labels=list(range(7)),
                               average="macro", zero_division=0)
                differences.append(new - base)
            fold_results.append(differences)
        expected = np.quantile(np.mean(fold_results, axis=0), [0.025, 0.975])
        np.testing.assert_allclose(actual["scaled_ce_minus_ce/predicted/fold_mean_macro_f1"]["percentile_95_ci"], expected)
        self.assertEqual(actual["scaled_ce_minus_ce/reference/fold_mean_macro_f1"]["percentile_95_ci"], [0, 0])


if __name__ == "__main__":
    unittest.main()
