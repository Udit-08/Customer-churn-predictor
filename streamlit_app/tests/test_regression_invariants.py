"""Regression checks for the project's headline results and segment sizes."""
from functools import lru_cache
from pathlib import Path
import unittest

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.clustering import _internal_metrics, fit_two_stage, prepare_matrix
from src.data import load_workbook
from src.models import fit_xgboost, optimise_thresholds


WORKBOOK = Path(__file__).resolve().parents[2] / "Telco_customer_churn.xlsx"


@lru_cache(maxsize=1)
def _data():
    return load_workbook(WORKBOOK)


class TestRegressionInvariants(unittest.TestCase):
    def test_thresholds_are_selected_from_oof_and_test_metrics_are_reported(self):
        result = optimise_thresholds(
            oof_scores=[0.9, 0.8, 0.4, 0.3],
            y_train=[1, 1, 0, 0],
            test_scores=[0.8, 0.6, 0.4],
            y_test=[0, 1, 0],
            value=10, success=1.0, cost=1,
            grid=np.array([0.25, 0.50, 0.75]),
        )
        self.assertEqual(result.loc["Max F1", "Threshold"], 0.5)
        self.assertEqual(result.loc["Max net benefit", "Threshold"], 0.5)
        self.assertEqual(result.loc["Max F1", "Test flagged"], 2)
        self.assertAlmostEqual(result.loc["Max F1", "Test precision"], 0.5)
        self.assertAlmostEqual(result.loc["Max F1", "Test recall"], 1.0)
        self.assertAlmostEqual(result.loc["Max F1", "Test F1"], 2 / 3)
        self.assertEqual(result.loc["Max F1", "Test net benefit"], 8)

    def test_xgboost_headline_metrics_at_reference_threshold_are_unchanged(self):
        result = fit_xgboost(_data())
        metrics = result["test_metrics"]
        self.assertEqual(round(metrics["Accuracy"], 3), 0.752)
        self.assertEqual(round(metrics["Churn precision"], 3), 0.522)
        self.assertEqual(round(metrics["Churn recall"], 3), 0.797)
        self.assertEqual(round(metrics["Churn F1"], 3), 0.631)
        self.assertEqual(round(metrics["ROC AUC"], 3), 0.854)
        np.testing.assert_array_equal(metrics["Confusion matrix"], [[762, 273], [76, 298]])

    def test_kmeans_k3_silhouette_reference_is_unchanged(self):
        matrix = prepare_matrix(_data())
        labels = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(matrix)
        full_reference = silhouette_score(matrix, labels)
        sampled_app_value = _internal_metrics(matrix, labels)["Silhouette"]
        self.assertEqual(round(full_reference, 3), 0.251)
        # Freeze the app's pre-existing seeded 2,000-row silhouette estimate too.
        self.assertAlmostEqual(sampled_app_value, 0.25039618795, places=8)

    def test_two_stage_segment_sizes_are_unchanged(self):
        result = fit_two_stage(_data())
        sizes = sorted(result["profile"][0]["Customers"].astype(int).tolist())
        self.assertEqual(sizes, [1526, 1701, 1889, 1927])


if __name__ == "__main__":
    unittest.main()
