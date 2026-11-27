import math
import unittest

import numpy as np

from src.evaluation import classification_metrics
from src.evaluation.classification_metrics import (
    DEFAULT_THRESHOLD,
    TARGET_SPECIFICITY,
    build_metrics_rows,
    build_thresholds,
    compute_binary_metrics,
    pick_threshold_by_specificity,
    safe_auc,
    safe_prauc,
)


class ClassificationMetricsTests(unittest.TestCase):
    def test_build_thresholds_uses_fixed_default_threshold(self) -> None:
        thresholds = build_thresholds(
            np.asarray([1, 0, 1, 0]),
            np.asarray([0.9, 0.8, 0.3, 0.2]),
        )

        self.assertEqual(thresholds["default_0.5"], DEFAULT_THRESHOLD)

    def test_specificity_threshold_uses_lowest_split_threshold_at_target(self) -> None:
        y_split = np.asarray([1, 1, 1, 0, 0, 0, 0])
        p_split = np.asarray([0.9, 0.8, 0.4, 0.7, 0.6, 0.3, 0.2])

        threshold = pick_threshold_by_specificity(
            y_split,
            p_split,
            target_spec=TARGET_SPECIFICITY,
        )

        self.assertEqual(threshold, 0.7)

    def test_build_metrics_rows_selects_specificity_threshold_per_split(self) -> None:
        y_val = np.asarray([1, 1, 1, 0, 0, 0, 0])
        p_val = np.asarray([0.9, 0.8, 0.4, 0.7, 0.6, 0.3, 0.2])
        y_test = np.asarray([1, 1, 1, 0, 0, 0, 0])
        p_test = np.asarray([0.99, 0.98, 0.97, 0.3, 0.2, 0.1, 0.01])
        split_predictions = {
            "val": (y_val, p_val),
            "test": (y_test, p_test),
        }

        rows = build_metrics_rows(split_predictions)

        spec_rows = [
            row for row in rows if row["threshold_strategy"] == "spec70_split_threshold"
        ]
        self.assertEqual(
            [(row["split"], row["threshold"]) for row in spec_rows],
            [("val", 0.7), ("test", 0.3)],
        )

    def test_specificity_threshold_falls_back_to_default_for_single_class_split(
        self,
    ) -> None:
        threshold = pick_threshold_by_specificity(
            np.asarray([1, 1, 1]),
            np.asarray([0.9, 0.8, 0.1]),
        )

        self.assertEqual(threshold, DEFAULT_THRESHOLD)

    def test_compute_binary_metrics_outputs_threshold_transparent_metrics(self) -> None:
        metrics = compute_binary_metrics(
            np.asarray([1, 1, 0, 0]),
            np.asarray([0.9, 0.4, 0.6, 0.2]),
            threshold=0.5,
        )

        self.assertEqual(
            set(metrics),
            {
                "auroc",
                "auprc",
                "accuracy",
                "f1",
                "sensitivity",
                "specificity",
                "tp",
                "fp",
                "tn",
                "fn",
            },
        )
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["tn"], 1)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["f1"], 0.5)
        self.assertEqual(metrics["sensitivity"], 0.5)
        self.assertEqual(metrics["specificity"], 0.5)
        self.assertAlmostEqual(metrics["auroc"], 0.75)

    def test_safe_auc_and_prauc_return_nan_for_single_class_labels(self) -> None:
        y_true = np.asarray([1, 1, 1])
        y_prob = np.asarray([0.9, 0.8, 0.1])

        self.assertTrue(math.isnan(safe_auc(y_true, y_prob)))
        self.assertTrue(math.isnan(safe_prauc(y_true, y_prob)))

    def test_no_f1_optimized_threshold_function_is_exposed(self) -> None:
        self.assertFalse(hasattr(classification_metrics, "pick_threshold_by_val_f1"))
        self.assertFalse(hasattr(classification_metrics, "pick_threshold_by_f1"))


if __name__ == "__main__":
    unittest.main()
