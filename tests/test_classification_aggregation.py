from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.evaluation.classification_aggregation import (
    compute_manuscript_summary,
    compute_outer_fold_25_summary,
    compute_rep_level_summary,
    compute_tb_longitudinal_mean_sd,
    compute_tb_longitudinal_rep_summary,
    compute_tb_pooled_summary,
)
from src.evaluation.classification_plotting import (
    plot_confusion_matrix,
    plot_pooled_pr_curve,
    plot_pooled_roc,
    plot_rep_level_comparison,
)


def _prediction_rows() -> pd.DataFrame:
    rows = []
    for passive_rep in range(1, 6):
        for outer_fold in range(5):
            for index, (label, probability) in enumerate(
                [(1, 0.90), (1, 0.80), (0, 0.20), (0, 0.10)]
            ):
                rows.append(
                    {
                        "feature_type": "handcrafted",
                        "model_name": "logistic_regression",
                        "passive_rep": passive_rep,
                        "outer_test_fold": outer_fold,
                        "split": "test",
                        "ID": f"P{passive_rep}{outer_fold}{index}",
                        "y_true": label,
                        "p_hat": probability,
                        "threshold_default_0_5": 0.5,
                        "threshold_spec70_split_threshold": 0.6 + outer_fold / 100.0,
                    }
                )
    return pd.DataFrame(rows)


def _outer_metrics() -> pd.DataFrame:
    rows = []
    for passive_rep in range(1, 6):
        for outer_fold in range(5):
            rows.append(
                {
                    "feature_type": "handcrafted",
                    "model_name": "logistic_regression",
                    "passive_rep": passive_rep,
                    "outer_test_fold": outer_fold,
                    "threshold_strategy": "default_0.5",
                    "auroc": passive_rep + outer_fold / 10.0,
                    "accuracy": 0.8,
                }
            )
    return pd.DataFrame(rows)


def _tb_prediction_rows(
    *,
    task_name: str,
    longitudinal_reps: range,
    include_train_rows: bool = False,
) -> pd.DataFrame:
    rows = []
    for longitudinal_rep in longitudinal_reps:
        for outer_fold in range(5):
            for index, (label, probability) in enumerate(
                [(1, 0.90), (1, 0.80), (0, 0.20), (0, 0.10)]
            ):
                rows.append(
                    {
                        "task_name": task_name,
                        "sampling_design": "tb_non_tb",
                        "feature_type": "handcrafted",
                        "model_name": "logistic_regression",
                        "longitudinal_rep": longitudinal_rep,
                        "outer_test_fold": outer_fold,
                        "split": "test",
                        "ID": f"T{longitudinal_rep}{outer_fold}{index}",
                        "y_true": label,
                        "p_hat": probability,
                        "threshold_default_0_5": 0.5,
                        "threshold_spec70_split_threshold": 0.7,
                    }
                )
            if include_train_rows:
                rows.append(
                    {
                        "task_name": task_name,
                        "sampling_design": "tb_non_tb",
                        "feature_type": "handcrafted",
                        "model_name": "logistic_regression",
                        "longitudinal_rep": longitudinal_rep,
                        "outer_test_fold": outer_fold,
                        "split": "train",
                        "ID": f"TRAIN{longitudinal_rep}{outer_fold}",
                        "y_true": 0,
                        "p_hat": 0.99,
                        "threshold_default_0_5": 0.5,
                        "threshold_spec70_split_threshold": 0.7,
                    }
                )
    return pd.DataFrame(rows)


class ClassificationAggregationTests(unittest.TestCase):
    def test_compute_rep_level_summary_pools_five_outer_folds_per_rep(self) -> None:
        summary = compute_rep_level_summary(_prediction_rows())

        self.assertEqual(len(summary), 10)
        default_rows = summary.loc[summary["threshold_strategy"].eq("default_0.5")]
        self.assertEqual(default_rows["passive_rep"].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(default_rows["n_outer_folds"].tolist(), [5, 5, 5, 5, 5])
        self.assertEqual(default_rows["n_events"].tolist(), [20, 20, 20, 20, 20])
        self.assertTrue((default_rows["auroc"] == 1.0).all())
        self.assertTrue((default_rows["accuracy"] == 1.0).all())
        self.assertTrue((default_rows["tp"] == 10).all())
        self.assertTrue((default_rows["tn"] == 10).all())
        spec_row = summary.loc[
            summary["threshold_strategy"].eq("spec70_split_threshold")
        ].iloc[0]
        self.assertAlmostEqual(spec_row["threshold_mean"], 0.62)
        self.assertEqual(spec_row["threshold_n_unique"], 5)

    def test_compute_rep_level_summary_preserves_grouping_columns(self) -> None:
        summary = compute_rep_level_summary(_prediction_rows())

        self.assertEqual(set(summary["feature_type"]), {"handcrafted"})
        self.assertEqual(set(summary["model_name"]), {"logistic_regression"})
        self.assertEqual(
            set(summary["threshold_strategy"]),
            {"default_0.5", "spec70_split_threshold"},
        )

    def test_compute_manuscript_summary_reports_mean_and_sd_across_reps(self) -> None:
        rep_summary = compute_rep_level_summary(_prediction_rows())

        manuscript = compute_manuscript_summary(rep_summary)

        default_row = manuscript.loc[
            manuscript["threshold_strategy"].eq("default_0.5")
        ].iloc[0]
        self.assertEqual(default_row["n_reps"], 5)
        self.assertEqual(default_row["auroc_mean"], 1.0)
        self.assertEqual(default_row["auroc_sd"], 0.0)
        self.assertEqual(default_row["accuracy_mean"], 1.0)
        self.assertEqual(default_row["feature_type"], "handcrafted")
        self.assertEqual(default_row["model_name"], "logistic_regression")

    def test_compute_outer_fold_25_summary_summarizes_outer_metric_rows(self) -> None:
        summary = compute_outer_fold_25_summary(_outer_metrics())

        self.assertEqual(len(summary), 1)
        row = summary.iloc[0]
        self.assertEqual(row["feature_type"], "handcrafted")
        self.assertEqual(row["model_name"], "logistic_regression")
        self.assertEqual(row["threshold_strategy"], "default_0.5")
        self.assertEqual(row["n_outer_folds"], 25)
        self.assertAlmostEqual(row["auroc_mean"], _outer_metrics()["auroc"].mean())
        self.assertAlmostEqual(row["accuracy_mean"], 0.8)

    def test_compute_tb_pooled_summary_handles_solicited_tb_task(self) -> None:
        predictions = _tb_prediction_rows(
            task_name="solicited_tb_non_tb_8",
            longitudinal_reps=range(1),
            include_train_rows=True,
        )

        summary = compute_tb_pooled_summary(predictions)

        self.assertEqual(len(summary), 2)
        self.assertEqual(
            set(summary["threshold_strategy"]),
            {"default_0.5", "spec70_split_threshold"},
        )
        default_row = summary.loc[
            summary["threshold_strategy"].eq("default_0.5")
        ].iloc[0]
        self.assertEqual(default_row["task_name"], "solicited_tb_non_tb_8")
        self.assertEqual(default_row["sampling_design"], "tb_non_tb")
        self.assertEqual(default_row["feature_type"], "handcrafted")
        self.assertEqual(default_row["model_name"], "logistic_regression")
        self.assertEqual(default_row["threshold_mean"], 0.5)
        self.assertEqual(default_row["n_outer_folds"], 5)
        self.assertEqual(default_row["n_events"], 20)
        self.assertEqual(default_row["auroc"], 1.0)
        self.assertEqual(default_row["accuracy"], 1.0)
        self.assertEqual(default_row["tp"], 10)
        self.assertEqual(default_row["tn"], 10)

    def test_compute_tb_longitudinal_summary_reports_rep_mean_sd(self) -> None:
        predictions = _tb_prediction_rows(
            task_name="longitudinal_tb_non_tb_8",
            longitudinal_reps=range(5),
        )

        rep_summary = compute_tb_longitudinal_rep_summary(predictions)
        manuscript = compute_tb_longitudinal_mean_sd(rep_summary)

        self.assertEqual(len(rep_summary), 10)
        default_rows = rep_summary.loc[
            rep_summary["threshold_strategy"].eq("default_0.5")
        ]
        self.assertEqual(default_rows["longitudinal_rep"].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(default_rows["n_outer_folds"].tolist(), [5, 5, 5, 5, 5])
        self.assertEqual(default_rows["n_events"].tolist(), [20, 20, 20, 20, 20])
        self.assertTrue((default_rows["accuracy"] == 1.0).all())

        default_row = manuscript.loc[
            manuscript["threshold_strategy"].eq("default_0.5")
        ].iloc[0]
        self.assertEqual(default_row["n_reps"], 5)
        self.assertEqual(default_row["task_name"], "longitudinal_tb_non_tb_8")
        self.assertEqual(default_row["sampling_design"], "tb_non_tb")
        self.assertEqual(default_row["accuracy_mean"], 1.0)
        self.assertEqual(default_row["accuracy_sd"], 0.0)
        self.assertEqual(default_row["tp_mean"], 10.0)
        self.assertEqual(default_row["tp_sd"], 0.0)

    def test_compute_tb_pooled_summary_handles_longitudinal_272_sensitivity(self) -> None:
        predictions = _tb_prediction_rows(
            task_name="longitudinal_tb_non_tb_272",
            longitudinal_reps=range(1),
        )

        summary = compute_tb_pooled_summary(predictions)

        self.assertEqual(len(summary), 2)
        default_row = summary.loc[
            summary["threshold_strategy"].eq("default_0.5")
        ].iloc[0]
        self.assertEqual(default_row["task_name"], "longitudinal_tb_non_tb_272")
        self.assertEqual(default_row["n_outer_folds"], 5)
        self.assertEqual(default_row["n_events"], 20)
        self.assertEqual(default_row["auroc"], 1.0)

    def test_plotting_helpers_create_output_files(self) -> None:
        predictions = _prediction_rows()
        rep_summary = compute_rep_level_summary(predictions)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            roc_path = plot_pooled_roc(predictions, tmp_path / "roc.png")
            pr_path = plot_pooled_pr_curve(predictions, tmp_path / "pr.png")
            cm_path = plot_confusion_matrix(
                predictions,
                tmp_path / "cm.png",
                threshold_strategy="default_0.5",
            )
            comparison_path = plot_rep_level_comparison(
                rep_summary,
                tmp_path / "comparison.png",
                metric="auroc",
            )

            for path in [roc_path, pr_path, cm_path, comparison_path]:
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
