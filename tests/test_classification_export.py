import json
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.evaluation.classification_export import (
    PREDICTION_COLUMNS,
    build_prediction_frame,
    experiment_output_dir,
    write_activation_outputs,
    write_metadata_json,
    write_predictions,
    write_scaler_artifact,
)


def _metadata() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "split": ["val", "test"],
            "ID": ["P001", "P002"],
            "filename": ["active.npy", "passive.npy"],
            "event_stem": ["active", "passive"],
            "cough_mode": ["active", "passive"],
            "tb_status": [1, 0],
            "sound_prediction_score": [0.91, 0.72],
            "y_true": [1, 0],
        }
    )


def _tb_metadata() -> pd.DataFrame:
    metadata = _metadata()
    metadata["sampling_design"] = ["longitudinal", "longitudinal"]
    metadata["longitudinal_rep"] = [1, 1]
    return metadata


class ClassificationExportTests(unittest.TestCase):
    def test_build_prediction_frame_uses_approved_schema_and_preserves_tb_status(
        self,
    ) -> None:
        predictions = build_prediction_frame(
            _metadata(),
            p_hat=[0.8, 0.6],
            thresholds={
                "default_0.5": 0.5,
                "spec70_split_threshold": 0.7,
            },
            task_name="active_passive",
            feature_type="handcrafted",
            model_name="logistic_regression",
            passive_rep=1,
            outer_test_fold=2,
            selected_inner_val_fold=3,
        )

        self.assertEqual(list(predictions.columns), PREDICTION_COLUMNS)
        self.assertEqual(predictions["tb_status"].tolist(), [1, 0])
        self.assertEqual(predictions["p_hat"].tolist(), [0.8, 0.6])
        self.assertEqual(predictions["threshold_default_0_5"].tolist(), [0.5, 0.5])
        self.assertEqual(predictions["y_pred_default_0_5"].tolist(), [1, 1])
        self.assertEqual(
            predictions["threshold_spec70_split_threshold"].tolist(),
            [0.7, 0.7],
        )
        self.assertEqual(
            predictions["y_pred_spec70_split_threshold"].tolist(),
            [1, 0],
        )

    def test_build_prediction_frame_preserves_tb_sampling_metadata(self) -> None:
        predictions = build_prediction_frame(
            _tb_metadata(),
            p_hat=[0.8, 0.6],
            thresholds={
                "default_0.5": 0.5,
                "spec70_split_threshold": 0.7,
            },
            task_name="longitudinal_tb_non_tb_8",
            feature_type="handcrafted",
            model_name="logistic_regression",
            passive_rep=0,
            outer_test_fold=2,
            selected_inner_val_fold=3,
        )

        self.assertEqual(list(predictions.columns), PREDICTION_COLUMNS)
        self.assertEqual(
            predictions["sampling_design"].tolist(),
            ["longitudinal", "longitudinal"],
        )
        self.assertEqual(predictions["longitudinal_rep"].tolist(), [1, 1])

    def test_build_prediction_frame_fills_legacy_sampling_metadata_defaults(self) -> None:
        predictions = build_prediction_frame(
            _metadata(),
            p_hat=[0.8, 0.6],
            thresholds={
                "default_0.5": 0.5,
                "spec70_split_threshold": 0.7,
            },
            task_name="active_passive",
            feature_type="handcrafted",
            model_name="logistic_regression",
            passive_rep=4,
            outer_test_fold=2,
            selected_inner_val_fold=3,
        )

        self.assertEqual(predictions["sampling_design"].tolist(), ["", ""])
        self.assertEqual(predictions["longitudinal_rep"].tolist(), [4, 4])

    def test_build_prediction_frame_uses_explicit_sampling_metadata_fallbacks(
        self,
    ) -> None:
        predictions = build_prediction_frame(
            _metadata(),
            p_hat=[0.8, 0.6],
            thresholds={
                "default_0.5": 0.5,
                "spec70_split_threshold": 0.7,
            },
            task_name="longitudinal_tb_non_tb_8",
            feature_type="handcrafted",
            model_name="logistic_regression",
            passive_rep=0,
            outer_test_fold=2,
            selected_inner_val_fold=3,
            sampling_design="longitudinal",
            longitudinal_rep=1,
        )

        self.assertEqual(
            predictions["sampling_design"].tolist(),
            ["longitudinal", "longitudinal"],
        )
        self.assertEqual(predictions["longitudinal_rep"].tolist(), [1, 1])

    def test_experiment_output_dir_legacy_active_passive_layout_is_unchanged(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = experiment_output_dir(
                tmp_dir,
                task_name="active_passive",
                feature_type="handcrafted",
                model_name="linear_svm",
                passive_rep=4,
                outer_test_fold=2,
            )

        self.assertEqual(
            output_dir,
            Path(tmp_dir)
            / "active_passive"
            / "handcrafted"
            / "linear_svm"
            / "rep_04"
            / "outer_fold_2",
        )

    def test_experiment_output_dir_tb_longitudinal_8_includes_rep_after_task(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = experiment_output_dir(
                tmp_dir,
                task_name="longitudinal_tb_non_tb_8",
                feature_type="handcrafted",
                model_name="logistic_regression",
                passive_rep=1,
                outer_test_fold=0,
            )

        self.assertEqual(
            output_dir,
            Path(tmp_dir)
            / "longitudinal_tb_non_tb_8"
            / "rep_01"
            / "handcrafted"
            / "logistic_regression"
            / "outer_fold_0",
        )

    def test_experiment_output_dir_tb_longitudinal_custom_k_includes_rep_after_task(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = experiment_output_dir(
                tmp_dir,
                task_name="longitudinal_tb_non_tb_50",
                feature_type="handcrafted",
                model_name="logistic_regression",
                passive_rep=2,
                outer_test_fold=0,
            )

        self.assertEqual(
            output_dir,
            Path(tmp_dir)
            / "longitudinal_tb_non_tb_50"
            / "rep_02"
            / "handcrafted"
            / "logistic_regression"
            / "outer_fold_0",
        )

    def test_experiment_output_dir_tb_solicited_and_longitudinal_272_omit_rep_00(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            solicited_output_dir = experiment_output_dir(
                tmp_dir,
                task_name="solicited_tb_non_tb_8",
                feature_type="handcrafted",
                model_name="logistic_regression",
                passive_rep=0,
                outer_test_fold=0,
            )
            longitudinal_272_output_dir = experiment_output_dir(
                tmp_dir,
                task_name="longitudinal_tb_non_tb_272",
                feature_type="handcrafted",
                model_name="logistic_regression",
                passive_rep=0,
                outer_test_fold=0,
            )

        self.assertEqual(
            solicited_output_dir,
            Path(tmp_dir)
            / "solicited_tb_non_tb_8"
            / "handcrafted"
            / "logistic_regression"
            / "outer_fold_0",
        )
        self.assertEqual(
            longitudinal_272_output_dir,
            Path(tmp_dir)
            / "longitudinal_tb_non_tb_272"
            / "handcrafted"
            / "logistic_regression"
            / "outer_fold_0",
        )

    def test_write_predictions_creates_directories_and_rejects_existing_output(
        self,
    ) -> None:
        predictions = build_prediction_frame(
            _metadata(),
            p_hat=[0.8, 0.6],
            thresholds={
                "default_0.5": 0.5,
                "spec70_split_threshold": 0.7,
            },
            task_name="active_passive",
            feature_type="handcrafted",
            model_name="logistic_regression",
            passive_rep=1,
            outer_test_fold=2,
            selected_inner_val_fold=3,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "nested" / "predictions.csv"
            write_predictions(predictions, path)
            written = pd.read_csv(path, keep_default_na=False)

            with self.assertRaisesRegex(FileExistsError, "already exists"):
                write_predictions(predictions, path)
            write_predictions(predictions, path, overwrite=True)

        pd.testing.assert_frame_equal(written, predictions)

    def test_write_metadata_json_contains_required_run_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "metadata.json"
            write_metadata_json(
                path,
                task_name="active_passive",
                feature_type="handcrafted",
                model_name="logistic_regression",
                passive_rep=1,
                outer_test_fold=2,
                selected_inner_val_fold=3,
                train_folds=(0, 1, 4),
                val_fold=3,
                test_fold=2,
                thresholds={
                    "val": {"default_0.5": 0.5, "spec70_split_threshold": 0.7},
                    "test": {"default_0.5": 0.5, "spec70_split_threshold": 0.6},
                },
                scaler_policy={"scaler_used": True, "scaler_type": "zscore"},
                seed=76,
            )
            loaded = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(loaded["task_name"], "active_passive")
        self.assertEqual(loaded["feature_type"], "handcrafted")
        self.assertEqual(loaded["model_name"], "logistic_regression")
        self.assertEqual(loaded["passive_rep"], 1)
        self.assertEqual(loaded["outer_test_fold"], 2)
        self.assertEqual(loaded["selected_inner_val_fold"], 3)
        self.assertEqual(loaded["train_folds"], [0, 1, 4])
        self.assertEqual(loaded["val_fold"], 3)
        self.assertEqual(loaded["test_fold"], 2)
        self.assertEqual(
            loaded["thresholds"],
            {
                "test": {"default_0.5": 0.5, "spec70_split_threshold": 0.6},
                "val": {"default_0.5": 0.5, "spec70_split_threshold": 0.7},
            },
        )
        self.assertEqual(
            loaded["scaler_policy"],
            {"scaler_used": True, "scaler_type": "zscore"},
        )
        self.assertEqual(loaded["seed"], 76)

    def test_write_scaler_artifact_uses_joblib_and_rejects_existing_output(self) -> None:
        scaler = StandardScaler().fit([[1.0, 2.0], [3.0, 4.0]])

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "scaler.joblib"
            write_scaler_artifact(scaler, path)
            loaded = joblib.load(path)

            with self.assertRaisesRegex(FileExistsError, "already exists"):
                write_scaler_artifact(scaler, path)
            write_scaler_artifact(scaler, path, overwrite=True)

        self.assertEqual(loaded.n_features_in_, 2)

    def test_write_activation_outputs_saves_npz_and_required_metadata(self) -> None:
        activations = np.asarray([[0.1, 0.2], [0.3, 0.4]])
        metadata = pd.DataFrame(
            {
                "ID": ["P001", "P002"],
                "tb_status": [1, 0],
                "p_hat": [0.8, 0.2],
                "split": ["test", "test"],
                "cough_mode": ["passive", "passive"],
                "sampling_design": ["longitudinal", "longitudinal"],
                "passive_rep": [1, 1],
                "longitudinal_rep": [1, 1],
                "outer_test_fold": [2, 2],
                "selected_inner_val_fold": [3, 3],
            }
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            activation_path, metadata_path = write_activation_outputs(
                tmp_dir,
                "test",
                activations,
                metadata,
            )
            loaded_activations = np.load(activation_path)
            loaded_metadata = pd.read_csv(metadata_path)

        self.assertEqual(activation_path.name, "activations_test.npz")
        self.assertEqual(metadata_path.name, "activations_test_metadata.csv")
        self.assertIn("activations", loaded_activations.files)
        np.testing.assert_allclose(loaded_activations["activations"], activations)
        pd.testing.assert_frame_equal(loaded_metadata, metadata)

    def test_write_activation_outputs_requires_tb_metadata_fields(self) -> None:
        activations = np.asarray([[0.1, 0.2]])
        metadata = pd.DataFrame(
            {
                "tb_status": [1],
                "p_hat": [0.8],
                "split": ["test"],
                "passive_rep": [1],
                "outer_test_fold": [2],
                "selected_inner_val_fold": [3],
            }
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaisesRegex(
                ValueError,
                "sampling_design.*longitudinal_rep.*cough_mode",
            ):
                write_activation_outputs(tmp_dir, "test", activations, metadata)

    def test_write_activation_outputs_rejects_row_count_mismatch(self) -> None:
        activations = np.asarray([[0.1, 0.2], [0.3, 0.4]])
        metadata = pd.DataFrame(
            {
                "tb_status": [1],
                "p_hat": [0.8],
                "split": ["test"],
                "passive_rep": [1],
                "outer_test_fold": [2],
                "selected_inner_val_fold": [3],
            }
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaisesRegex(ValueError, "row count"):
                write_activation_outputs(tmp_dir, "test", activations, metadata)


if __name__ == "__main__":
    unittest.main()
