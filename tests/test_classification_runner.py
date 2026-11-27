import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.training.classification_runner import (
    CandidateResult,
    RunConfig,
    TaskSpec,
    run_nested_classification,
)


def _participant_folds() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ID": [f"P{index:03d}" for index in range(10)],
            "fold": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
        }
    )


def _manifest() -> pd.DataFrame:
    rows = []
    for index, row in _participant_folds().iterrows():
        rows.append(
            {
                "ID": row["ID"],
                "filename": f"{row['ID']}.npy",
                "event_stem": row["ID"],
                "cough_mode": "active" if index % 2 else "passive",
                "tb_status": index % 2,
                "sound_prediction_score": 0.8,
                "y_true": index % 2,
                "sampling_design": "synthetic",
                "longitudinal_rep": 1,
                "passive_rep": 1,
            }
        )
    return pd.DataFrame(rows)


class FakeCandidate:
    def __init__(self, inner_val_fold: int, validation_auc: float) -> None:
        self.inner_val_fold = inner_val_fold
        self.validation_auc = validation_auc
        self.predict_calls: list[list[str]] = []

    def predict(self, events: pd.DataFrame) -> list[float]:
        self.predict_calls.append(events["split"].tolist())
        return [0.9 if label == 1 else 0.1 for label in events["y_true"]]


class FakeModelRunner:
    def __init__(self, *, export_activations: bool = False) -> None:
        self.fit_calls = []
        self.candidates: list[FakeCandidate] = []
        self.export_activations = export_activations

    def __call__(
        self,
        train_events: pd.DataFrame,
        val_events: pd.DataFrame,
        spec,
    ) -> CandidateResult:
        self.fit_calls.append(
            {
                "outer_test_fold": spec.outer_test_fold,
                "inner_val_fold": spec.inner_val_fold,
                "train_splits": set(train_events["split"]),
                "val_splits": set(val_events["split"]),
                "train_folds": tuple(sorted(train_events["fold"].unique())),
                "val_folds": tuple(sorted(val_events["fold"].unique())),
            }
        )
        candidate = FakeCandidate(
            inner_val_fold=spec.inner_val_fold,
            validation_auc=float(spec.inner_val_fold),
        )
        self.candidates.append(candidate)
        candidate_result = CandidateResult(
            validation_auc=candidate.validation_auc,
            validation_prauc=candidate.validation_auc / 10.0,
            val_p_hat=candidate.predict(val_events),
            predict=candidate.predict,
            model_artifact={"inner_val_fold": spec.inner_val_fold},
            scaler_artifact={"scaler": "fake"},
            scaler_metadata={"feature_names": ["feature_a"], "fitted_on_train_only": True},
            scaler_used=True,
        )
        if self.export_activations:
            candidate_result.activation_predict = (
                lambda events: np.ones((len(events), 64), dtype=float)
            )
        return candidate_result


class ClassificationRunnerTests(unittest.TestCase):
    def test_nested_runner_selects_best_inner_and_exports_selected_outputs(self) -> None:
        fake_runner = FakeModelRunner()
        task_spec = TaskSpec(
            task_name="active_passive",
            positive_label_name="active",
            negative_label_name="passive",
            passive_reps=(1,),
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_config = RunConfig(
                feature_type="handcrafted",
                model_names=("fake_model",),
                output_root=Path(tmp_dir),
            )
            selected = run_nested_classification(
                _manifest(),
                _participant_folds(),
                task_spec,
                run_config,
                model_runners={"fake_model": fake_runner},
            )

            self.assertEqual(len(fake_runner.fit_calls), 20)
            self.assertEqual(set(selected["outer_test_fold"]), {0, 1, 2, 3, 4})
            selected_by_outer = dict(
                zip(selected["outer_test_fold"], selected["selected_inner_val_fold"])
            )
            self.assertEqual(selected_by_outer, {0: 4, 1: 4, 2: 4, 3: 4, 4: 3})
            metadata_path = (
                Path(tmp_dir)
                / "active_passive"
                / "handcrafted"
                / "fake_model"
                / "rep_01"
                / "outer_fold_0"
                / "metadata.json"
            )
            test_predictions_path = metadata_path.parent / "test_predictions.csv"
            model_path = metadata_path.parent / "model.joblib"
            scaler_path = metadata_path.parent / "scaler.joblib"
            metrics_path = metadata_path.parent / "metrics.csv"
            activation_paths = list(metadata_path.parent.glob("activations_*.npz"))
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            predictions = pd.read_csv(test_predictions_path)
            metrics = pd.read_csv(metrics_path)
            model_exists = model_path.is_file()
            scaler_exists = scaler_path.is_file()
            metrics_exists = metrics_path.is_file()

        self.assertEqual(metadata["outer_test_fold"], 0)
        self.assertEqual(metadata["selected_inner_val_fold"], 4)
        self.assertEqual(metadata["train_folds"], [1, 2, 3])
        self.assertEqual(metadata["val_fold"], 4)
        self.assertEqual(metadata["test_fold"], 0)
        self.assertEqual(
            metadata["scaler_policy"]["scaler_metadata"],
            {"feature_names": ["feature_a"], "fitted_on_train_only": True},
        )
        self.assertTrue(model_exists)
        self.assertTrue(scaler_exists)
        self.assertTrue(metrics_exists)
        self.assertEqual(activation_paths, [])
        self.assertEqual(set(metrics["split"]), {"val", "test"})
        self.assertIn("tb_status", predictions.columns)
        self.assertEqual(predictions["tb_status"].tolist(), [0, 1])

    def test_nested_runner_exports_selected_candidate_activations_and_metadata(
        self,
    ) -> None:
        fake_runner = FakeModelRunner(export_activations=True)
        required_metadata_columns = {
            "tb_status",
            "cough_mode",
            "sampling_design",
            "longitudinal_rep",
            "split",
            "p_hat",
            "outer_test_fold",
            "selected_inner_val_fold",
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_nested_classification(
                _manifest(),
                _participant_folds(),
                TaskSpec(
                    task_name="active_passive",
                    positive_label_name="active",
                    negative_label_name="passive",
                    passive_reps=(1,),
                ),
                RunConfig(
                    feature_type="handcrafted",
                    model_names=("fake_model",),
                    output_root=Path(tmp_dir),
                    outer_folds=(0,),
                ),
                model_runners={"fake_model": fake_runner},
            )
            output_dir = (
                Path(tmp_dir)
                / "active_passive"
                / "handcrafted"
                / "fake_model"
                / "rep_01"
                / "outer_fold_0"
            )
            activation_data = {
                split: np.load(output_dir / f"activations_{split}.npz")[
                    "activations"
                ]
                for split in ("train", "val", "test")
            }
            activation_metadata = {
                split: pd.read_csv(output_dir / f"activations_{split}_metadata.csv")
                for split in ("train", "val", "test")
            }

        self.assertEqual(activation_data["train"].shape, (6, 64))
        self.assertEqual(activation_data["val"].shape, (2, 64))
        self.assertEqual(activation_data["test"].shape, (2, 64))
        for split, metadata in activation_metadata.items():
            self.assertTrue(required_metadata_columns.issubset(metadata.columns))
            self.assertEqual(len(metadata), activation_data[split].shape[0])
            self.assertEqual(set(metadata["split"]), {split})
            self.assertEqual(set(metadata["outer_test_fold"]), {0})
            self.assertEqual(set(metadata["selected_inner_val_fold"]), {4})
            self.assertTrue(np.isfinite(metadata["p_hat"]).all())

    def test_nested_runner_trains_only_train_val_and_tests_only_selected_candidate(
        self,
    ) -> None:
        fake_runner = FakeModelRunner()

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_nested_classification(
                _manifest(),
                _participant_folds(),
                TaskSpec(
                    task_name="active_passive",
                    positive_label_name="active",
                    negative_label_name="passive",
                    passive_reps=(1,),
                ),
                RunConfig(
                    feature_type="handcrafted",
                    model_names=("fake_model",),
                    output_root=Path(tmp_dir),
                ),
                model_runners={"fake_model": fake_runner},
            )

        self.assertTrue(
            all(call["train_splits"] == {"train"} for call in fake_runner.fit_calls)
        )
        self.assertTrue(
            all(call["val_splits"] == {"val"} for call in fake_runner.fit_calls)
        )
        predicted_on_test = [
            candidate
            for candidate in fake_runner.candidates
            if ["test", "test"] in candidate.predict_calls
        ]
        self.assertEqual(len(predicted_on_test), 5)
        predicted_on_train = [
            candidate
            for candidate in fake_runner.candidates
            if ["train"] * 6 in candidate.predict_calls
        ]
        self.assertEqual(predicted_on_train, [])


if __name__ == "__main__":
    unittest.main()
