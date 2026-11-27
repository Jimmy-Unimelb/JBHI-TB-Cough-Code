from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = PROJECT_ROOT / "scripts" / "run_tb_non_tb_classification_pipeline.py"
AUGMENTED_CLI_PATH = (
    PROJECT_ROOT / "scripts" / "run_tb_non_tb_augmented_classification_pipeline.py"
)


def _participant_ids() -> list[str]:
    return [f"P{index:03d}" for index in range(10)]


def _write_folds(tmp_path: Path, *, omit_last: bool = False) -> Path:
    ids = _participant_ids()
    if omit_last:
        ids = ids[:-1]
    path = tmp_path / "participant_folds.csv"
    pd.DataFrame(
        {
            "ID": ids,
            "fold": [index % 5 for index in range(len(ids))],
        }
    ).to_csv(path, index=False)
    return path


def _event_rows(prefix: str, *, label_offset: int = 0) -> list[dict[str, object]]:
    rows = []
    for index, participant_id in enumerate(_participant_ids()):
        rows.append(
            {
                "ID": participant_id,
                "filename": f"{prefix}-{index}.wav",
                "label": (index + label_offset) % 2,
                "sound_prediction_score": 0.5 + index * 0.01,
            }
        )
    return rows


def _write_event_table(tmp_path: Path, filename: str, prefix: str) -> Path:
    path = tmp_path / filename
    pd.DataFrame(_event_rows(prefix)).to_excel(path, index=False)
    return path


def _write_features(
    tmp_path: Path,
    prefixes: list[str],
    *,
    filename: str = "features.csv",
    feature_offset: float = 0.0,
) -> Path:
    path = tmp_path / filename
    rows = []
    for prefix in prefixes:
        for index, participant_id in enumerate(_participant_ids()):
            rows.append(
                {
                    "ID": participant_id,
                    "filename": f"{prefix}-{index}.wav",
                    "path": f"/synthetic/{prefix}-{index}.wav",
                    "feature_1": index + feature_offset + 0.1,
                    "feature_2": index + feature_offset + 0.2,
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _write_embedding_features(
    tmp_path: Path,
    prefixes: list[str],
    *,
    filename: str = "embedding_features.csv",
    embedding_dir_name: str = "embeddings",
    value_offset: float = 0.0,
    stale_tb_metadata: bool = False,
) -> Path:
    embedding_dir = tmp_path / embedding_dir_name
    embedding_dir.mkdir()
    path = tmp_path / filename
    rows = []
    for prefix in prefixes:
        for index, participant_id in enumerate(_participant_ids()):
            embedding_path = embedding_dir / f"{prefix}-{index}.npy"
            label = index % 2
            np.save(
                embedding_path,
                np.array(
                    [
                        float(label) + value_offset,
                        float(index) + value_offset,
                        float(index % 5) + value_offset,
                    ],
                    dtype=float,
                ),
            )
            row = {
                "ID": participant_id,
                "filename": f"{prefix}-{index}.wav",
                "path": f"/synthetic/{prefix}-{index}.wav",
                "embedding_path": str(embedding_path),
            }
            if stale_tb_metadata:
                row["sampling_design"] = "stale"
                row["longitudinal_rep"] = 99
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _write_92_handcrafted_features(tmp_path: Path, prefixes: list[str]) -> Path:
    path = tmp_path / "handcrafted_92.csv"
    feature_columns = [f"feature_{index:02d}" for index in range(92)]
    rows = []
    for prefix in prefixes:
        for index, participant_id in enumerate(_participant_ids()):
            row = {
                "ID": participant_id,
                "filename": f"{prefix}-{index}.wav",
                "path": f"/synthetic/{prefix}-{index}.wav",
                "label": index % 2,
            }
            row.update(
                {
                    column: float(index + column_index / 100.0)
                    for column_index, column in enumerate(feature_columns)
                }
            )
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CLI_PATH), *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _run_augmented_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(AUGMENTED_CLI_PATH), *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


class TbClassificationCLITests(unittest.TestCase):
    def test_help_succeeds_and_documents_tb_tasks_and_default_output_root(self) -> None:
        result = _run_cli(["--help"])

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("solicited_tb_non_tb_8", result.stdout)
        self.assertIn("longitudinal_tb_non_tb_8", result.stdout)
        self.assertIn("longitudinal_tb_non_tb_272", result.stdout)
        self.assertIn("--longitudinal-reps", result.stdout)
        self.assertIn("--solicited-input", result.stdout)
        self.assertIn("--longitudinal-inputs", result.stdout)
        self.assertIn("--longitudinal-272-input", result.stdout)
        self.assertIn("--class-weighting", result.stdout)
        self.assertIn("outputs/tb_non_tb_classification", result.stdout)

    def test_solicited_dry_run_prints_counts_and_does_not_create_output_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            solicited_path = _write_event_table(tmp_path, "solicited.xlsx", "solicited")
            folds_path = _write_folds(tmp_path)
            features_path = _write_features(tmp_path, ["solicited"])
            output_root = tmp_path / "tb_outputs"

            result = _run_cli(
                [
                    "--task",
                    "solicited_tb_non_tb_8",
                    "--feature-type",
                    "handcrafted",
                    "--models",
                    "lr",
                    "custom_model",
                    "--solicited-input",
                    str(solicited_path),
                    "--participant-folds",
                    str(folds_path),
                    "--feature-metadata",
                    str(features_path),
                    "--output-root",
                    str(output_root),
                    "--dry-run",
                    "--class-weighting",
                    "balanced",
                ]
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(output_root.exists())

        self.assertIn("Dry run: no training executed", result.stdout)
        self.assertIn("Task: solicited_tb_non_tb_8", result.stdout)
        self.assertIn("Feature type: handcrafted", result.stdout)
        self.assertIn("Models: lr, custom_model", result.stdout)
        self.assertIn("Class weighting: balanced", result.stdout)
        self.assertIn("Participants: 10", result.stdout)
        self.assertIn("Events: 10", result.stdout)
        self.assertIn("Matched feature rows: 10", result.stdout)
        self.assertIn("Matched participants: 10", result.stdout)
        self.assertIn("Feature dimensions: 2", result.stdout)
        self.assertIn("TB/non-TB event counts", result.stdout)
        self.assertIn("  non-TB: 5", result.stdout)
        self.assertIn("  TB: 5", result.stdout)
        self.assertIn("TB/non-TB participant counts", result.stdout)
        self.assertIn("Cough mode counts", result.stdout)
        self.assertIn("  solicited: 10", result.stdout)
        self.assertIn("Sampling design counts", result.stdout)
        self.assertIn("  solicited_8: 10", result.stdout)
        self.assertIn("Longitudinal rep counts", result.stdout)
        self.assertIn("  0: 10", result.stdout)
        self.assertIn("Fold assignment: PASS", result.stdout)
        self.assertIn("Leakage check: PASS", result.stdout)

    def test_augmented_solicited_dry_run_reports_train_only_augmentation_policy(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            solicited_path = _write_event_table(tmp_path, "solicited.xlsx", "solicited")
            folds_path = _write_folds(tmp_path)
            original_features_path = _write_features(
                tmp_path,
                ["solicited"],
                filename="original_features.csv",
            )
            augmented_features_path = _write_features(
                tmp_path,
                ["solicited"],
                filename="augmented_features.csv",
                feature_offset=100.0,
            )
            output_root = tmp_path / "tb_outputs"

            result = _run_augmented_cli(
                [
                    "--task",
                    "solicited_tb_non_tb_8",
                    "--feature-type",
                    "handcrafted",
                    "--models",
                    "lr",
                    "--outer-folds",
                    "0",
                    "--solicited-input",
                    str(solicited_path),
                    "--participant-folds",
                    str(folds_path),
                    "--feature-metadata",
                    str(original_features_path),
                    "--augmented-feature-metadata",
                    str(augmented_features_path),
                    "--augmentation-name",
                    "noise",
                    "--output-root",
                    str(output_root),
                    "--dry-run",
                ]
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(output_root.exists())

        self.assertIn("Augmented dry run: no training executed", result.stdout)
        self.assertIn("Task: solicited_tb_non_tb_8", result.stdout)
        self.assertIn("Augmentation: noise", result.stdout)
        self.assertIn("Original matched feature rows: 10", result.stdout)
        self.assertIn("Augmented matched feature rows: 10", result.stdout)
        self.assertIn(
            "Train rows per nested split: 12-12 original+augmented",
            result.stdout,
        )
        self.assertIn(
            "Validation rows per nested split: 2-2 original only",
            result.stdout,
        )
        self.assertIn("Test rows per nested split: 2-2 original only", result.stdout)
        self.assertIn("Leakage check: PASS", result.stdout)

    def test_augmented_embedding_lr_training_adds_augmented_rows_to_train_only(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            solicited_path = _write_event_table(tmp_path, "solicited.xlsx", "solicited")
            folds_path = _write_folds(tmp_path)
            original_features_path = _write_embedding_features(
                tmp_path,
                ["solicited"],
                filename="original_embedding_features.csv",
                embedding_dir_name="original_embeddings",
            )
            augmented_features_path = _write_embedding_features(
                tmp_path,
                ["solicited"],
                filename="augmented_embedding_features.csv",
                embedding_dir_name="augmented_embeddings",
                value_offset=10.0,
            )
            output_root = tmp_path / "tb_outputs"

            result = _run_augmented_cli(
                [
                    "--task",
                    "solicited_tb_non_tb_8",
                    "--feature-type",
                    "wav2vec",
                    "--models",
                    "lr",
                    "--outer-folds",
                    "0",
                    "--solicited-input",
                    str(solicited_path),
                    "--participant-folds",
                    str(folds_path),
                    "--feature-metadata",
                    str(original_features_path),
                    "--augmented-feature-metadata",
                    str(augmented_features_path),
                    "--augmentation-name",
                    "noise",
                    "--output-root",
                    str(output_root),
                ]
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Training complete: selected models=1", result.stdout)
            scaler_paths = list(output_root.rglob("scaler.joblib"))
            val_prediction_paths = list(output_root.rglob("val_predictions.csv"))
            test_prediction_paths = list(output_root.rglob("test_predictions.csv"))
            self.assertEqual(len(scaler_paths), 1)
            self.assertEqual(len(val_prediction_paths), 1)
            self.assertEqual(len(test_prediction_paths), 1)
            scaler = joblib.load(scaler_paths[0])
            val_predictions = pd.read_csv(val_prediction_paths[0])
            test_predictions = pd.read_csv(test_prediction_paths[0])

        self.assertEqual(int(scaler.n_samples_seen_), 12)
        self.assertEqual(len(val_predictions), 2)
        self.assertEqual(len(test_predictions), 2)

    def test_longitudinal_8_dry_run_with_one_rep_prints_rep_info(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            longitudinal_path = _write_event_table(
                tmp_path, "longitudinal_rep01.xlsx", "longitudinal-r1"
            )
            folds_path = _write_folds(tmp_path)
            features_path = _write_features(tmp_path, ["longitudinal-r1"])
            output_root = tmp_path / "tb_outputs"

            result = _run_cli(
                [
                    "--task",
                    "longitudinal_tb_non_tb_8",
                    "--feature-type",
                    "handcrafted",
                    "--models",
                    "lr",
                    "--longitudinal-reps",
                    "1",
                    "--longitudinal-inputs",
                    str(longitudinal_path),
                    "--participant-folds",
                    str(folds_path),
                    "--feature-metadata",
                    str(features_path),
                    "--output-root",
                    str(output_root),
                    "--dry-run",
                ]
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Task: longitudinal_tb_non_tb_8", result.stdout)
        self.assertIn("Cough mode counts", result.stdout)
        self.assertIn("  longitudinal: 10", result.stdout)
        self.assertIn("Sampling design counts", result.stdout)
        self.assertIn("  longitudinal_8: 10", result.stdout)
        self.assertIn("Longitudinal rep counts", result.stdout)
        self.assertIn("  1: 10", result.stdout)
        self.assertIn("Leakage check: PASS", result.stdout)

    def test_longitudinal_272_dry_run_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            longitudinal_path = _write_event_table(
                tmp_path, "longitudinal_272.xlsx", "longitudinal-272"
            )
            folds_path = _write_folds(tmp_path)
            features_path = _write_features(tmp_path, ["longitudinal-272"])
            output_root = tmp_path / "tb_outputs"

            result = _run_cli(
                [
                    "--task",
                    "longitudinal_tb_non_tb_272",
                    "--feature-type",
                    "handcrafted",
                    "--models",
                    "lr",
                    "--longitudinal-272-input",
                    str(longitudinal_path),
                    "--participant-folds",
                    str(folds_path),
                    "--feature-metadata",
                    str(features_path),
                    "--output-root",
                    str(output_root),
                    "--dry-run",
                ]
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Task: longitudinal_tb_non_tb_272", result.stdout)
        self.assertIn("Events: 10", result.stdout)
        self.assertIn("  longitudinal_272: 10", result.stdout)
        self.assertIn("  0: 10", result.stdout)
        self.assertIn("Fold assignment: PASS", result.stdout)
        self.assertIn("Leakage check: PASS", result.stdout)

    def test_longitudinal_custom_k_dry_run_uses_task_specific_sampling_design(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            longitudinal_path = _write_event_table(
                tmp_path, "lo_paired_50.xlsx", "longitudinal-50"
            )
            folds_path = _write_folds(tmp_path)
            features_path = _write_features(tmp_path, ["longitudinal-50"])
            output_root = tmp_path / "tb_outputs"

            result = _run_cli(
                [
                    "--task",
                    "longitudinal_tb_non_tb_50",
                    "--feature-type",
                    "handcrafted",
                    "--models",
                    "lr",
                    "--longitudinal-k-input",
                    str(longitudinal_path),
                    "--participant-folds",
                    str(folds_path),
                    "--feature-metadata",
                    str(features_path),
                    "--output-root",
                    str(output_root),
                    "--dry-run",
                ]
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Task: longitudinal_tb_non_tb_50", result.stdout)
        self.assertIn("Events: 10", result.stdout)
        self.assertIn("  longitudinal_50: 10", result.stdout)
        self.assertIn("  0: 10", result.stdout)
        self.assertIn("Fold assignment: PASS", result.stdout)
        self.assertIn("Leakage check: PASS", result.stdout)

    def test_longitudinal_custom_k_dry_run_accepts_rep_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            longitudinal_paths = [
                _write_event_table(
                    tmp_path,
                    f"lo_paired_50_rep{rep:02d}.xlsx",
                    f"longitudinal-50-r{rep}",
                )
                for rep in range(1, 6)
            ]
            folds_path = _write_folds(tmp_path)
            features_path = _write_features(
                tmp_path,
                [f"longitudinal-50-r{rep}" for rep in range(1, 6)],
            )
            output_root = tmp_path / "tb_outputs"

            result = _run_cli(
                [
                    "--task",
                    "longitudinal_tb_non_tb_50",
                    "--feature-type",
                    "handcrafted",
                    "--models",
                    "lr",
                    "--longitudinal-reps",
                    "1",
                    "2",
                    "3",
                    "4",
                    "5",
                    "--longitudinal-inputs",
                    *[str(path) for path in longitudinal_paths],
                    "--participant-folds",
                    str(folds_path),
                    "--feature-metadata",
                    str(features_path),
                    "--output-root",
                    str(output_root),
                    "--dry-run",
                ]
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Task: longitudinal_tb_non_tb_50", result.stdout)
        self.assertIn("Events: 50", result.stdout)
        self.assertIn("  longitudinal_50: 50", result.stdout)
        self.assertIn("Longitudinal rep counts", result.stdout)
        for rep in range(1, 6):
            self.assertIn(f"  {rep}: 10", result.stdout)
        self.assertIn("Fold assignment: PASS", result.stdout)
        self.assertIn("Leakage check: PASS", result.stdout)

    def test_existing_output_root_rejected_without_overwrite_and_allowed_with_overwrite(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            solicited_path = _write_event_table(tmp_path, "solicited.xlsx", "solicited")
            folds_path = _write_folds(tmp_path)
            features_path = _write_features(tmp_path, ["solicited"])
            output_root = tmp_path / "existing"
            output_root.mkdir()
            command = [
                "--task",
                "solicited_tb_non_tb_8",
                "--feature-type",
                "handcrafted",
                "--models",
                "lr",
                "--solicited-input",
                str(solicited_path),
                "--participant-folds",
                str(folds_path),
                "--feature-metadata",
                str(features_path),
                "--output-root",
                str(output_root),
                "--dry-run",
            ]

            blocked = _run_cli(command)
            allowed = _run_cli([*command, "--overwrite"])

        self.assertNotEqual(blocked.returncode, 0)
        self.assertIn("Output root already exists", blocked.stderr)
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        self.assertIn("Dry run: no training executed", allowed.stdout)

    def test_missing_fold_assignment_causes_nonzero_exit_and_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            solicited_path = _write_event_table(tmp_path, "solicited.xlsx", "solicited")
            folds_path = _write_folds(tmp_path, omit_last=True)
            features_path = _write_features(tmp_path, ["solicited"])
            output_root = tmp_path / "tb_outputs"

            result = _run_cli(
                [
                    "--task",
                    "solicited_tb_non_tb_8",
                    "--feature-type",
                    "handcrafted",
                    "--models",
                    "lr",
                    "--solicited-input",
                    str(solicited_path),
                    "--participant-folds",
                    str(folds_path),
                    "--feature-metadata",
                    str(features_path),
                    "--output-root",
                    str(output_root),
                    "--dry-run",
                ]
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing fold assignments", result.stderr)

    def test_longitudinal_8_embedding_lr_training_writes_predictions_with_tb_metadata(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            longitudinal_path = _write_event_table(
                tmp_path, "longitudinal_rep01.xlsx", "longitudinal-r1"
            )
            folds_path = _write_folds(tmp_path)
            features_path = _write_embedding_features(tmp_path, ["longitudinal-r1"])
            output_root = tmp_path / "tb_outputs"

            result = _run_cli(
                [
                    "--task",
                    "longitudinal_tb_non_tb_8",
                    "--feature-type",
                    "wav2vec",
                    "--models",
                    "lr",
                    "--longitudinal-reps",
                    "1",
                    "--outer-folds",
                    "0",
                    "--longitudinal-inputs",
                    str(longitudinal_path),
                    "--participant-folds",
                    str(folds_path),
                    "--feature-metadata",
                    str(features_path),
                    "--output-root",
                    str(output_root),
                ]
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Training complete: selected models=1", result.stdout)
            prediction_paths = list(output_root.rglob("test_predictions.csv"))
            metrics_paths = list(output_root.rglob("metrics.csv"))
            self.assertEqual(len(prediction_paths), 1)
            self.assertEqual(len(metrics_paths), 1)
            predictions_path = prediction_paths[0]
            predictions = pd.read_csv(predictions_path)

        self.assertIn(
            (
                "longitudinal_tb_non_tb_8/rep_01/wav2vec/"
                "logistic_regression/outer_fold_0"
            ),
            predictions_path.as_posix(),
        )
        self.assertEqual(set(predictions["cough_mode"]), {"longitudinal"})
        self.assertEqual(set(predictions["sampling_design"]), {"longitudinal_8"})
        self.assertEqual(set(predictions["longitudinal_rep"]), {1})
        self.assertTrue(set(predictions["y_true"]).issubset({0, 1}))
        self.assertTrue(np.isfinite(predictions["p_hat"]).all())

    def test_longitudinal_embedding_training_can_use_matrix_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            longitudinal_path = _write_event_table(
                tmp_path, "longitudinal_rep01.xlsx", "longitudinal-r1"
            )
            folds_path = _write_folds(tmp_path)
            features_path = _write_embedding_features(tmp_path, ["longitudinal-r1"])
            output_root = tmp_path / "tb_outputs"
            cache_root = tmp_path / "matrix_cache"

            result = _run_cli(
                [
                    "--task",
                    "longitudinal_tb_non_tb_8",
                    "--feature-type",
                    "wav2vec",
                    "--models",
                    "lr",
                    "--longitudinal-reps",
                    "1",
                    "--outer-folds",
                    "0",
                    "--longitudinal-inputs",
                    str(longitudinal_path),
                    "--participant-folds",
                    str(folds_path),
                    "--feature-metadata",
                    str(features_path),
                    "--output-root",
                    str(output_root),
                    "--matrix-cache-root",
                    str(cache_root),
                ]
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Embedding matrix cache:", result.stdout)
            prediction_paths = list(output_root.rglob("test_predictions.csv"))
            self.assertEqual(len(prediction_paths), 1)
            predictions = pd.read_csv(prediction_paths[0])
            matrix_path = (
                cache_root
                / "longitudinal_tb_non_tb_8"
                / "wav2vec"
                / "matrix.npy"
            )
            cached_matrix = np.load(matrix_path, mmap_mode="r")
            self.assertEqual(cached_matrix.shape, (10, 3))

        self.assertTrue(np.isfinite(predictions["p_hat"]).all())

    def test_longitudinal_8_embedding_lr_training_overrides_stale_feature_tb_metadata(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            longitudinal_path = _write_event_table(
                tmp_path, "longitudinal_rep01.xlsx", "longitudinal-r1"
            )
            folds_path = _write_folds(tmp_path)
            features_path = _write_embedding_features(
                tmp_path,
                ["longitudinal-r1"],
                stale_tb_metadata=True,
            )
            output_root = tmp_path / "tb_outputs"

            result = _run_cli(
                [
                    "--task",
                    "longitudinal_tb_non_tb_8",
                    "--feature-type",
                    "wav2vec",
                    "--models",
                    "lr",
                    "--longitudinal-reps",
                    "1",
                    "--outer-folds",
                    "0",
                    "--longitudinal-inputs",
                    str(longitudinal_path),
                    "--participant-folds",
                    str(folds_path),
                    "--feature-metadata",
                    str(features_path),
                    "--output-root",
                    str(output_root),
                ]
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            prediction_paths = list(output_root.rglob("test_predictions.csv"))
            self.assertEqual(len(prediction_paths), 1)
            predictions = pd.read_csv(prediction_paths[0])

        self.assertEqual(set(predictions["sampling_design"]), {"longitudinal_8"})
        self.assertEqual(set(predictions["longitudinal_rep"]), {1})

    def test_fused_embedding_handcrafted_dry_run_reports_combined_dimension(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            longitudinal_path = _write_event_table(
                tmp_path, "longitudinal_rep01.xlsx", "longitudinal-r1"
            )
            folds_path = _write_folds(tmp_path)
            embedding_features_path = _write_embedding_features(tmp_path, ["longitudinal-r1"])
            handcrafted_features_path = _write_92_handcrafted_features(
                tmp_path,
                ["longitudinal-r1"],
            )
            output_root = tmp_path / "tb_outputs"

            result = _run_cli(
                [
                    "--task",
                    "longitudinal_tb_non_tb_8",
                    "--feature-type",
                    "wav2vec_handcrafted",
                    "--models",
                    "mlp",
                    "--longitudinal-reps",
                    "1",
                    "--longitudinal-inputs",
                    str(longitudinal_path),
                    "--participant-folds",
                    str(folds_path),
                    "--feature-metadata",
                    str(embedding_features_path),
                    str(handcrafted_features_path),
                    "--output-root",
                    str(output_root),
                    "--dry-run",
                ]
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Feature type: wav2vec_handcrafted", result.stdout)
        self.assertIn("Feature dimensions: 95", result.stdout)
        self.assertIn("Leakage check: PASS", result.stdout)

    def test_fused_embedding_handcrafted_mlp_training_writes_activation_outputs(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            longitudinal_path = _write_event_table(
                tmp_path, "longitudinal_rep01.xlsx", "longitudinal-r1"
            )
            folds_path = _write_folds(tmp_path)
            embedding_features_path = _write_embedding_features(tmp_path, ["longitudinal-r1"])
            handcrafted_features_path = _write_92_handcrafted_features(
                tmp_path,
                ["longitudinal-r1"],
            )
            output_root = tmp_path / "tb_outputs"

            result = _run_cli(
                [
                    "--task",
                    "longitudinal_tb_non_tb_8",
                    "--feature-type",
                    "wav2vec_handcrafted",
                    "--models",
                    "mlp",
                    "--longitudinal-reps",
                    "1",
                    "--outer-folds",
                    "0",
                    "--longitudinal-inputs",
                    str(longitudinal_path),
                    "--participant-folds",
                    str(folds_path),
                    "--feature-metadata",
                    str(embedding_features_path),
                    str(handcrafted_features_path),
                    "--output-root",
                    str(output_root),
                ]
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            output_dirs = [
                path.parent
                for path in output_root.rglob("test_predictions.csv")
                if "wav2vec_handcrafted" in path.parts
            ]
            self.assertEqual(len(output_dirs), 1)
            output_dir = output_dirs[0]
            activation_data = {
                split: np.load(output_dir / f"activations_{split}.npz")[
                    "activations"
                ]
                for split in ("train", "val", "test")
            }
            metadata = pd.read_csv(output_dir / "activations_test_metadata.csv")

        self.assertIn(
            (
                "longitudinal_tb_non_tb_8/rep_01/wav2vec_handcrafted/"
                "mlp/outer_fold_0"
            ),
            output_dir.as_posix(),
        )
        self.assertEqual(activation_data["train"].shape, (6, 64))
        self.assertEqual(activation_data["val"].shape, (2, 64))
        self.assertEqual(activation_data["test"].shape, (2, 64))
        self.assertEqual(set(metadata["feature_type"]), {"wav2vec_handcrafted"})

    def test_longitudinal_8_embedding_mlp_training_writes_activation_outputs(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            longitudinal_path = _write_event_table(
                tmp_path, "longitudinal_rep01.xlsx", "longitudinal-r1"
            )
            folds_path = _write_folds(tmp_path)
            features_path = _write_embedding_features(tmp_path, ["longitudinal-r1"])
            output_root = tmp_path / "tb_outputs"

            result = _run_cli(
                [
                    "--task",
                    "longitudinal_tb_non_tb_8",
                    "--feature-type",
                    "wav2vec",
                    "--models",
                    "mlp",
                    "--longitudinal-reps",
                    "1",
                    "--outer-folds",
                    "0",
                    "--longitudinal-inputs",
                    str(longitudinal_path),
                    "--participant-folds",
                    str(folds_path),
                    "--feature-metadata",
                    str(features_path),
                    "--output-root",
                    str(output_root),
                ]
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            output_dirs = [
                path.parent
                for path in output_root.rglob("test_predictions.csv")
                if "mlp" in path.parts
            ]
            self.assertEqual(len(output_dirs), 1)
            output_dir = output_dirs[0]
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
            self.assertEqual(len(metadata), activation_data[split].shape[0])
            self.assertEqual(set(metadata["split"]), {split})
            self.assertIn("p_hat", metadata.columns)
            self.assertIn("sampling_design", metadata.columns)
            self.assertIn("longitudinal_rep", metadata.columns)

    def test_duplicate_model_aliases_fail_before_creating_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            longitudinal_path = _write_event_table(
                tmp_path, "longitudinal_rep01.xlsx", "longitudinal-r1"
            )
            folds_path = _write_folds(tmp_path)
            features_path = _write_embedding_features(tmp_path, ["longitudinal-r1"])
            output_root = tmp_path / "tb_outputs"

            result = _run_cli(
                [
                    "--task",
                    "longitudinal_tb_non_tb_8",
                    "--feature-type",
                    "wav2vec",
                    "--models",
                    "lr",
                    "logistic_regression",
                    "--longitudinal-reps",
                    "1",
                    "--outer-folds",
                    "0",
                    "--longitudinal-inputs",
                    str(longitudinal_path),
                    "--participant-folds",
                    str(folds_path),
                    "--feature-metadata",
                    str(features_path),
                    "--output-root",
                    str(output_root),
                ]
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("duplicate model", result.stderr.lower())
            self.assertFalse(output_root.exists())


if __name__ == "__main__":
    unittest.main()
