from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = PROJECT_ROOT / "scripts" / "run_classification_pipeline.py"


def _write_inputs(tmp_path: Path) -> dict[str, Path]:
    active_path = tmp_path / "active.xlsx"
    passive_path = tmp_path / "passive_rep01.xlsx"
    folds_path = tmp_path / "folds.csv"
    features_path = tmp_path / "features.csv"
    pd.DataFrame(
        {
            "ID": ["P001", "P002"],
            "filename": ["active-a.npy", "active-b.npy"],
            "label": [1, 0],
            "sound_prediction_score": [0.9, 0.8],
        }
    ).to_excel(active_path, index=False)
    pd.DataFrame(
        {
            "ID": ["P001", "P002"],
            "filename": ["passive-a.npy", "passive-b.npy"],
            "label": [1, 0],
            "sound_prediction_score": [0.7, 0.6],
        }
    ).to_excel(passive_path, index=False)
    pd.DataFrame(
        {
            "ID": ["P001", "P002"],
            "fold": [0, 1],
        }
    ).to_csv(folds_path, index=False)
    pd.DataFrame(
        {
            "ID": ["P001", "P002", "P001", "P002"],
            "filename": [
                "active-a.wav",
                "active-b.wav",
                "passive-a.wav",
                "passive-b.wav",
            ],
            "path": [
                "/audio/active-a.wav",
                "/audio/active-b.wav",
                "/audio/passive-a.wav",
                "/audio/passive-b.wav",
            ],
            "feature_1": [0.1, 0.2, 0.3, 0.4],
            "feature_2": [1.1, 1.2, 1.3, 1.4],
        }
    ).to_csv(features_path, index=False)
    return {
        "active": active_path,
        "passive": passive_path,
        "folds": folds_path,
        "features": features_path,
    }


def _write_embedding_inputs(tmp_path: Path) -> dict[str, Path]:
    active_path = tmp_path / "active.xlsx"
    passive_path = tmp_path / "passive_rep01.xlsx"
    folds_path = tmp_path / "folds.csv"
    features_path = tmp_path / "embedding_features.xlsx"
    embedding_dir = tmp_path / "embeddings"
    embedding_dir.mkdir()

    ids = [f"P{index:03d}" for index in range(10)]
    folds = [index % 5 for index in range(10)]
    active_rows = []
    passive_rows = []
    feature_rows = []
    for index, participant_id in enumerate(ids):
        active_name = f"active-{index}.wav"
        passive_name = f"passive-{index}.wav"
        active_rows.append(
            {
                "ID": participant_id,
                "filename": active_name,
                "label": index % 2,
                "sound_prediction_score": 0.9,
            }
        )
        passive_rows.append(
            {
                "ID": participant_id,
                "filename": passive_name,
                "label": index % 2,
                "sound_prediction_score": 0.7,
            }
        )
        for offset, filename in [(0.0, active_name), (0.5, passive_name)]:
            embedding_path = embedding_dir / f"{Path(filename).stem}.npy"
            np.save(
                embedding_path,
                np.array(
                    [
                        index + offset,
                        index * 0.1 + offset,
                        (index % 3) + offset,
                        1.0 + offset,
                    ],
                    dtype=np.float32,
                ),
            )
            feature_rows.append(
                {
                    "ID": participant_id,
                    "filename": filename,
                    "embedding_path": str(embedding_path),
                }
            )

    pd.DataFrame(active_rows).to_excel(active_path, index=False)
    pd.DataFrame(passive_rows).to_excel(passive_path, index=False)
    pd.DataFrame({"ID": ids, "fold": folds}).to_csv(folds_path, index=False)
    pd.DataFrame(feature_rows).to_excel(features_path, index=False)
    return {
        "active": active_path,
        "passive": passive_path,
        "folds": folds_path,
        "features": features_path,
    }


class ClassificationCLITests(unittest.TestCase):
    def test_help_succeeds_and_documents_required_options_and_defaults(self) -> None:
        result = subprocess.run(
            [sys.executable, str(CLI_PATH), "--help"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0)
        for option in [
            "--task",
            "--feature-type",
            "--models",
            "--passive-reps",
            "--output-root",
            "--dry-run",
            "--overwrite",
            "--active-input",
            "--passive-inputs",
            "--participant-folds",
            "--feature-metadata",
        ]:
            self.assertIn(option, result.stdout)
        self.assertIn("2.Participant", result.stdout)
        self.assertIn("Splitting&Resample/so_paired_8.xlsx", result.stdout)
        self.assertIn("outputs/classification", result.stdout)

    def test_dry_run_validates_inputs_and_prints_counts_without_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            inputs = _write_inputs(tmp_path)
            output_root = tmp_path / "classification_dry_run"

            result = subprocess.run(
                [
                    sys.executable,
                    str(CLI_PATH),
                    "--task",
                    "active_passive",
                    "--feature-type",
                    "handcrafted",
                    "--models",
                    "lr",
                    "--passive-reps",
                    "1",
                    "--active-input",
                    str(inputs["active"]),
                    "--passive-inputs",
                    str(inputs["passive"]),
                    "--participant-folds",
                    str(inputs["folds"]),
                    "--feature-metadata",
                    str(inputs["features"]),
                    "--output-root",
                    str(output_root),
                    "--dry-run",
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Dry run: no training executed", result.stdout)
        self.assertIn("Participants: 2", result.stdout)
        self.assertIn("Events: 4", result.stdout)
        self.assertIn("Matched feature rows: 4", result.stdout)
        self.assertIn("Feature dimensions: 2", result.stdout)
        self.assertIn("Label counts:", result.stdout)
        self.assertIn("Fold counts:", result.stdout)
        self.assertFalse(output_root.exists())

    def test_cli_rejects_existing_output_root_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            inputs = _write_inputs(tmp_path)
            output_root = tmp_path / "existing_output"
            output_root.mkdir()
            command = [
                sys.executable,
                str(CLI_PATH),
                "--task",
                "active_passive",
                "--feature-type",
                "handcrafted",
                "--models",
                "lr",
                "--passive-reps",
                "1",
                "--active-input",
                str(inputs["active"]),
                "--passive-inputs",
                str(inputs["passive"]),
                "--participant-folds",
                str(inputs["folds"]),
                "--feature-metadata",
                str(inputs["features"]),
                "--output-root",
                str(output_root),
                "--dry-run",
            ]

            blocked = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            allowed = subprocess.run(
                [*command, "--overwrite"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )

        self.assertNotEqual(blocked.returncode, 0)
        self.assertIn("already exists", blocked.stderr)
        self.assertEqual(allowed.returncode, 0, allowed.stderr)

    def test_training_uses_existing_embedding_files_for_lr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            inputs = _write_embedding_inputs(tmp_path)
            output_root = tmp_path / "embedding_training"

            result = subprocess.run(
                [
                    sys.executable,
                    str(CLI_PATH),
                    "--task",
                    "active_passive",
                    "--feature-type",
                    "wav2vec",
                    "--models",
                    "lr",
                    "--passive-reps",
                    "1",
                    "--outer-folds",
                    "0",
                    "--active-input",
                    str(inputs["active"]),
                    "--passive-inputs",
                    str(inputs["passive"]),
                    "--participant-folds",
                    str(inputs["folds"]),
                    "--feature-metadata",
                    str(inputs["features"]),
                    "--output-root",
                    str(output_root),
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )

            model_files = list(output_root.rglob("model.joblib"))
            metrics_files = list(output_root.rglob("metrics.csv"))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Training complete: selected models=1", result.stdout)
        self.assertEqual(len(model_files), 1)
        self.assertEqual(len(metrics_files), 1)

    def test_embedding_mlp_training_writes_penultimate_activation_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            inputs = _write_embedding_inputs(tmp_path)
            output_root = tmp_path / "embedding_mlp_training"

            result = subprocess.run(
                [
                    sys.executable,
                    str(CLI_PATH),
                    "--task",
                    "active_passive",
                    "--feature-type",
                    "wav2vec",
                    "--models",
                    "mlp",
                    "--passive-reps",
                    "1",
                    "--outer-folds",
                    "0",
                    "--active-input",
                    str(inputs["active"]),
                    "--passive-inputs",
                    str(inputs["passive"]),
                    "--participant-folds",
                    str(inputs["folds"]),
                    "--feature-metadata",
                    str(inputs["features"]),
                    "--output-root",
                    str(output_root),
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )

            output_dir = next(output_root.rglob("outer_fold_0"))
            activation_data = {
                split: np.load(output_dir / f"activations_{split}.npz")[
                    "activations"
                ]
                for split in ["train", "val", "test"]
            }
            activation_metadata = {
                split: pd.read_csv(output_dir / f"activations_{split}_metadata.csv")
                for split in ["train", "val", "test"]
            }

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Training complete: selected models=1", result.stdout)
        self.assertEqual(activation_data["train"].shape[1], 64)
        self.assertEqual(activation_data["val"].shape[1], 64)
        self.assertEqual(activation_data["test"].shape[1], 64)
        for split, metadata in activation_metadata.items():
            self.assertEqual(len(metadata), activation_data[split].shape[0])
            self.assertIn("tb_status", metadata.columns)


if __name__ == "__main__":
    unittest.main()
