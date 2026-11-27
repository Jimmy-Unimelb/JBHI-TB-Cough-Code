from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.datasets.classification_dataset import (
    ACTIVE_LABEL,
    PASSIVE_LABEL,
    align_manifest_to_features,
    build_active_passive_manifest,
    event_stem,
    read_event_table,
    read_feature_metadata,
)


def _sampled_events(
    ids: list[str],
    filenames: list[str],
    labels: list[int],
    scores: list[float],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ID": ids,
            "filename": filenames,
            "label": labels,
            "sound_prediction_score": scores,
        }
    )


def _manifest() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ID": ["P001", "P002"],
            "filename": ["active-one.npy", "passive-two.npy"],
            "event_stem": ["active-one", "passive-two"],
            "cough_mode": ["active", "passive"],
            "tb_status": [1, 0],
            "sound_prediction_score": [0.91, 0.82],
            "y_true": [ACTIVE_LABEL, PASSIVE_LABEL],
            "passive_rep": [1, 1],
        }
    )


class ClassificationDatasetTests(unittest.TestCase):
    def test_event_stem_strips_extension_and_directories(self) -> None:
        self.assertEqual(event_stem("nested/cough-001.npy"), "cough-001")
        self.assertEqual(event_stem(Path("audio/cough-002.wav")), "cough-002")

    def test_read_event_table_reads_excel(self) -> None:
        table = _sampled_events(["P001"], ["a.npy"], [1], [0.91])

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "events.xlsx"
            table.to_excel(path, index=False)

            result = read_event_table(path)

        pd.testing.assert_frame_equal(result, table)

    def test_build_active_passive_manifest_preserves_metadata_and_labels(self) -> None:
        active = _sampled_events(
            ["P001", "P002"],
            ["active-one.npy", "active-two.npy"],
            [1, 0],
            [0.91, 0.82],
        )
        passive = _sampled_events(
            ["P001", "P003"],
            ["passive-one.npy", "passive-three.npy"],
            [1, 0],
            [0.77, 0.63],
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            active_path = Path(tmp_dir) / "active.xlsx"
            passive_path = Path(tmp_dir) / "passive.xlsx"
            active.to_excel(active_path, index=False)
            passive.to_excel(passive_path, index=False)

            manifest = build_active_passive_manifest(
                active_path,
                passive_path,
                passive_rep=3,
            )

        self.assertEqual(
            list(manifest.columns),
            [
                "ID",
                "filename",
                "event_stem",
                "cough_mode",
                "tb_status",
                "sound_prediction_score",
                "y_true",
                "passive_rep",
            ],
        )
        self.assertEqual(
            manifest[["ID", "event_stem", "cough_mode", "tb_status", "y_true"]]
            .to_dict("records"),
            [
                {
                    "ID": "P001",
                    "event_stem": "active-one",
                    "cough_mode": "active",
                    "tb_status": 1,
                    "y_true": ACTIVE_LABEL,
                },
                {
                    "ID": "P002",
                    "event_stem": "active-two",
                    "cough_mode": "active",
                    "tb_status": 0,
                    "y_true": ACTIVE_LABEL,
                },
                {
                    "ID": "P001",
                    "event_stem": "passive-one",
                    "cough_mode": "passive",
                    "tb_status": 1,
                    "y_true": PASSIVE_LABEL,
                },
                {
                    "ID": "P003",
                    "event_stem": "passive-three",
                    "cough_mode": "passive",
                    "tb_status": 0,
                    "y_true": PASSIVE_LABEL,
                },
            ],
        )
        self.assertEqual(manifest["passive_rep"].tolist(), [3, 3, 3, 3])
        self.assertEqual(
            manifest["sound_prediction_score"].tolist(),
            [0.91, 0.82, 0.77, 0.63],
        )

    def test_build_active_passive_manifest_rejects_missing_required_columns(self) -> None:
        active = _sampled_events(["P001"], ["a.npy"], [1], [0.91]).drop(
            columns=["sound_prediction_score"]
        )
        passive = _sampled_events(["P002"], ["b.npy"], [0], [0.82])

        with tempfile.TemporaryDirectory() as tmp_dir:
            active_path = Path(tmp_dir) / "active.xlsx"
            passive_path = Path(tmp_dir) / "passive.xlsx"
            active.to_excel(active_path, index=False)
            passive.to_excel(passive_path, index=False)

            with self.assertRaisesRegex(ValueError, "missing required columns"):
                build_active_passive_manifest(active_path, passive_path, passive_rep=1)

    def test_build_active_passive_manifest_rejects_duplicate_event_keys(self) -> None:
        active = _sampled_events(
            ["P001", "P001"],
            ["same.npy", "same.wav"],
            [1, 1],
            [0.91, 0.88],
        )
        passive = _sampled_events(["P002"], ["same.npy"], [0], [0.82])

        with tempfile.TemporaryDirectory() as tmp_dir:
            active_path = Path(tmp_dir) / "active.xlsx"
            passive_path = Path(tmp_dir) / "passive.xlsx"
            active.to_excel(active_path, index=False)
            passive.to_excel(passive_path, index=False)

            with self.assertRaisesRegex(ValueError, "duplicate"):
                build_active_passive_manifest(active_path, passive_path, passive_rep=1)

    def test_read_feature_metadata_reads_csv(self) -> None:
        table = pd.DataFrame(
            {
                "ID": ["P001"],
                "filename": ["active-one.wav"],
                "path": ["/audio/active-one.wav"],
                "label": [1],
                "feature_a": [0.1],
            }
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "features.csv"
            table.to_csv(path, index=False)

            result = read_feature_metadata(path)

        pd.testing.assert_frame_equal(result, table)

    def test_align_manifest_to_handcrafted_features_by_id_and_event_stem(self) -> None:
        manifest = _manifest()
        feature_metadata = pd.DataFrame(
            {
                "ID": ["P001", "P002"],
                "filename": ["active-one.wav", "passive-two.wav"],
                "path": ["/audio/active-one.wav", "/audio/passive-two.wav"],
                "label": [99, 99],
                "feature_a": [0.1, 0.2],
                "feature_b": [1.1, 1.2],
            }
        )

        aligned = align_manifest_to_features(manifest, feature_metadata)

        self.assertEqual(
            list(aligned.columns),
            [
                "ID",
                "filename",
                "event_stem",
                "cough_mode",
                "tb_status",
                "sound_prediction_score",
                "y_true",
                "passive_rep",
                "path",
                "feature_a",
                "feature_b",
            ],
        )
        pd.testing.assert_frame_equal(
            aligned[manifest.columns],
            manifest,
        )
        self.assertEqual(aligned["path"].tolist(), feature_metadata["path"].tolist())
        self.assertEqual(aligned["feature_a"].tolist(), [0.1, 0.2])

    def test_align_manifest_to_embedding_metadata_supports_npy_filenames(self) -> None:
        manifest = _manifest()
        feature_metadata = pd.DataFrame(
            {
                "ID": ["P001", "P002"],
                "filename": ["active-one.npy", "passive-two.npy"],
                "path": ["/audio/active-one.wav", "/audio/passive-two.wav"],
                "label": [1, 0],
                "embedding_path": [
                    "/embeddings/active-one.npy",
                    "/embeddings/passive-two.npy",
                ],
            }
        )

        aligned = align_manifest_to_features(manifest, feature_metadata)

        self.assertEqual(
            list(aligned.columns),
            [
                "ID",
                "filename",
                "event_stem",
                "cough_mode",
                "tb_status",
                "sound_prediction_score",
                "y_true",
                "passive_rep",
                "path",
                "embedding_path",
            ],
        )
        self.assertEqual(
            aligned["embedding_path"].tolist(),
            ["/embeddings/active-one.npy", "/embeddings/passive-two.npy"],
        )

    def test_align_manifest_to_features_rejects_missing_matches(self) -> None:
        manifest = _manifest()
        feature_metadata = pd.DataFrame(
            {
                "ID": ["P001"],
                "filename": ["active-one.wav"],
                "path": ["/audio/active-one.wav"],
                "label": [1],
                "feature_a": [0.1],
            }
        )

        with self.assertRaisesRegex(ValueError, "missing feature metadata"):
            align_manifest_to_features(manifest, feature_metadata)

    def test_align_manifest_to_features_rejects_duplicate_feature_keys(self) -> None:
        manifest = _manifest()
        feature_metadata = pd.DataFrame(
            {
                "ID": ["P001", "P001", "P002"],
                "filename": ["active-one.wav", "active-one.npy", "passive-two.wav"],
                "path": [
                    "/audio/active-one.wav",
                    "/audio/active-one-duplicate.wav",
                    "/audio/passive-two.wav",
                ],
                "label": [1, 1, 0],
                "feature_a": [0.1, 0.2, 0.3],
            }
        )

        with self.assertRaisesRegex(ValueError, "duplicate feature metadata"):
            align_manifest_to_features(manifest, feature_metadata)


if __name__ == "__main__":
    unittest.main()
