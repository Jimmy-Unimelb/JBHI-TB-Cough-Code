from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.datasets.tb_classification_dataset import build_tb_non_tb_manifest


def _sampled_events(
    ids: list[str],
    filenames: list[str],
    labels: list[object],
    scores: list[float],
    tb_status: list[object] | None = None,
) -> pd.DataFrame:
    data = {
        "ID": ids,
        "filename": filenames,
        "label": labels,
        "sound_prediction_score": scores,
    }
    if tb_status is not None:
        data["tb_status"] = tb_status
    return pd.DataFrame(data)


def _write_events(table: pd.DataFrame, tmp_dir: str, filename: str = "events.xlsx") -> Path:
    path = Path(tmp_dir) / filename
    table.to_excel(path, index=False)
    return path


class TbClassificationDatasetTests(unittest.TestCase):
    def test_build_tb_non_tb_manifest_maps_label_to_tb_target_and_solicited_metadata(
        self,
    ) -> None:
        table = _sampled_events(
            ["P001", "P002"],
            ["solicited-one.npy", "nested/solicited-two.wav"],
            [1, 0],
            [0.91, 0.82],
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = _write_events(table, tmp_dir)

            manifest = build_tb_non_tb_manifest(
                path,
                cough_mode="solicited",
                sampling_design="solicited_8",
                longitudinal_rep=0,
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
                "sampling_design",
                "longitudinal_rep",
                "passive_rep",
            ],
        )
        self.assertEqual(
            manifest.to_dict("records"),
            [
                {
                    "ID": "P001",
                    "filename": "solicited-one.npy",
                    "event_stem": "solicited-one",
                    "cough_mode": "solicited",
                    "tb_status": 1,
                    "sound_prediction_score": 0.91,
                    "y_true": 1,
                    "sampling_design": "solicited_8",
                    "longitudinal_rep": 0,
                    "passive_rep": 0,
                },
                {
                    "ID": "P002",
                    "filename": "nested/solicited-two.wav",
                    "event_stem": "solicited-two",
                    "cough_mode": "solicited",
                    "tb_status": 0,
                    "sound_prediction_score": 0.82,
                    "y_true": 0,
                    "sampling_design": "solicited_8",
                    "longitudinal_rep": 0,
                    "passive_rep": 0,
                },
            ],
        )

    def test_longitudinal_replicate_sets_longitudinal_metadata(self) -> None:
        table = _sampled_events(["P001"], ["long-one.npy"], [1], [0.91])

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = _write_events(table, tmp_dir)

            manifest = build_tb_non_tb_manifest(
                path,
                cough_mode="longitudinal",
                sampling_design="longitudinal_8",
                longitudinal_rep=1,
            )

        self.assertEqual(manifest["cough_mode"].tolist(), ["longitudinal"])
        self.assertEqual(manifest["sampling_design"].tolist(), ["longitudinal_8"])
        self.assertEqual(manifest["longitudinal_rep"].tolist(), [1])
        self.assertEqual(manifest["passive_rep"].tolist(), [1])

    def test_ambiguous_labels_are_rejected(self) -> None:
        cases = [
            _sampled_events(["P001"], ["missing.npy"], [None], [0.91]),
            _sampled_events(["P001"], ["non-binary.npy"], [2], [0.91]),
            _sampled_events(["P001"], ["ambiguous.npy"], ["TB"], [0.91]),
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            for index, table in enumerate(cases):
                path = _write_events(table, tmp_dir, f"events-{index}.xlsx")

                with self.assertRaisesRegex(ValueError, "unambiguous binary 0/1"):
                    build_tb_non_tb_manifest(
                        path,
                        cough_mode="solicited",
                        sampling_design="solicited_8",
                        longitudinal_rep=0,
                    )

    def test_missing_ids_are_rejected(self) -> None:
        table = _sampled_events([None], ["one.npy"], [1], [0.91])

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = _write_events(table, tmp_dir)

            with self.assertRaisesRegex(ValueError, "missing IDs"):
                build_tb_non_tb_manifest(
                    path,
                    cough_mode="solicited",
                    sampling_design="solicited_8",
                    longitudinal_rep=0,
                )

    def test_empty_ids_are_rejected(self) -> None:
        table = _sampled_events(["  "], ["one.npy"], [1], [0.91])

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = _write_events(table, tmp_dir)

            with self.assertRaisesRegex(ValueError, "empty IDs"):
                build_tb_non_tb_manifest(
                    path,
                    cough_mode="solicited",
                    sampling_design="solicited_8",
                    longitudinal_rep=0,
                )

    def test_duplicate_keys_are_rejected(self) -> None:
        table = _sampled_events(
            ["P001", "P001"],
            ["same.npy", "same.wav"],
            [1, 1],
            [0.91, 0.88],
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = _write_events(table, tmp_dir)

            with self.assertRaisesRegex(ValueError, "duplicate"):
                build_tb_non_tb_manifest(
                    path,
                    cough_mode="longitudinal",
                    sampling_design="longitudinal_8",
                    longitudinal_rep=1,
                )

    def test_participant_label_conflicts_are_rejected(self) -> None:
        table = _sampled_events(
            ["P001", "P001"],
            ["one.npy", "two.npy"],
            [1, 0],
            [0.91, 0.82],
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = _write_events(table, tmp_dir)

            with self.assertRaisesRegex(ValueError, "subject-level.*ID"):
                build_tb_non_tb_manifest(
                    path,
                    cough_mode="solicited",
                    sampling_design="solicited_8",
                    longitudinal_rep=0,
                )

    def test_existing_tb_status_is_preserved_when_matching_label_and_rejected_when_inconsistent(
        self,
    ) -> None:
        matching = _sampled_events(
            ["P001", "P002"],
            ["one.npy", "two.npy"],
            [1, 0],
            [0.91, 0.82],
            tb_status=[1, 0],
        )
        inconsistent = _sampled_events(
            ["P003"],
            ["three.npy"],
            [1],
            [0.77],
            tb_status=[0],
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            matching_path = _write_events(matching, tmp_dir, "matching.xlsx")
            inconsistent_path = _write_events(
                inconsistent, tmp_dir, "inconsistent.xlsx"
            )

            manifest = build_tb_non_tb_manifest(
                matching_path,
                cough_mode="solicited",
                sampling_design="solicited_8",
                longitudinal_rep=0,
            )

            with self.assertRaisesRegex(ValueError, "tb_status.*label"):
                build_tb_non_tb_manifest(
                    inconsistent_path,
                    cough_mode="solicited",
                    sampling_design="solicited_8",
                    longitudinal_rep=0,
                )

        self.assertEqual(manifest["tb_status"].tolist(), [1, 0])
        self.assertEqual(manifest["y_true"].tolist(), [1, 0])

    def test_invalid_cough_mode_and_sampling_design_are_rejected(self) -> None:
        table = _sampled_events(["P001"], ["one.npy"], [1], [0.91])

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = _write_events(table, tmp_dir)

            with self.assertRaisesRegex(ValueError, "cough_mode"):
                build_tb_non_tb_manifest(
                    path,
                    cough_mode="active",
                    sampling_design="solicited_8",
                    longitudinal_rep=0,
                )
            with self.assertRaisesRegex(ValueError, "sampling_design"):
                build_tb_non_tb_manifest(
                    path,
                    cough_mode="solicited",
                    sampling_design="passive_8",
                    longitudinal_rep=0,
                )


if __name__ == "__main__":
    unittest.main()
