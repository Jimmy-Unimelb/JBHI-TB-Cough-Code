from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.datasets.nested_splits import (
    N_FOLDS,
    NestedSplitSpec,
    assign_nested_split,
    iter_nested_split_specs,
    read_participant_folds,
)


def _participant_folds() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ID": [f"P{index:03d}" for index in range(10)],
            "fold": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
        }
    )


def _event_manifest() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ID": ["P000", "P000", "P002", "P004", "P006", "P008"],
            "filename": [
                "p000-a.npy",
                "p000-b.npy",
                "p002-a.npy",
                "p004-a.npy",
                "p006-a.npy",
                "p008-a.npy",
            ],
            "event_stem": [
                "p000-a",
                "p000-b",
                "p002-a",
                "p004-a",
                "p006-a",
                "p008-a",
            ],
            "y_true": [1, 1, 1, 0, 0, 0],
        }
    )


class NestedSplitsTests(unittest.TestCase):
    def test_read_participant_folds_reads_csv(self) -> None:
        folds = _participant_folds()

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "folds.csv"
            folds.to_csv(path, index=False)

            result = read_participant_folds(path)

        pd.testing.assert_frame_equal(result, folds)

    def test_iter_nested_split_specs_generates_five_outer_by_four_inner(self) -> None:
        specs = list(iter_nested_split_specs())

        self.assertEqual(len(specs), N_FOLDS * (N_FOLDS - 1))
        self.assertEqual(
            [(spec.outer_test_fold, spec.inner_val_fold) for spec in specs[:4]],
            [(0, 1), (0, 2), (0, 3), (0, 4)],
        )
        self.assertEqual(
            [(spec.outer_test_fold, spec.inner_val_fold) for spec in specs[-4:]],
            [(4, 0), (4, 1), (4, 2), (4, 3)],
        )
        for spec in specs:
            self.assertNotIn(spec.test_fold, spec.train_folds)
            self.assertNotIn(spec.val_fold, spec.train_folds)
            self.assertNotEqual(spec.val_fold, spec.test_fold)
            self.assertEqual(
                set(spec.train_folds) | {spec.val_fold, spec.test_fold},
                set(range(N_FOLDS)),
            )

    def test_assign_nested_split_labels_events_and_prevents_leakage(self) -> None:
        manifest = _event_manifest()
        folds = _participant_folds()
        spec = NestedSplitSpec(
            outer_test_fold=0,
            inner_val_fold=2,
            train_folds=(1, 3, 4),
            val_fold=2,
            test_fold=0,
        )

        assigned = assign_nested_split(manifest, folds, spec)

        self.assertEqual(len(assigned), len(manifest))
        self.assertEqual(
            assigned["split"].tolist(),
            ["test", "test", "train", "val", "train", "train"],
        )
        self.assertEqual(assigned["fold"].tolist(), [0, 0, 1, 2, 3, 4])
        split_ids = {
            split: set(assigned.loc[assigned["split"].eq(split), "ID"])
            for split in ["train", "val", "test"]
        }
        self.assertFalse(split_ids["train"] & split_ids["val"])
        self.assertFalse(split_ids["train"] & split_ids["test"])
        self.assertFalse(split_ids["val"] & split_ids["test"])
        pd.testing.assert_frame_equal(
            assigned[manifest.columns],
            manifest,
        )

    def test_assign_nested_split_rejects_missing_fold_assignments(self) -> None:
        manifest = pd.concat(
            [
                _event_manifest(),
                pd.DataFrame(
                    {
                        "ID": ["P999"],
                        "filename": ["missing.npy"],
                        "event_stem": ["missing"],
                        "y_true": [1],
                    }
                ),
            ],
            ignore_index=True,
        )
        spec = next(iter_nested_split_specs())

        with self.assertRaisesRegex(ValueError, "missing fold assignments"):
            assign_nested_split(manifest, _participant_folds(), spec)


if __name__ == "__main__":
    unittest.main()
