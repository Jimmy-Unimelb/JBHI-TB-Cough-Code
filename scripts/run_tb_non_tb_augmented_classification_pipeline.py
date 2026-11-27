#!/usr/bin/env python
"""Run TB/non-TB classification with train-only audio augmentation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import run_tb_non_tb_classification_pipeline as base


SUPPORTED_AUGMENTED_TASKS = (base.TASK_SOLICITED, base.TASK_LONGITUDINAL_8)
SOURCE_ORIGINAL = "original"
SOURCE_AUGMENTED = "augmented"


def _task_action(parser: argparse.ArgumentParser) -> argparse.Action:
    for action in parser._actions:
        if action.dest == "task":
            return action
    raise RuntimeError("Could not find --task parser action")


def build_parser() -> argparse.ArgumentParser:
    parser = base.build_parser()
    parser.description = (
        "Run TB/non-TB cough classification with original+augmented training "
        "features and original-only validation/test features."
    )
    task_action = _task_action(parser)
    task_action.choices = SUPPORTED_AUGMENTED_TASKS
    parser.add_argument(
        "--augmentation-name",
        required=True,
        help="Augmentation folder/name, e.g. gain or noise.",
    )
    parser.add_argument(
        "--augmented-feature-metadata",
        nargs="*",
        type=Path,
        default=None,
        help=(
            "Augmented feature metadata CSV/XLSX file(s). If omitted, paths are "
            "resolved under features/Augmented/<augmentation-name>."
        ),
    )
    return parser


def _augmented_feature_root(augmentation_name: str) -> Path:
    return PROJECT_ROOT / "features" / "Augmented" / augmentation_name


def _augmented_defaults_for_base_feature(
    augmentation_name: str,
    feature_type: str,
) -> tuple[Path, Path]:
    root = _augmented_feature_root(augmentation_name)
    if feature_type == "handcrafted":
        return (
            root / "Handcrafted" / "solicited_handcrafted_features.csv",
            root / "Handcrafted" / "longitudinal_handcrafted_features.csv",
        )
    if feature_type == "wav2vec":
        return (
            root / "wav2vec" / "solicited_wav2vec.xlsx",
            root / "wav2vec" / "longitudinal_wav2vec.xlsx",
        )
    if feature_type == "hubert":
        return (
            root / "HuBERT" / "solicited_hubert.xlsx",
            root / "HuBERT" / "longitudinal_hubert.xlsx",
        )
    if feature_type == "whisper":
        return (
            root / "Whisper" / "solicited_whisper.xlsx",
            root / "Whisper" / "longitudinal_whisper.xlsx",
        )
    raise ValueError(f"Unsupported augmented base feature type: {feature_type}")


def _augmented_feature_metadata_paths(
    feature_type: str,
    augmentation_name: str,
    augmented_feature_metadata: Sequence[Path] | None,
) -> list[Path]:
    if augmented_feature_metadata:
        return list(augmented_feature_metadata)
    if feature_type in base.FUSED_FEATURE_BASES:
        base_feature_type = base.FUSED_FEATURE_BASES[feature_type]
        return [
            *_augmented_defaults_for_base_feature(
                augmentation_name,
                base_feature_type,
            ),
            *_augmented_defaults_for_base_feature(augmentation_name, "handcrafted"),
        ]
    return list(_augmented_defaults_for_base_feature(augmentation_name, feature_type))


def _tag_feature_source(
    aligned: pd.DataFrame,
    *,
    feature_source: str,
    augmentation: str,
) -> pd.DataFrame:
    tagged = aligned.copy()
    tagged["feature_source"] = feature_source
    tagged["augmentation"] = augmentation
    return tagged


def _validate_original_augmented_alignment(
    original_aligned: pd.DataFrame,
    augmented_aligned: pd.DataFrame,
) -> None:
    key_columns = ["ID", "event_stem", "passive_rep"]
    if not original_aligned[key_columns].equals(augmented_aligned[key_columns]):
        raise ValueError(
            "Original and augmented feature rows do not align by ID, event_stem, "
            "and passive_rep"
        )


def _print_split_policy_counts(
    original_aligned: pd.DataFrame,
    augmented_aligned: pd.DataFrame,
    participant_folds: pd.DataFrame,
    outer_folds: Sequence[int] | None,
) -> None:
    from src.datasets.nested_splits import assign_nested_split

    train_rows = []
    val_rows = []
    test_rows = []
    for spec in base._nested_specs(outer_folds):
        original_assigned = assign_nested_split(
            original_aligned,
            participant_folds,
            spec,
        )
        augmented_assigned = assign_nested_split(
            augmented_aligned,
            participant_folds,
            spec,
        )
        train_rows.append(
            int(original_assigned["split"].eq("train").sum())
            + int(augmented_assigned["split"].eq("train").sum())
        )
        val_rows.append(int(original_assigned["split"].eq("val").sum()))
        test_rows.append(int(original_assigned["split"].eq("test").sum()))

    print(
        "Train rows per nested split: "
        f"{min(train_rows)}-{max(train_rows)} original+augmented"
    )
    print(
        "Validation rows per nested split: "
        f"{min(val_rows)}-{max(val_rows)} original only"
    )
    print(
        "Test rows per nested split: "
        f"{min(test_rows)}-{max(test_rows)} original only"
    )


def _build_aligned_inputs(
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from src.datasets.nested_splits import read_participant_folds

    manifest = base._build_manifest(args)
    participant_folds = read_participant_folds(args.participant_folds)
    original_aligned = base._build_aligned_features(
        manifest,
        args.feature_type,
        base._feature_metadata_paths(args.feature_type, args.feature_metadata),
    )
    augmented_aligned = base._build_aligned_features(
        manifest,
        args.feature_type,
        _augmented_feature_metadata_paths(
            args.feature_type,
            args.augmentation_name,
            args.augmented_feature_metadata,
        ),
    )
    _validate_original_augmented_alignment(original_aligned, augmented_aligned)
    original_aligned = _tag_feature_source(
        original_aligned,
        feature_source=SOURCE_ORIGINAL,
        augmentation="none",
    )
    augmented_aligned = _tag_feature_source(
        augmented_aligned,
        feature_source=SOURCE_AUGMENTED,
        augmentation=args.augmentation_name,
    )
    return manifest, participant_folds, original_aligned, augmented_aligned


def _run_dry_run(args: argparse.Namespace) -> int:
    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(f"Output root already exists: {args.output_root}")

    manifest, participant_folds, original_aligned, augmented_aligned = (
        _build_aligned_inputs(args)
    )
    base._validate_folds_and_leakage(manifest, participant_folds, args.outer_folds)

    print("Augmented dry run: no training executed")
    print(f"Task: {args.task}")
    print(f"Feature type: {args.feature_type}")
    print(f"Augmentation: {args.augmentation_name}")
    print(f"Models: {', '.join(args.models)}")
    print(f"Class weighting: {args.class_weighting}")
    print(f"Participants: {manifest['ID'].nunique()}")
    print(f"Events: {len(manifest)}")
    print(f"Original matched feature rows: {len(original_aligned)}")
    print(f"Augmented matched feature rows: {len(augmented_aligned)}")
    print(
        "Feature dimensions: "
        f"{base._feature_dimension(original_aligned, args.feature_type)}"
    )
    _print_split_policy_counts(
        original_aligned,
        augmented_aligned,
        participant_folds,
        args.outer_folds,
    )
    print("Fold assignment: PASS")
    print("Leakage check: PASS")
    return 0


def _run_training(args: argparse.Namespace) -> int:
    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(f"Output root already exists: {args.output_root}")

    _, participant_folds, original_aligned, augmented_aligned = _build_aligned_inputs(args)
    return base._run_training_from_aligned(
        args,
        original_aligned,
        participant_folds,
        extra_train_manifest=augmented_aligned,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.dry_run:
            return _run_dry_run(args)
        return _run_training(args)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
