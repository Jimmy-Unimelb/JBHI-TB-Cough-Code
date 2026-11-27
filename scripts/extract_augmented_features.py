#!/usr/bin/env python
"""Extract features from deterministic augmented cough audio caches."""

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.audio_augmentation import (  # noqa: E402
    AUGMENT_CONFIGS,
    FEATURE_TYPES,
    extract_augmented_features,
)


def _csv_values(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = [value]

    values = []
    for chunk in value:
        values.extend(item.strip() for item in chunk.split(",") if item.strip())
    return values


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create augmented audio caches and reuse existing feature extractors.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="CSV or Excel manifest with cough_mode, ID, filename, path, and label.",
    )
    parser.add_argument(
        "--augmentations",
        nargs="+",
        default=None,
        help=(
            "Augmentations as comma-separated or space-separated values. "
            f"Default: {','.join(AUGMENT_CONFIGS)}."
        ),
    )
    parser.add_argument(
        "--feature-types",
        nargs="+",
        default=None,
        help=(
            "Feature types as comma-separated or space-separated values. "
            f"Default: {','.join(FEATURE_TYPES)}."
        ),
    )
    parser.add_argument(
        "--limit-per-mode",
        type=int,
        default=None,
        help="Optional maximum source rows per cough mode before augmentation.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("features/Augmented"),
        help="Root output directory for augmented audio, metadata, and features.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cpu", "cuda"],
        default="auto",
        help="Embedding device. auto delegates to each extractor default.",
    )
    parser.add_argument(
        "--whisper-batch-size",
        type=int,
        default=1,
        help="Number of audio files to run through Whisper encoder per batch.",
    )
    output_policy = parser.add_mutually_exclusive_group()
    output_policy.add_argument(
        "--resume",
        action="store_true",
        help="Reuse valid existing embedding files where supported.",
    )
    output_policy.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of existing outputs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report selected source counts without writing augmented audio or features.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    summary = extract_augmented_features(
        metadata=args.input,
        augmentations=_csv_values(args.augmentations),
        feature_types=_csv_values(args.feature_types),
        limit_per_mode=args.limit_per_mode,
        output_root=args.output_root,
        device=args.device,
        resume=args.resume,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        whisper_batch_size=args.whisper_batch_size,
        show_progress=True,
    )

    print(summary.to_string(index=False))
    print(f"\nOutput root: {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
