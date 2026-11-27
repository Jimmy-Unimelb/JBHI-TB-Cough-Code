#!/usr/bin/env python
"""Run class-weight-balanced TB/non-TB classification with train-only bandpass augmentation."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_full_tb_non_tb_balanced_augmented_classification import (
    FEATURES,
    MODELS,
    ORIGINAL_FEATURE_METADATA_BY_TYPE,
    ORIGINAL_FEATURE_ROOT,
    TASKS,
    augmented_feature_metadata_by_type,
    augmented_feature_root,
    command_for,
    log_dir_for,
    output_root_for,
    run_full,
)


AUGMENTATION_NAME = "bandpass"
AUGMENTED_FEATURE_ROOT = augmented_feature_root(AUGMENTATION_NAME)
OUTPUT_ROOT = output_root_for(AUGMENTATION_NAME)
LOG_DIR = log_dir_for(AUGMENTATION_NAME)
AUGMENTED_FEATURE_METADATA_BY_TYPE = augmented_feature_metadata_by_type(
    AUGMENTATION_NAME
)


def _command_for(task: str, feature: str, overwrite: bool) -> list[str]:
    return command_for(AUGMENTATION_NAME, task, feature, overwrite)


def main() -> int:
    return run_full(AUGMENTATION_NAME)


if __name__ == "__main__":
    raise SystemExit(main())
