#!/usr/bin/env python
"""Create reproducible participant-level cough-audio metadata samples."""

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.audio_resampling import (  # noqa: E402
    LONGITUDINAL_272_K,
    LONGITUDINAL_272_OUTPUT_NAME,
    LONGITUDINAL_REPLICATE_K,
    LONGITUDINAL_REPLICATE_OUTPUT_NAMES,
    MASTER_SEED,
    SOLICITED_K,
    SOLICITED_OUTPUT_NAME,
    derive_replicate_seeds,
    write_audio_resampling_outputs,
)


DEFAULT_BASELINE_INPUT = PROJECT_ROOT / "1.Baseline characteristics" / "T1.xlsx"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "2.Participant Splitting&Resample"
DEFAULT_SOLICITED_INPUT = DEFAULT_OUTPUT_DIR / "T1_Solicited.xlsx"
DEFAULT_LONGITUDINAL_INPUT = DEFAULT_OUTPUT_DIR / "T1_Longitudinal.xlsx"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create seed-76 participant-level cough-audio metadata samples with "
            "at most K rows per participant."
        ),
    )
    parser.add_argument(
        "--baseline-input",
        type=Path,
        default=DEFAULT_BASELINE_INPUT,
        help=f"T1 baseline table. Default: {DEFAULT_BASELINE_INPUT}",
    )
    parser.add_argument(
        "--solicited-input",
        type=Path,
        default=DEFAULT_SOLICITED_INPUT,
        help=f"T1 solicited-cough metadata. Default: {DEFAULT_SOLICITED_INPUT}",
    )
    parser.add_argument(
        "--longitudinal-input",
        type=Path,
        default=DEFAULT_LONGITUDINAL_INPUT,
        help=f"T1 longitudinal-cough metadata. Default: {DEFAULT_LONGITUDINAL_INPUT}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of existing resampled Excel files.",
    )
    return parser.parse_args(argv)


def _print_summary(name: str, output_path: Path, *, k: int, seed: int) -> None:
    metadata = pd.read_excel(output_path)
    print(
        f"{name}: {output_path} | rows={len(metadata)} | "
        f"participants={metadata['ID'].nunique()} | K={k} | seed={seed}"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    outputs = write_audio_resampling_outputs(
        args.baseline_input,
        args.solicited_input,
        args.longitudinal_input,
        args.output_dir,
        overwrite=args.overwrite,
        master_seed=MASTER_SEED,
    )

    print(f"Done. Generated {len(outputs)} resampled workbooks.")
    _print_summary(
        "Solicited",
        outputs[SOLICITED_OUTPUT_NAME],
        k=SOLICITED_K,
        seed=MASTER_SEED,
    )
    replicate_seeds = derive_replicate_seeds(master_seed=MASTER_SEED)
    for index, (output_name, replicate_seed) in enumerate(
        zip(LONGITUDINAL_REPLICATE_OUTPUT_NAMES, replicate_seeds),
        start=1,
    ):
        _print_summary(
            f"Longitudinal replicate {index:02d}",
            outputs[output_name],
            k=LONGITUDINAL_REPLICATE_K,
            seed=replicate_seed,
        )
    _print_summary(
        "Longitudinal 272",
        outputs[LONGITUDINAL_272_OUTPUT_NAME],
        k=LONGITUDINAL_272_K,
        seed=MASTER_SEED,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
