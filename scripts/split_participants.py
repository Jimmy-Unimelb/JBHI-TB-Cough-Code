#!/usr/bin/env python
"""Create reproducible participant-level folds for the T1 and T2 cohorts."""

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.participant_splitting import (  # noqa: E402
    RANDOM_SEED,
    T1_OUTPUT_NAME,
    T2_OUTPUT_NAME,
    write_participant_fold_outputs,
)


DEFAULT_BASELINE_DIR = PROJECT_ROOT / "1.Baseline characteristics"
DEFAULT_T1_INPUT = DEFAULT_BASELINE_DIR / "T1.xlsx"
DEFAULT_T2_INPUT = DEFAULT_BASELINE_DIR / "T2.xlsx"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "Participant Splitting"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create seed-66 participant-level T1 folds and T2 folds that inherit "
            "T1 assignments."
        ),
    )
    parser.add_argument(
        "--t1-input",
        type=Path,
        default=DEFAULT_T1_INPUT,
        help=f"T1 participant table. Default: {DEFAULT_T1_INPUT}",
    )
    parser.add_argument(
        "--t2-input",
        type=Path,
        default=DEFAULT_T2_INPUT,
        help=f"T2 participant table. Default: {DEFAULT_T2_INPUT}",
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
        help="Allow replacement of existing fold CSV files.",
    )
    return parser.parse_args(argv)


def _print_summary(name: str, output_path: Path, source_path: Path) -> None:
    folds = pd.read_csv(output_path)
    source = pd.read_excel(source_path)[["ID", "tb_status"]]
    summary = pd.crosstab(folds["fold"], source["tb_status"]).rename(
        columns={0: "non-TB", 1: "TB"}
    )
    summary["total"] = summary.sum(axis=1)
    print(f"\n{name}: {output_path} ({len(folds)} participants)")
    print(summary.to_string())


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    t1_output, t2_output = write_participant_fold_outputs(
        args.t1_input,
        args.t2_input,
        args.output_dir,
        overwrite=args.overwrite,
        random_seed=RANDOM_SEED,
    )
    print(f"Done. Generated {T1_OUTPUT_NAME} and {T2_OUTPUT_NAME} with seed {RANDOM_SEED}.")
    _print_summary("T1", t1_output, args.t1_input)
    _print_summary("T2", t2_output, args.t2_input)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
