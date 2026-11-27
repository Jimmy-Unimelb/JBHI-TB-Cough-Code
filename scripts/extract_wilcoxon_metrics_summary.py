#!/usr/bin/env python
"""Extract Wilcoxon-ready metric sheets from a TB metrics_summary.xlsx workbook."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.wilcoxon_metrics_summary_extraction import (  # noqa: E402
    DEFAULT_COHORTS,
    extract_wilcoxon_metrics_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Input metrics_summary.xlsx workbook.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output Wilcoxon-ready workbook.",
    )
    parser.add_argument(
        "--expected-rows-per-sheet",
        default="16",
        help="Expected paired feature-model rows per output sheet, or 'auto'.",
    )
    parser.add_argument(
        "--cohorts",
        nargs="+",
        default=list(DEFAULT_COHORTS),
        help="Cohorts to extract, in output sheet order.",
    )
    parser.add_argument(
        "--skip-missing-cohorts",
        action="store_true",
        help="Skip requested cohort sheets that have no matching rows.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing output workbook.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    expected_rows = (
        None
        if str(args.expected_rows_per_sheet).lower() == "auto"
        else int(args.expected_rows_per_sheet)
    )
    output_path = extract_wilcoxon_metrics_summary(
        args.source,
        args.output,
        cohorts=args.cohorts,
        skip_missing_cohorts=args.skip_missing_cohorts,
        expected_rows_per_sheet=expected_rows,
        overwrite=args.overwrite,
    )
    print(f"Wrote workbook: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
