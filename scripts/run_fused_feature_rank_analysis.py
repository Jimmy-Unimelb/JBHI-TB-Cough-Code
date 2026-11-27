#!/usr/bin/env python
"""Run longitudinal-style Friedman reports for fused features."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.tb_fused_feature_rank_analysis import (  # noqa: E402
    analyze_fused_feature_ranks,
    write_fused_longitudinal_style_friedman_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-workbook",
        type=Path,
        required=True,
        help="Baseline Wilcoxon-ready metrics summary workbook.",
    )
    parser.add_argument(
        "--fused-workbook",
        type=Path,
        required=True,
        help="Fused Wilcoxon-ready metrics summary workbook.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for friedman.xlsx and friedman_feature_report.xlsx.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary, deltas, friedman, long_values = analyze_fused_feature_ranks(
        args.baseline_workbook,
        args.fused_workbook,
    )
    paths = write_fused_longitudinal_style_friedman_outputs(
        long_values,
        args.output_dir,
        overwrite=args.overwrite,
    )
    print(f"Wrote Friedman matrix workbook: {paths['friedman_workbook']}")
    print(f"Wrote Friedman report workbook: {paths['report_workbook']}")
    print(
        "Diagnostics: "
        f"summary_rows={len(summary)}, "
        f"delta_rows={len(deltas)}, "
        f"friedman_rows={len(friedman)}, "
        f"long_value_rows={len(long_values)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
