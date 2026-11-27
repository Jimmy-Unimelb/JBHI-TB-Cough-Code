#!/usr/bin/env python
"""Run paired Wilcoxon AUROC comparisons from a filled Wilcoxon workbook."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.tb_auc_wilcoxon import (  # noqa: E402
    analyze_auc_conditions,
    load_condition_vectors_from_workbook,
    read_comparison_specs,
    write_wilcoxon_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-workbook",
        type=Path,
        required=True,
        help="Filled wilcoxon workbook containing the six paired AUC sheets.",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        required=True,
        help="Output path prefix for CSV files and the XLSX workbook.",
    )
    parser.add_argument(
        "--comparison-spec",
        type=Path,
        default=None,
        help=(
            "Optional CSV/XLSX with left_condition and right_condition columns. "
            "If omitted, the built-in 26 comparisons are used."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    condition_vectors = load_condition_vectors_from_workbook(args.input_workbook)
    comparison_specs = (
        read_comparison_specs(args.comparison_spec)
        if args.comparison_spec is not None
        else None
    )
    summary, paired_values, comparison_spec = analyze_auc_conditions(
        condition_vectors,
        comparison_specs=comparison_specs,
    )
    paths = write_wilcoxon_outputs(
        summary,
        paired_values,
        comparison_spec,
        args.output_prefix,
        overwrite=args.overwrite,
    )
    print(f"Wrote summary CSV: {paths.summary_csv}")
    print(f"Wrote paired-values CSV: {paths.paired_values_csv}")
    print(f"Wrote comparison-spec CSV: {paths.comparison_spec_csv}")
    print(f"Wrote workbook: {paths.workbook}")
    print(
        "Diagnostics: "
        f"summary_rows={len(summary)}, paired_value_rows={len(paired_values)}, "
        f"comparison_spec_rows={len(comparison_spec)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
