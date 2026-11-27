#!/usr/bin/env python
"""Run paired Wilcoxon AUROC comparisons for an augmentation vs baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.tb_auc_wilcoxon import (  # noqa: E402
    analyze_auc_conditions,
    build_augmented_vs_baseline_comparison_specs,
    load_augmented_condition_vectors_from_workbooks,
    write_wilcoxon_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--augmentation-name",
        default="bandpass",
        help="Short augmentation label used in condition names and output filenames.",
    )
    parser.add_argument(
        "--baseline-workbook",
        type=Path,
        required=True,
        help="Baseline Wilcoxon-ready metrics summary workbook.",
    )
    parser.add_argument(
        "--augmented-workbook",
        type=Path,
        required=True,
        help="Augmented Wilcoxon-ready metrics summary workbook.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for output files. Defaults to the augmented workbook directory.",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=None,
        help=(
            "Output path prefix for CSV files and the XLSX workbook. "
            "Overrides --output-dir when provided."
        ),
    )
    parser.add_argument(
        "--expected-pairs",
        type=int,
        default=16,
        help="Expected matched feature-model rows per comparison sheet.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


def _output_prefix(args: argparse.Namespace) -> Path:
    if args.output_prefix is not None:
        return args.output_prefix
    output_dir = args.output_dir if args.output_dir is not None else args.augmented_workbook.parent
    return output_dir / f"{args.augmentation_name}_vs_baseline_wilcoxon_results"


def main() -> int:
    args = parse_args()
    output_prefix = _output_prefix(args)
    condition_vectors = load_augmented_condition_vectors_from_workbooks(
        args.baseline_workbook,
        args.augmented_workbook,
        baseline_label="baseline",
        augmented_label=args.augmentation_name,
        expected_pairs=args.expected_pairs,
    )
    comparison_specs = build_augmented_vs_baseline_comparison_specs(
        baseline_label="baseline",
        augmented_label=args.augmentation_name,
    )
    summary, paired_values, comparison_spec = analyze_auc_conditions(
        condition_vectors,
        comparison_specs=comparison_specs,
    )
    paths = write_wilcoxon_outputs(
        summary,
        paired_values,
        comparison_spec,
        output_prefix,
        overwrite=args.overwrite,
    )
    print(f"Wrote summary CSV: {paths.summary_csv}")
    print(f"Wrote paired-values CSV: {paths.paired_values_csv}")
    print(f"Wrote comparison-spec CSV: {paths.comparison_spec_csv}")
    print(f"Wrote workbook: {paths.workbook}")
    print(
        "Diagnostics: "
        f"augmentation_name={args.augmentation_name}, "
        f"summary_rows={len(summary)}, paired_value_rows={len(paired_values)}, "
        f"comparison_spec_rows={len(comparison_spec)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
