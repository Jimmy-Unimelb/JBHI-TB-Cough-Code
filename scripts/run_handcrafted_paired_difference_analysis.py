#!/usr/bin/env python
"""Run solicited-versus-longitudinal paired analysis for handcrafted features."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))




def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run participant-level paired handcrafted feature analysis.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--solicited-input",
        type=Path,
        required=True,
        help="Complete solicited handcrafted feature CSV.",
    )
    parser.add_argument(
        "--longitudinal-input",
        type=Path,
        required=True,
        help="Complete longitudinal handcrafted feature CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for result tables and figures.",
    )
    parser.add_argument(
        "--participant-col",
        default="ID",
        help="Participant identifier column.",
    )
    parser.add_argument(
        "--fdr-source",
        choices=["wilcoxon", "ttest"],
        default="wilcoxon",
        help="P values used for BH-FDR correction. The manuscript uses Wilcoxon.",
    )
    parser.add_argument(
        "--top-n-labels",
        type=int,
        default=10,
        help="Number of top features to label in the volcano plot.",
    )
    parser.add_argument(
        "--top-n-forest",
        type=int,
        default=20,
        help="Number of top features to show in the forest plot.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow existing output files to be overwritten.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from src.evaluation.paired_feature_difference import (
        run_solicited_longitudinal_analysis,
    )

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = run_solicited_longitudinal_analysis(
            solicited_input=args.solicited_input,
            longitudinal_input=args.longitudinal_input,
            output_dir=args.output_dir,
            participant_col=args.participant_col,
            overwrite=args.overwrite,
            top_n_labels=args.top_n_labels,
            top_n_forest=args.top_n_forest,
            fdr_source=args.fdr_source,
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1

    paths = summary["paths"]
    print("Solicited vs longitudinal paired analysis complete")
    print(f"Participants included: {summary['participants_included']}")
    print(f"Features tested: {summary['features_tested']}")
    print(f"FDR-significant features: {summary['fdr_significant_features']}")
    print(f"All results: {paths.all_results}")
    print(f"Main results: {paths.main_results}")
    print(f"Summary: {paths.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
