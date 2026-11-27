#!/usr/bin/env python
"""Create TB/non-TB classification figures from completed model outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.tb_classification_plotting import (  # noqa: E402
    THRESHOLD_STRATEGIES,
    create_tb_classification_figures,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create event-level TB/non-TB classification figures from a "
            "completed TB classification run."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="Completed TB/non-TB classification output root.",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["png", "pdf"],
        choices=["png", "pdf", "svg", "tiff"],
        help="Figure formats to write.",
    )
    parser.add_argument(
        "--threshold-strategy",
        choices=sorted(THRESHOLD_STRATEGIES),
        default="default_0.5",
        help="Threshold strategy used for confusion matrices.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = create_tb_classification_figures(
            args.run_root,
            formats=tuple(args.formats),
            threshold_strategy=args.threshold_strategy,
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"Figures root: {result['figures_root']}")
    print(f"Summary tables: {len(result['tables'])}")
    print(f"Main figure outputs: {len(result['main_figure'])}")
    print(f"Diagnostic figure outputs: {len(result['diagnostics'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
