#!/usr/bin/env python
"""Generate representative cough waveform and MFCC manuscript figures."""

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.representative_cough_figures import (  # noqa: E402
    read_table,
    run_representative_figure_workflow,
)




def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rank representative TB and non-TB cough events with group-local "
            "MFCC scores and generate waveform plus MFCC manuscript figures."
        ),
    )
    parser.add_argument(
        "--active-input",
        type=Path,
        required=True,
        help="Active-cough candidate table.",
    )
    parser.add_argument(
        "--passive-input",
        type=Path,
        required=True,
        help="Passive-cough candidate table.",
    )
    parser.add_argument(
        "--active-realpath-manifest",
        type=Path,
        required=True,
        help="Active-cough real-path manifest.",
    )
    parser.add_argument(
        "--passive-realpath-manifest",
        type=Path,
        required=True,
        help="Passive-cough real-path manifest.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory.",
    )
    parser.add_argument(
        "--center",
        choices=["median", "mean"],
        default="median",
        help="Group-local MFCC center method. Default: median",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of existing CSV, log, and figure files.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    active_rows = len(read_table(args.active_input))
    passive_rows = len(read_table(args.passive_input))
    ranking, representatives, paired, outputs = run_representative_figure_workflow(
        args.active_input,
        args.passive_input,
        args.active_realpath_manifest,
        args.passive_realpath_manifest,
        args.output_dir,
        center_method=args.center,
        overwrite=args.overwrite,
    )

    print("Done. Generated representative cough figures.")
    print(f"- Input rows: active={active_rows}, passive={passive_rows}")
    print(
        f"- Ranked rows: total={len(ranking)}, "
        f"eligible={int(ranking['eligible'].sum())}, "
        f"failed={int((~ranking['eligible']).sum())}"
    )
    print("- Missing SNR metadata: snr_penalty = 0")
    print("- Selected group representatives:")
    print(
        representatives[
            [
                "cough_type",
                "disease_label",
                "participant_id",
                "filename",
                "final_score",
            ]
        ].to_string(index=False)
    )
    print("- Selected Figure B samples:")
    print(
        paired[
            [
                "cough_type",
                "disease_label",
                "participant_id",
                "filename",
                "final_score",
                "same_participant_active_passive",
            ]
        ].to_string(index=False)
    )
    print("- Generated outputs:")
    for output_path in outputs.values():
        print(f"  {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
