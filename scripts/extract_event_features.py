#!/usr/bin/env python
"""Extract historical event-level handcrafted features from an audio manifest."""

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.event_features import (  # noqa: E402
    N_MELS,
    SR,
    analysis_parameters,
    extract_feature_table,
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract 92 event-level handcrafted audio features.",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Input CSV or Excel metadata table with ID, filename, path, and label.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output CSV for extracted event-level features.",
    )
    parser.add_argument(
        "--failed-output",
        required=True,
        type=Path,
        help="Output CSV for rows that could not be processed.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        choices=(16000, 44100),
        default=SR,
        help="Extraction sample rate; retains full audio with 25 ms frames and 10 ms hops. Default: 44100.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of existing output files.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    features, failed = extract_feature_table(
        args.input,
        args.output,
        args.failed_output,
        sample_rate=args.sample_rate,
        overwrite=args.overwrite,
        show_progress=True,
    )
    n_fft, hop_length, fmax = analysis_parameters(args.sample_rate)
    print(
        "\nDone."
        f"\n- Event-level output: {args.output} ({len(features)} rows)"
        f"\n- Failed rows: {args.failed_output} ({len(failed)} rows)"
        f"\n- Params: SR={args.sample_rate}, n_fft={n_fft} (~{n_fft / args.sample_rate * 1000:.2f} ms), "
        f"hop={hop_length} (~{hop_length / args.sample_rate * 1000:.2f} ms), "
        f"n_mels={N_MELS}, fmax={fmax:g}, duration=full"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
