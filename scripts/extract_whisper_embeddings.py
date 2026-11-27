#!/usr/bin/env python
"""Extract Whisper-small encoder embeddings from an audio manifest."""

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.whisper_embeddings import (  # noqa: E402
    MAX_SAMPLES,
    MODEL_NAME,
    TARGET_SR,
    extract_embedding_manifest,
    resolve_device,
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract 768-dimensional Whisper-small encoder embeddings.",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Input CSV or Excel metadata table with ID, filename, path, and label.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Output directory for per-audio .npy embedding files.",
    )
    parser.add_argument(
        "--manifest-output",
        required=True,
        type=Path,
        help="Output XLSX mapping metadata rows to generated embedding paths.",
    )
    parser.add_argument(
        "--failed-output",
        required=True,
        type=Path,
        help="Output CSV for rows that could not be processed.",
    )
    output_policy = parser.add_mutually_exclusive_group()
    output_policy.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of existing output files.",
    )
    output_policy.add_argument(
        "--resume",
        action="store_true",
        help="Reuse valid existing .npy embeddings and recompute invalid files.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cpu", "cuda"],
        default="auto",
        help="Inference device. auto prefers CUDA, then Apple MPS, then CPU.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of audio files to run through Whisper encoder per batch.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    device = resolve_device(args.device)
    manifest, failed, summary = extract_embedding_manifest(
        args.input,
        args.output_dir,
        args.manifest_output,
        args.failed_output,
        overwrite=args.overwrite,
        resume=args.resume,
        show_progress=True,
        device=device,
        batch_size=args.batch_size,
    )
    print(
        "\nDone."
        f"\n- Embedding directory: {args.output_dir}"
        f"\n- Manifest: {args.manifest_output} ({len(manifest)} rows)"
        f"\n- Failed rows: {args.failed_output} ({len(failed)} rows)"
        f"\n- Computed embeddings: {summary['computed']}"
        f"\n- Resumed embeddings: {summary['resumed']}"
        f"\n- Model: {MODEL_NAME}"
        f"\n- Device: {device}"
        f"\n- Batch size: {args.batch_size}"
        f"\n- Params: SR={TARGET_SR}, max_samples={MAX_SAMPLES} "
        f"({MAX_SAMPLES / TARGET_SR:.2f} s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
