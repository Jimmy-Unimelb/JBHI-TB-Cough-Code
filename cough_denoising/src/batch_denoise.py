from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cough_denoising.src.audio_utils import get_device, save_audio
from cough_denoising.src.infer_denoise import (
    _load_model,
    _resolve_config,
    denoise_with_fnn,
    denoise_with_unet,
)
from cough_denoising.src.train_utils import load_checkpoint


MANIFEST_COLUMNS = [
    "source_path",
    "output_path",
    "status",
    "model_type",
    "source_sample_rate",
    "output_sample_rate",
    "source_frames",
    "output_frames",
    "message",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch denoise WAV files with a trained cough denoising model.")
    parser.add_argument("--model_type", choices=["fnn", "unet"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("cough_denoising/configs/default.yaml"))
    parser.add_argument("--manifest_csv", type=Path)
    parser.add_argument("--failed_csv", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--progress_every", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_batch_denoise(
        model_type=args.model_type,
        checkpoint_path=args.checkpoint,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        config_path=args.config,
        manifest_csv=args.manifest_csv,
        failed_csv=args.failed_csv,
        limit=args.limit,
        progress_every=args.progress_every,
        overwrite=args.overwrite,
    )


def run_batch_denoise(
    *,
    model_type: str,
    checkpoint_path: Path,
    input_dir: Path,
    output_dir: Path,
    config_path: Path,
    manifest_csv: Path | None = None,
    failed_csv: Path | None = None,
    limit: int | None = None,
    progress_every: int = 0,
    overwrite: bool = False,
) -> dict[str, int]:
    input_root = Path(input_dir).expanduser()
    output_root = Path(output_dir).expanduser()
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_root}")
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive when provided, got: {limit}")
    if progress_every < 0:
        raise ValueError(f"progress_every must be non-negative, got: {progress_every}")

    config = _resolve_config(config_path)
    target_sample_rate = int(config["sample_rate"])
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    device = get_device()
    model = _load_model(model_type, checkpoint, config, device)
    manifest_path = Path(manifest_csv).expanduser() if manifest_csv else output_root / "denoise_manifest.csv"
    failed_path = Path(failed_csv).expanduser() if failed_csv else output_root / "denoise_failed.csv"

    wav_paths = list(_iter_wav_files(input_root))
    if limit is not None:
        wav_paths = wav_paths[: int(limit)]

    rows: list[dict[str, Any]] = []
    failed_rows: list[dict[str, Any]] = []
    counts = {"processed": 0, "skipped": 0, "failed": 0}
    output_root.mkdir(parents=True, exist_ok=True)
    for index, source_path in enumerate(wav_paths, start=1):
        output_path = output_root / source_path.relative_to(input_root)
        output_path = output_path.with_suffix(".wav")
        if output_path.is_file() and not overwrite:
            row = _manifest_row(source_path, output_path, "skipped", model_type, "", target_sample_rate, "", "", "exists")
            rows.append(row)
            counts["skipped"] += 1
            continue
        try:
            waveform, source_sample_rate, source_frames = load_audio_mono_resampled(source_path, target_sample_rate)
            if model_type == "fnn":
                denoised = denoise_with_fnn(waveform, model, config)
            elif model_type == "unet":
                denoised = denoise_with_unet(waveform, model, config)
            else:
                raise ValueError(f"Unsupported model_type: {model_type}")
            save_audio(output_path, denoised, target_sample_rate)
            row = _manifest_row(
                source_path,
                output_path,
                "processed",
                model_type,
                source_sample_rate,
                target_sample_rate,
                source_frames,
                int(denoised.numel()),
                "",
            )
            counts["processed"] += 1
        except Exception as exc:
            row = _manifest_row(source_path, output_path, "failed", model_type, "", target_sample_rate, "", "", str(exc))
            failed_rows.append(row)
            counts["failed"] += 1
        rows.append(row)
        if progress_every and index % progress_every == 0:
            print(
                f"progress={index}/{len(wav_paths)} processed={counts['processed']} "
                f"skipped={counts['skipped']} failed={counts['failed']}",
                flush=True,
            )

    _write_csv(manifest_path, rows)
    _write_csv(failed_path, failed_rows)
    print(
        f"model_type={model_type} input_files={len(wav_paths)} "
        f"processed={counts['processed']} skipped={counts['skipped']} failed={counts['failed']}"
    )
    print(f"manifest_csv={manifest_path}")
    print(f"failed_csv={failed_path}")
    return counts


def load_audio_mono_resampled(path: Path, target_sample_rate: int) -> tuple[torch.Tensor, int, int]:
    audio_path = Path(path).expanduser()
    if target_sample_rate <= 0:
        raise ValueError(f"Expected a positive target sample rate, got: {target_sample_rate}")
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    audio, source_sample_rate = sf.read(audio_path, always_2d=True, dtype="float32")
    if audio.shape[0] == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")
    mono = np.mean(audio, axis=1, dtype=np.float32)
    if int(source_sample_rate) != int(target_sample_rate):
        divisor = math.gcd(int(source_sample_rate), int(target_sample_rate))
        mono = resample_poly(
            mono,
            int(target_sample_rate) // divisor,
            int(source_sample_rate) // divisor,
        ).astype(np.float32, copy=False)
    waveform = torch.as_tensor(np.ascontiguousarray(mono), dtype=torch.float32)
    if not torch.isfinite(waveform).all():
        raise ValueError(f"Audio file contains non-finite values: {audio_path}")
    return waveform, int(source_sample_rate), int(audio.shape[0])


def _iter_wav_files(input_root: Path) -> Iterable[Path]:
    return sorted(path for path in input_root.rglob("*.wav") if path.is_file())


def _manifest_row(
    source_path: Path,
    output_path: Path,
    status: str,
    model_type: str,
    source_sample_rate: int | str,
    output_sample_rate: int | str,
    source_frames: int | str,
    output_frames: int | str,
    message: str,
) -> dict[str, Any]:
    return {
        "source_path": str(source_path),
        "output_path": str(output_path),
        "status": status,
        "model_type": model_type,
        "source_sample_rate": source_sample_rate,
        "output_sample_rate": output_sample_rate,
        "source_frames": source_frames,
        "output_frames": output_frames,
        "message": message,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
