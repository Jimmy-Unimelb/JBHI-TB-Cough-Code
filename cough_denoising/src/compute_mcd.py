from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import librosa
import numpy as np
import pandas as pd
from scipy.fft import dct
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cough_denoising.src.audio_utils import load_audio_mono
from cough_denoising.src.infer_denoise import (
    _load_model,
    _resolve_config,
    denoise_with_fnn,
    denoise_with_unet,
)
from cough_denoising.src.train_utils import load_checkpoint


DEFAULT_FORMAL_ROOT = Path("cough_denoising/outputs/formal_fnn_unet_seed76_20260612")
MCD_COMPARISONS = ("clean - noisy", "clean - FNN", "clean - U-Net")
MCD_COEFFICIENTS = 12
MFCC_COUNT = 13
MFCC_N_FFT = 400
MFCC_HOP_LENGTH = 160
MFCC_N_MELS = 64
MCD_SCALE = (10.0 / np.log(10.0)) * np.sqrt(2.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute MCD for denoising evaluation outputs.")
    parser.add_argument("--formal_root", type=Path, default=DEFAULT_FORMAL_ROOT)
    parser.add_argument("--config", type=Path, default=Path("cough_denoising/configs/default.yaml"))
    parser.add_argument("--debug_first_n", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = compute_mcd_for_formal_run(
        formal_root=args.formal_root,
        config_path=args.config,
        debug_first_n=args.debug_first_n,
        overwrite=args.overwrite,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


def compute_mcd_for_formal_run(
    formal_root: Path,
    config_path: Path,
    debug_first_n: int | None = None,
    overwrite: bool = False,
) -> dict[str, Path]:
    formal_root = Path(formal_root).expanduser()
    eval_dir = formal_root / "eval"
    manifest_path = eval_dir / "test_manifest.csv"
    fnn_checkpoint = formal_root / "checkpoints" / "best_fnn.pt"
    unet_checkpoint = formal_root / "checkpoints" / "best_unet.pt"
    output_paths = {
        "per_sample": eval_dir / "mcd_per_sample.csv",
        "summary_csv": eval_dir / "mcd_summary_by_snr.csv",
        "summary_xlsx": eval_dir / "mcd_summary_by_snr.xlsx",
    }
    _validate_inputs(manifest_path, fnn_checkpoint, unet_checkpoint)
    _validate_outputs(output_paths, overwrite)

    manifest = pd.read_csv(manifest_path)
    if debug_first_n is not None:
        if debug_first_n < 0:
            raise ValueError(f"debug_first_n must be non-negative, got: {debug_first_n}")
        manifest = manifest.head(int(debug_first_n)).copy()

    config = _resolve_config(config_path)
    sample_rate = int(config["sample_rate"])
    device = torch.device("cpu")
    fnn_model = _load_model(
        "fnn",
        load_checkpoint(fnn_checkpoint, map_location="cpu"),
        config,
        device,
    )
    unet_model = _load_model(
        "unet",
        load_checkpoint(unet_checkpoint, map_location="cpu"),
        config,
        device,
    )

    rows = []
    for _, manifest_row in manifest.iterrows():
        rows.extend(
            _mcd_rows_for_manifest_row(
                manifest_row,
                formal_root,
                config,
                fnn_model,
                unet_model,
                sample_rate,
            )
        )

    per_sample = pd.DataFrame(rows)
    summary = summarize_mcd_by_snr(per_sample)
    eval_dir.mkdir(parents=True, exist_ok=True)
    per_sample.to_csv(output_paths["per_sample"], index=False)
    summary.to_csv(output_paths["summary_csv"], index=False)
    summary.to_excel(output_paths["summary_xlsx"], index=False)
    return output_paths


def _mcd_rows_for_manifest_row(
    row: pd.Series,
    formal_root: Path,
    config: dict[str, Any],
    fnn_model: torch.nn.Module,
    unet_model: torch.nn.Module,
    sample_rate: int,
) -> list[dict[str, Any]]:
    sample_id = str(row["sample_id"])
    snr_db = float(row["snr_db"])
    clean_path = resolve_manifest_audio_path(Path(str(row["reference_cough_path"])), formal_root)
    noisy_path = resolve_manifest_audio_path(Path(str(row["noisy_test_path"])), formal_root)
    clean = load_audio_mono(clean_path, sample_rate)
    noisy = load_audio_mono(noisy_path, sample_rate)
    fnn = denoise_with_fnn(noisy, fnn_model, config)
    unet = denoise_with_unet(noisy, unet_model, config)
    estimates = [
        ("clean - noisy", noisy, noisy_path),
        ("clean - FNN", fnn, "in_memory:fnn"),
        ("clean - U-Net", unet, "in_memory:unet"),
    ]

    rows = []
    for comparison, estimate, estimate_path in estimates:
        metrics = compute_mcd(clean, estimate, sample_rate)
        rows.append(
            {
                "sample_id": sample_id,
                "snr_db": snr_db,
                "comparison": comparison,
                "mcd": metrics["mcd"],
                "clean_path": str(clean_path),
                "estimate_path": str(estimate_path),
                "n_clean_frames": metrics["n_clean_frames"],
                "n_estimate_frames": metrics["n_estimate_frames"],
                "dtw_path_length": metrics["dtw_path_length"],
            }
        )
    return rows


def resolve_manifest_audio_path(path: Path, formal_root: Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_file():
        return candidate

    formal_root = Path(formal_root).expanduser()
    if not candidate.is_absolute():
        rooted_candidate = formal_root / candidate
        if rooted_candidate.is_file():
            return rooted_candidate

    parts = candidate.parts
    for index in range(len(parts) - 1):
        if parts[index : index + 2] == ("cough_denoising", "outputs"):
            suffix = parts[index + 2 :]
            archived_candidate = formal_root.joinpath(*suffix)
            if archived_candidate.is_file():
                return archived_candidate

    raise FileNotFoundError(f"Audio path not found: {path}. Tried formal root: {formal_root}")


def compute_mcd(
    clean: torch.Tensor,
    estimate: torch.Tensor,
    sample_rate: int,
) -> dict[str, float | int]:
    clean_mfcc = mfcc_c1_c12(clean, sample_rate)
    estimate_mfcc = mfcc_c1_c12(estimate, sample_rate)
    if clean_mfcc.shape[1] == 0 or estimate_mfcc.shape[1] == 0:
        raise ValueError("MFCC matrices must include at least one frame")

    _, warping_path = librosa.sequence.dtw(X=clean_mfcc, Y=estimate_mfcc, metric="euclidean")
    aligned_clean = clean_mfcc[:, warping_path[:, 0]]
    aligned_estimate = estimate_mfcc[:, warping_path[:, 1]]
    frame_distances = np.linalg.norm(aligned_clean - aligned_estimate, axis=0)
    return {
        "mcd": float(MCD_SCALE * np.mean(frame_distances)),
        "n_clean_frames": int(clean_mfcc.shape[1]),
        "n_estimate_frames": int(estimate_mfcc.shape[1]),
        "dtw_path_length": int(len(warping_path)),
    }


def mfcc_c1_c12(waveform: torch.Tensor, sample_rate: int) -> np.ndarray:
    audio = waveform.detach().cpu().numpy().astype(np.float32, copy=False)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError(f"waveform must be one-dimensional and non-empty, got shape: {audio.shape}")
    if not np.isfinite(audio).all():
        raise ValueError("waveform must contain only finite values")
    mel_power = librosa.feature.melspectrogram(
        y=audio,
        sr=int(sample_rate),
        n_fft=MFCC_N_FFT,
        hop_length=MFCC_HOP_LENGTH,
        n_mels=MFCC_N_MELS,
        fmin=0.0,
        fmax=float(sample_rate) / 2.0,
        power=2.0,
    )
    log_mel = np.log(np.maximum(mel_power, 1e-12))
    mfcc = dct(log_mel, type=2, axis=0, norm="ortho")[:MFCC_COUNT]
    return np.asarray(mfcc[1 : MCD_COEFFICIENTS + 1], dtype=np.float64)


def summarize_mcd_by_snr(per_sample: pd.DataFrame) -> pd.DataFrame:
    required = {"comparison", "snr_db", "mcd"}
    missing = sorted(required - set(per_sample.columns))
    if missing:
        raise ValueError(f"per_sample missing columns: {', '.join(missing)}")

    rows = []
    for comparison in MCD_COMPARISONS:
        source = per_sample.loc[per_sample["comparison"] == comparison]
        row = {"comparison": comparison}
        for snr_db in [0.0, 10.0, 20.0]:
            values = source.loc[source["snr_db"].astype(float) == snr_db, "mcd"]
            row[f"{int(snr_db)} dB"] = format_mcd_cell(values)
        rows.append(row)
    return pd.DataFrame(rows, columns=["comparison", "0 dB", "10 dB", "20 dB"])


def format_mcd_cell(values: pd.Series) -> str:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return ""
    median = float(numeric.median())
    q1 = float(numeric.quantile(0.25))
    q3 = float(numeric.quantile(0.75))
    mean = float(numeric.mean())
    sd = float(numeric.std(ddof=1)) if len(numeric) > 1 else 0.0
    return f"{median:.3f} [{q1:.3f}, {q3:.3f}]; {mean:.3f} ± {sd:.3f}"


def _validate_inputs(manifest_path: Path, fnn_checkpoint: Path, unet_checkpoint: Path) -> None:
    for path in [manifest_path, fnn_checkpoint, unet_checkpoint]:
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}")


def _validate_outputs(output_paths: dict[str, Path], overwrite: bool) -> None:
    existing = [str(path) for path in output_paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "MCD output files already exist. Use --overwrite to replace: "
            + ", ".join(existing)
        )


if __name__ == "__main__":
    main()
