from __future__ import annotations

import argparse
import shutil
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cough_denoising.src.audio_utils import (
    compute_input_snr,
    compute_output_snr,
    load_audio_mono,
    save_audio,
    stft_mag_phase,
)
from cough_denoising.src.infer_denoise import denoise_with_fnn, denoise_with_unet, _load_model
from cough_denoising.src.train_utils import ensure_output_dirs, load_checkpoint, load_config


METRIC_COLUMNS = [
    "sample_id",
    "method",
    "snr_db",
    "input_snr",
    "output_snr",
    "snr_improvement",
    "magnitude_mse",
    "magnitude_l1",
    "estimate_path",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate cough denoising checkpoints.")
    parser.add_argument("--config", type=Path, default=Path("cough_denoising/configs/default.yaml"))
    parser.add_argument("--test_manifest", type=Path, required=True)
    parser.add_argument("--fnn_checkpoint", type=Path, required=True)
    parser.add_argument("--unet_checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("cough_denoising/outputs"))
    parser.add_argument("--debug_first_n", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate(
        config=load_config(args.config),
        test_manifest=args.test_manifest,
        fnn_checkpoint=args.fnn_checkpoint,
        unet_checkpoint=args.unet_checkpoint,
        output_dir=args.output_dir,
        debug_first_n=args.debug_first_n,
    )


def evaluate(
    config: dict[str, Any],
    test_manifest: Path,
    fnn_checkpoint: Path,
    unet_checkpoint: Path,
    output_dir: Path,
    debug_first_n: int | None = None,
) -> dict[str, Path]:
    config = _resolve_config(config)
    output_dirs = ensure_output_dirs(output_dir)
    manifest = pd.read_csv(test_manifest)
    _validate_manifest(manifest)
    if debug_first_n is not None:
        if debug_first_n < 0:
            raise ValueError(f"debug_first_n must be non-negative, got: {debug_first_n}")
        manifest = manifest.head(int(debug_first_n)).copy()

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
        rows.extend(_evaluate_row(manifest_row, config, fnn_model, unet_model, output_dirs))

    metrics = pd.DataFrame(rows, columns=METRIC_COLUMNS)
    metrics_path = output_dirs["eval"] / "per_sample_metrics.csv"
    summary_path = output_dirs["eval"] / "summary_by_snr.csv"
    metrics.to_csv(metrics_path, index=False)
    _summarize_by_snr(metrics).to_csv(summary_path, index=False)
    return {"per_sample_metrics": metrics_path, "summary_by_snr": summary_path}


def _evaluate_row(
    row: pd.Series,
    config: dict[str, Any],
    fnn_model: torch.nn.Module,
    unet_model: torch.nn.Module,
    output_dirs: dict[str, Path],
) -> list[dict[str, Any]]:
    sample_rate = int(config["sample_rate"])
    sample_id = str(row["sample_id"])
    reference = load_audio_mono(Path(row["reference_cough_path"]), sample_rate)
    scaled_noise = load_audio_mono(Path(row["scaled_noise_path"]), sample_rate)
    noisy = load_audio_mono(Path(row["noisy_test_path"]), sample_rate)
    input_snr = float(compute_input_snr(reference, scaled_noise))

    clean_example = output_dirs["examples"] / "clean_reference" / f"{sample_id}.wav"
    noisy_example = output_dirs["examples"] / "noisy" / f"{sample_id}.wav"
    _copy_or_write(Path(row["reference_cough_path"]), clean_example, reference, sample_rate)
    _copy_or_write(Path(row["noisy_test_path"]), noisy_example, noisy, sample_rate)

    fnn_estimate = denoise_with_fnn(noisy, fnn_model, config)
    unet_estimate = denoise_with_unet(noisy, unet_model, config)
    fnn_path = output_dirs["examples"] / "fnn_denoised" / f"{sample_id}.wav"
    unet_path = output_dirs["examples"] / "unet_denoised" / f"{sample_id}.wav"
    save_audio(fnn_path, fnn_estimate, sample_rate)
    save_audio(unet_path, unet_estimate, sample_rate)

    return [
        _metric_row(sample_id, "noisy", row["snr_db"], reference, noisy, input_snr, noisy_example, config),
        _metric_row(sample_id, "fnn", row["snr_db"], reference, fnn_estimate, input_snr, fnn_path, config),
        _metric_row(sample_id, "unet", row["snr_db"], reference, unet_estimate, input_snr, unet_path, config),
    ]


def _metric_row(
    sample_id: str,
    method: str,
    snr_db: float,
    reference: torch.Tensor,
    estimate: torch.Tensor,
    input_snr: float,
    estimate_path: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    output_snr = float(compute_output_snr(reference, estimate))
    magnitude_mse, magnitude_l1 = _magnitude_errors(reference, estimate, config)
    return {
        "sample_id": sample_id,
        "method": method,
        "snr_db": float(snr_db),
        "input_snr": input_snr,
        "output_snr": output_snr,
        "snr_improvement": output_snr - input_snr,
        "magnitude_mse": magnitude_mse,
        "magnitude_l1": magnitude_l1,
        "estimate_path": str(estimate_path),
    }


def _magnitude_errors(
    reference: torch.Tensor,
    estimate: torch.Tensor,
    config: dict[str, Any],
) -> tuple[float, float]:
    reference_mag, _ = stft_mag_phase(
        reference,
        int(config["n_fft"]),
        int(config["win_length"]),
        int(config["hop_length"]),
        bool(config["center"]),
    )
    estimate_mag, _ = stft_mag_phase(
        estimate,
        int(config["n_fft"]),
        int(config["win_length"]),
        int(config["hop_length"]),
        bool(config["center"]),
    )
    diff = estimate_mag - reference_mag
    return float(torch.mean(diff**2)), float(torch.mean(torch.abs(diff)))


def _summarize_by_snr(metrics: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        metrics.groupby(["snr_db", "method"], dropna=False)[
            ["input_snr", "output_snr", "snr_improvement", "magnitude_mse", "magnitude_l1"]
        ]
        .mean()
        .reset_index()
    )
    overall = (
        metrics.groupby(["method"], dropna=False)[
            ["input_snr", "output_snr", "snr_improvement", "magnitude_mse", "magnitude_l1"]
        ]
        .mean()
        .reset_index()
    )
    overall.insert(0, "snr_db", "overall")
    grouped["snr_db"] = grouped["snr_db"].astype(float).astype(str)
    return pd.concat([grouped, overall], ignore_index=True)


def _copy_or_write(source: Path, destination: Path, waveform: torch.Tensor, sample_rate: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        shutil.copyfile(source, destination)
    else:
        save_audio(destination, waveform, sample_rate)


def _resolve_config(config: dict[str, Any]) -> dict[str, Any]:
    config = {
        **config,
        "sample_rate": int(config.get("sample_rate", 16000)),
        "n_fft": int(config.get("n_fft", 256)),
        "win_length": int(config.get("win_length", 256)),
        "hop_length": int(config.get("hop_length", 64)),
        "center": bool(config.get("center", True)),
        "fnn": {
            **config.get("fnn", {}),
            "context_frames": int(config.get("fnn", {}).get("context_frames", 8)),
            "hidden_dim": int(config.get("fnn", {}).get("hidden_dim", 1024)),
            "dropout": float(config.get("fnn", {}).get("dropout", 0.1)),
        },
        "unet": {
            **config.get("unet", {}),
            "patch_frames": int(config.get("unet", {}).get("patch_frames", 128)),
            "patch_stride": int(config.get("unet", {}).get("patch_stride", 64)),
            "channels": [
                int(value) for value in config.get("unet", {}).get("channels", [16, 32, 64, 128])
            ],
        },
    }
    _validate_first_version_stft_config(config)
    return config


def _validate_first_version_stft_config(config: dict[str, Any]) -> None:
    n_fft = int(config["n_fft"])
    if n_fft != 256:
        raise ValueError(
            f"This first-version evaluation pipeline requires n_fft=256, got n_fft={n_fft}. "
            "The current design fixes the STFT frequency dimension at 129 bins."
        )
    patch_frames = int(config["unet"]["patch_frames"])
    if patch_frames != 128:
        raise ValueError(
            f"This first-version evaluation pipeline requires unet.patch_frames=128, "
            f"got patch_frames={patch_frames}."
        )


def _validate_manifest(manifest: pd.DataFrame) -> None:
    required = {
        "sample_id",
        "snr_db",
        "reference_cough_path",
        "scaled_noise_path",
        "noisy_test_path",
    }
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise ValueError(f"test_manifest missing required columns: {', '.join(missing)}")
    for column in ["reference_cough_path", "scaled_noise_path", "noisy_test_path"]:
        missing_paths = [str(value) for value in manifest[column] if not Path(str(value)).is_file()]
        if missing_paths:
            raise FileNotFoundError(f"{column} contains missing files: {', '.join(missing_paths[:3])}")


if __name__ == "__main__":
    main()
