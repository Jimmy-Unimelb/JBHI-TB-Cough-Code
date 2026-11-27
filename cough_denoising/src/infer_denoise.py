from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cough_denoising.src.audio_utils import (
    get_device,
    istft_from_mag_phase,
    load_audio_mono,
    save_audio,
    stft_mag_phase,
)
from cough_denoising.src.models import FNNBaseline, SmallUNetMask
from cough_denoising.src.train_utils import load_checkpoint, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Denoise a cough waveform with a trained model.")
    parser.add_argument("--model_type", choices=["fnn", "unet"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input_wav", type=Path, required=True)
    parser.add_argument("--output_wav", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("cough_denoising/configs/default.yaml"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = _resolve_config(args.config)
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    device = get_device()
    model = _load_model(args.model_type, checkpoint, config, device)
    noisy = load_audio_mono(args.input_wav, int(config["sample_rate"]))
    if args.model_type == "fnn":
        denoised = denoise_with_fnn(noisy, model, config)
    else:
        denoised = denoise_with_unet(noisy, model, config)
    save_audio(args.output_wav, denoised, int(config["sample_rate"]))


def denoise_with_fnn(
    noisy_waveform: torch.Tensor,
    model: torch.nn.Module,
    config: dict[str, Any],
) -> torch.Tensor:
    noisy_mag, noisy_phase = stft_mag_phase(
        noisy_waveform,
        int(config["n_fft"]),
        int(config["win_length"]),
        int(config["hop_length"]),
        bool(config["center"]),
    )
    predicted_mag = predict_fnn_magnitude(noisy_mag, model, config)
    return istft_from_mag_phase(
        predicted_mag,
        noisy_phase,
        int(noisy_waveform.numel()),
        int(config["n_fft"]),
        int(config["win_length"]),
        int(config["hop_length"]),
        bool(config["center"]),
    )


def denoise_with_unet(
    noisy_waveform: torch.Tensor,
    model: torch.nn.Module,
    config: dict[str, Any],
) -> torch.Tensor:
    noisy_mag, noisy_phase = stft_mag_phase(
        noisy_waveform,
        int(config["n_fft"]),
        int(config["win_length"]),
        int(config["hop_length"]),
        bool(config["center"]),
    )
    mask = predict_unet_mask(noisy_mag, model, config)
    denoised_mag = noisy_mag * mask
    return istft_from_mag_phase(
        denoised_mag,
        noisy_phase,
        int(noisy_waveform.numel()),
        int(config["n_fft"]),
        int(config["win_length"]),
        int(config["hop_length"]),
        bool(config["center"]),
    )


def predict_fnn_magnitude(
    noisy_mag: torch.Tensor,
    model: torch.nn.Module,
    config: dict[str, Any],
) -> torch.Tensor:
    if noisy_mag.ndim != 2:
        raise ValueError(f"noisy_mag must have shape [129, T], got: {tuple(noisy_mag.shape)}")
    _validate_first_version_stft_config(config)
    context_frames = int(config["fnn"]["context_frames"])
    predicted_mag = noisy_mag.detach().clone()
    if noisy_mag.shape[1] < context_frames:
        return predicted_mag

    device = _model_device(model)
    model.eval()
    contexts = []
    for frame_index in range(context_frames - 1, noisy_mag.shape[1]):
        context = noisy_mag[:, frame_index - context_frames + 1 : frame_index + 1]
        contexts.append(context.contiguous().reshape(-1))
    with torch.no_grad():
        inputs = torch.stack(contexts).to(device)
        predictions = model(inputs).detach().cpu().to(noisy_mag.dtype)
    predicted_mag[:, context_frames - 1 :] = predictions.T
    return torch.clamp_min(predicted_mag, 0.0)


def predict_unet_mask(
    noisy_mag: torch.Tensor,
    model: torch.nn.Module,
    config: dict[str, Any],
) -> torch.Tensor:
    if noisy_mag.ndim != 2:
        raise ValueError(f"noisy_mag must have shape [129, T], got: {tuple(noisy_mag.shape)}")
    _validate_first_version_stft_config(config)
    patch_frames = int(config["unet"]["patch_frames"])
    patch_stride = int(config["unet"]["patch_stride"])
    if patch_frames != 128:
        raise ValueError(f"U-Net inference requires patch_frames=128, got: {patch_frames}")
    if patch_stride <= 0:
        raise ValueError(f"patch_stride must be positive, got: {patch_stride}")

    frame_count = int(noisy_mag.shape[1])
    padded_mag = _pad_frames(noisy_mag, max(frame_count, patch_frames))
    starts = _patch_starts(padded_mag.shape[1], patch_frames, patch_stride)
    mask_sum = torch.zeros_like(padded_mag)
    mask_count = torch.zeros_like(padded_mag)
    device = _model_device(model)
    model.eval()
    with torch.no_grad():
        for start in starts:
            patch = padded_mag[:, start : start + patch_frames].unsqueeze(0).unsqueeze(0)
            model_input = torch.log1p(patch).to(device)
            predicted = model(model_input).detach().cpu().squeeze(0).squeeze(0)
            mask_sum[:, start : start + patch_frames] += predicted.to(mask_sum.dtype)
            mask_count[:, start : start + patch_frames] += 1.0
    full_mask = mask_sum / torch.clamp_min(mask_count, 1.0)
    return full_mask[:, :frame_count].clamp(0.0, 1.0)


def _load_model(
    model_type: str,
    checkpoint: dict[str, Any],
    config: dict[str, Any],
    device: torch.device,
) -> torch.nn.Module:
    if model_type == "fnn":
        model = FNNBaseline(
            input_dim=129 * int(config["fnn"]["context_frames"]),
            hidden_dim=int(config["fnn"]["hidden_dim"]),
            output_dim=129,
            dropout=float(config["fnn"]["dropout"]),
        )
    elif model_type == "unet":
        model = SmallUNetMask(channels=config["unet"]["channels"])
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def _resolve_config(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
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
            f"This first-version inference pipeline requires n_fft=256, got n_fft={n_fft}. "
            "The current design fixes the STFT frequency dimension at 129 bins."
        )


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _pad_frames(magnitude: torch.Tensor, min_frames: int) -> torch.Tensor:
    if min_frames <= magnitude.shape[1]:
        return magnitude
    padded = torch.zeros(
        (magnitude.shape[0], int(min_frames)),
        dtype=magnitude.dtype,
        device=magnitude.device,
    )
    padded[:, : magnitude.shape[1]] = magnitude
    return padded


def _patch_starts(frame_count: int, patch_frames: int, patch_stride: int) -> list[int]:
    last_start = max(0, int(frame_count) - int(patch_frames))
    starts = list(range(0, last_start + 1, int(patch_stride)))
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


if __name__ == "__main__":
    main()
