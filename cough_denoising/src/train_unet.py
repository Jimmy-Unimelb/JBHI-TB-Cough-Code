from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cough_denoising.src.audio_utils import get_device
from cough_denoising.src.dataset import (
    UNetDenoisingDataset,
    add_grouped_train_val_split,
    build_event_manifest,
)
from cough_denoising.src.models import SmallUNetMask
from cough_denoising.src.plot_results import plot_loss_curve
from cough_denoising.src.train_utils import (
    append_training_log,
    ensure_output_dirs,
    load_config,
    save_checkpoint,
    set_global_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the cough denoising U-Net mask model.")
    parser.add_argument("--config", type=Path, default=Path("cough_denoising/configs/default.yaml"))
    parser.add_argument("--wav_dir", type=Path, required=True)
    parser.add_argument("--textgrid_dir", type=Path, required=True)
    parser.add_argument("--noise_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("cough_denoising/outputs"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--debug_first_n", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    resolved = _resolve_args(args, config)
    train_unet(**resolved)


def train_unet(
    config: dict[str, Any],
    wav_dir: Path,
    textgrid_dir: Path,
    noise_dir: Path,
    output_dir: Path,
    epochs: int,
    batch_size: int,
    debug_first_n: int | None,
) -> dict[str, Path]:
    set_global_seed(int(config["seed"]))
    output_dirs = ensure_output_dirs(output_dir)
    manifest = _build_train_val_manifest(
        wav_dir=wav_dir,
        textgrid_dir=textgrid_dir,
        output_dirs=output_dirs,
        config=config,
        debug_first_n=debug_first_n,
    )
    train_events = manifest.loc[manifest["split"] == "train"].reset_index(drop=True)
    val_events = manifest.loc[manifest["split"] == "val"].reset_index(drop=True)
    if train_events.empty or val_events.empty:
        raise ValueError(
            "U-Net training requires at least one train and one validation source after splitting"
        )

    train_dataset = _make_dataset(train_events, noise_dir, config, mode="train")
    val_dataset = _make_dataset(val_events, noise_dir, config, mode="val")
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    device = get_device()
    unet_config = config["unet"]
    model = SmallUNetMask(channels=unet_config["channels"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(unet_config["lr"]))
    criterion = torch.nn.L1Loss()
    log_path = output_dirs["logs"] / "unet_training_log.csv"
    best_metric = float("inf")
    best_path = output_dirs["checkpoints"] / "best_unet.pt"
    last_path = output_dirs["checkpoints"] / "last_unet.pt"

    for epoch in range(1, int(epochs) + 1):
        train_loss = _run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = _run_epoch(model, val_loader, criterion, None, device)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_l1": train_loss,
            "val_l1": val_loss,
        }
        append_training_log(log_path, row)
        if val_loss < best_metric:
            best_metric = val_loss
            save_checkpoint(
                best_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                config=config,
                best_metric=best_metric,
                extra={"model_type": "unet"},
            )
        save_checkpoint(
            last_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            config=config,
            best_metric=best_metric,
            extra={"model_type": "unet"},
        )

    plot_loss_curve(log_path, output_dirs["figures"] / "unet_loss_curve", "U-Net")
    return {
        "best_checkpoint": best_path,
        "last_checkpoint": last_path,
        "training_log": log_path,
        "manifest": output_dirs["manifests"] / "train_val_events.csv",
    }


def _run_epoch(
    model: SmallUNetMask,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> float:
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_items = 0
    for batch in loader:
        inputs = batch["model_input"].to(device)
        noisy_mag = batch["noisy_mag"].to(device)
        targets = batch["target"].to(device)
        if is_training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(is_training):
            masks = model(inputs)
            denoised_mag = noisy_mag * masks
            loss = criterion(denoised_mag, targets)
            if is_training:
                loss.backward()
                optimizer.step()
        batch_size = int(inputs.shape[0])
        total_loss += float(loss.detach().cpu()) * batch_size
        total_items += batch_size
    if total_items == 0:
        raise ValueError("DataLoader produced no batches")
    return total_loss / float(total_items)


def _build_train_val_manifest(
    wav_dir: Path,
    textgrid_dir: Path,
    output_dirs: dict[str, Path],
    config: dict[str, Any],
    debug_first_n: int | None,
) -> pd.DataFrame:
    events, skips = build_event_manifest(
        wav_dir=wav_dir,
        textgrid_dir=textgrid_dir,
        cough_labels=config["cough_labels"],
        sample_rate=int(config["sample_rate"]),
        debug_first_n=debug_first_n,
    )
    events = add_grouped_train_val_split(
        events,
        val_fraction=float(config["train_val_split"]["val_fraction"]),
        seed=int(config["seed"]),
    )
    manifest_path = output_dirs["manifests"] / "train_val_events.csv"
    skip_path = output_dirs["manifests"] / "train_val_skip_log.csv"
    events.to_csv(manifest_path, index=False)
    skips.to_csv(skip_path, index=False)
    if events.empty:
        raise ValueError("No valid cough events found for U-Net training")
    return events


def _make_dataset(
    events: pd.DataFrame,
    noise_dir: Path,
    config: dict[str, Any],
    mode: str,
) -> UNetDenoisingDataset:
    return UNetDenoisingDataset(
        events=events,
        noise_dir=noise_dir,
        sample_rate=int(config["sample_rate"]),
        snr_levels=config["snr_train"],
        seed=int(config["seed"]),
        n_fft=int(config["n_fft"]),
        win_length=int(config["win_length"]),
        hop_length=int(config["hop_length"]),
        center=bool(config["center"]),
        patch_frames=int(config["unet"]["patch_frames"]),
        patch_stride=int(config["unet"]["patch_stride"]),
        mode=mode,
    )


def _resolve_args(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    unet_config = config.setdefault("unet", {})
    train_val_split = config.setdefault("train_val_split", {})
    resolved_config = {
        **config,
        "sample_rate": int(config.get("sample_rate", 16000)),
        "n_fft": int(config.get("n_fft", 256)),
        "win_length": int(config.get("win_length", 256)),
        "hop_length": int(config.get("hop_length", 64)),
        "center": bool(config.get("center", True)),
        "seed": int(config.get("seed", 76)),
        "cough_labels": [str(value) for value in config.get("cough_labels", ["cough"])],
        "snr_train": [float(value) for value in config.get("snr_train", [0, 5, 10, 15, 20])],
        "train_val_split": {
            **train_val_split,
            "val_fraction": float(train_val_split.get("val_fraction", 0.2)),
        },
        "unet": {
            **unet_config,
            "patch_frames": int(unet_config.get("patch_frames", 128)),
            "patch_stride": int(unet_config.get("patch_stride", 64)),
            "channels": [int(value) for value in unet_config.get("channels", [16, 32, 64, 128])],
            "batch_size": int(args.batch_size or unet_config.get("batch_size", 8)),
            "epochs": int(args.epochs or unet_config.get("epochs", 30)),
            "lr": float(unet_config.get("lr", 0.0003)),
        },
    }
    _validate_first_version_stft_config(resolved_config)
    return {
        "config": resolved_config,
        "wav_dir": Path(args.wav_dir),
        "textgrid_dir": Path(args.textgrid_dir),
        "noise_dir": Path(args.noise_dir),
        "output_dir": Path(args.output_dir),
        "epochs": int(resolved_config["unet"]["epochs"]),
        "batch_size": int(resolved_config["unet"]["batch_size"]),
        "debug_first_n": args.debug_first_n,
    }


def _validate_first_version_stft_config(config: dict[str, Any]) -> None:
    n_fft = int(config["n_fft"])
    if n_fft != 256:
        raise ValueError(
            f"This first-version U-Net pipeline requires n_fft=256, got n_fft={n_fft}. "
            "The current design fixes the STFT frequency dimension at 129 bins."
        )
    patch_frames = int(config["unet"]["patch_frames"])
    if patch_frames != 128:
        raise ValueError(
            f"This first-version U-Net pipeline requires unet.patch_frames=128, "
            f"got patch_frames={patch_frames}. SmallUNetMask expects [B, 1, 129, 128]."
        )


if __name__ == "__main__":
    main()
