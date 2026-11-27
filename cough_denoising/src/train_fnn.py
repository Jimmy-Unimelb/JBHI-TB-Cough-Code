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
    FNNDenoisingDataset,
    add_grouped_train_val_split,
    build_event_manifest,
)
from cough_denoising.src.models import FNNBaseline
from cough_denoising.src.plot_results import plot_loss_curve
from cough_denoising.src.train_utils import (
    append_training_log,
    ensure_output_dirs,
    load_config,
    save_checkpoint,
    set_global_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the cough denoising FNN baseline.")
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
    train_fnn(**resolved)


def train_fnn(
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
            "FNN training requires at least one train and one validation source after splitting"
        )

    train_dataset = _make_dataset(train_events, noise_dir, config, mode="train")
    val_dataset = _make_dataset(val_events, noise_dir, config, mode="val")
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    device = get_device()
    fnn_config = config["fnn"]
    freq_bins = _freq_bins(config)
    model = FNNBaseline(
        input_dim=freq_bins * int(fnn_config["context_frames"]),
        hidden_dim=int(fnn_config["hidden_dim"]),
        output_dim=freq_bins,
        dropout=float(fnn_config["dropout"]),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(fnn_config["lr"]))
    criterion = torch.nn.MSELoss()
    log_path = output_dirs["logs"] / "fnn_training_log.csv"
    best_metric = float("inf")
    best_path = output_dirs["checkpoints"] / "best_fnn.pt"
    last_path = output_dirs["checkpoints"] / "last_fnn.pt"

    for epoch in range(1, int(epochs) + 1):
        train_loss = _run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = _run_epoch(model, val_loader, criterion, None, device)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_mse": train_loss,
            "val_mse": val_loss,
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
                extra={"model_type": "fnn"},
            )
        save_checkpoint(
            last_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            config=config,
            best_metric=best_metric,
            extra={"model_type": "fnn"},
        )

    plot_loss_curve(log_path, output_dirs["figures"] / "fnn_loss_curve", "FNN")
    return {
        "best_checkpoint": best_path,
        "last_checkpoint": last_path,
        "training_log": log_path,
        "manifest": output_dirs["manifests"] / "train_val_events.csv",
    }


def _run_epoch(
    model: FNNBaseline,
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
        targets = batch["target"].to(device)
        if is_training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(is_training):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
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
        raise ValueError("No valid cough events found for FNN training")
    return events


def _make_dataset(
    events: pd.DataFrame,
    noise_dir: Path,
    config: dict[str, Any],
    mode: str,
) -> FNNDenoisingDataset:
    return FNNDenoisingDataset(
        events=events,
        noise_dir=noise_dir,
        sample_rate=int(config["sample_rate"]),
        snr_levels=config["snr_train"],
        seed=int(config["seed"]),
        n_fft=int(config["n_fft"]),
        win_length=int(config["win_length"]),
        hop_length=int(config["hop_length"]),
        center=bool(config["center"]),
        context_frames=int(config["fnn"]["context_frames"]),
        mode=mode,
    )


def _resolve_args(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    fnn_config = config.setdefault("fnn", {})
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
        "fnn": {
            **fnn_config,
            "context_frames": int(fnn_config.get("context_frames", 8)),
            "hidden_dim": int(fnn_config.get("hidden_dim", 1024)),
            "dropout": float(fnn_config.get("dropout", 0.1)),
            "batch_size": int(args.batch_size or fnn_config.get("batch_size", 512)),
            "epochs": int(args.epochs or fnn_config.get("epochs", 30)),
            "lr": float(fnn_config.get("lr", 0.001)),
        },
    }
    _validate_first_version_stft_config(resolved_config)
    return {
        "config": resolved_config,
        "wav_dir": Path(args.wav_dir),
        "textgrid_dir": Path(args.textgrid_dir),
        "noise_dir": Path(args.noise_dir),
        "output_dir": Path(args.output_dir),
        "epochs": int(resolved_config["fnn"]["epochs"]),
        "batch_size": int(resolved_config["fnn"]["batch_size"]),
        "debug_first_n": args.debug_first_n,
    }


def _freq_bins(config: dict[str, Any]) -> int:
    return int(config["n_fft"]) // 2 + 1


def _validate_first_version_stft_config(config: dict[str, Any]) -> None:
    n_fft = int(config["n_fft"])
    if n_fft != 256:
        raise ValueError(
            f"This first-version FNN pipeline requires n_fft=256, got n_fft={n_fft}. "
            "The current design fixes the STFT frequency dimension at 129 bins."
        )


if __name__ == "__main__":
    main()
