"""Plotting helpers for cough denoising outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHOD_COLORS = {
    "noisy": "#606060",
    "fnn": "#7884B4",
    "unet": "#F0C0CC",
}

METHOD_LABELS = {
    "noisy": "Noisy",
    "fnn": "FNN",
    "unet": "U-Net",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot cough denoising performance figures.")
    parser.add_argument("--training_logs", type=Path, required=True)
    parser.add_argument("--eval_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_denoising_performance_summary(
        fnn_training_log=args.training_logs / "fnn_training_log.csv",
        unet_training_log=args.training_logs / "unet_training_log.csv",
        summary_by_snr=args.eval_dir / "summary_by_snr.csv",
        per_sample_metrics=args.eval_dir / "per_sample_metrics.csv",
        output_prefix=args.output_dir / "denoising_performance_summary",
    )


def plot_loss_curve(log_csv: Path, output_prefix: Path, title: str) -> dict[str, Path]:
    log_path = Path(log_csv).expanduser()
    if not log_path.is_file():
        raise FileNotFoundError(f"Training log not found: {log_path}")
    log = pd.read_csv(log_path)
    if log.empty:
        raise ValueError(f"Training log is empty: {log_path}")
    if "epoch" not in log.columns:
        raise ValueError(f"Training log must include an epoch column: {log_path}")

    train_column = _first_existing_column(log, ("train_loss", "train_mse", "train_l1"))
    val_column = _first_existing_column(log, ("val_loss", "val_mse", "val_l1"))
    if train_column is None or val_column is None:
        raise ValueError("Training log must include train and validation loss columns")

    prefix = Path(output_prefix).expanduser()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    _set_editable_figure_defaults()

    fig, ax = plt.subplots(figsize=(3.5, 2.6), constrained_layout=True)
    ax.plot(log["epoch"], log[train_column], color="#1f77b4", linewidth=1.8, label="Train")
    ax.plot(log["epoch"], log[val_column], color="#d62728", linewidth=1.8, label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    outputs = {
        "png": prefix.with_suffix(".png"),
        "svg": prefix.with_suffix(".svg"),
        "pdf": prefix.with_suffix(".pdf"),
    }
    for suffix, path in outputs.items():
        save_kwargs = {"dpi": 300} if suffix == "png" else {}
        fig.savefig(path, **save_kwargs)
    plt.close(fig)
    return outputs


def plot_denoising_performance_summary(
    fnn_training_log: Path,
    unet_training_log: Path,
    summary_by_snr: Path,
    per_sample_metrics: Path,
    output_prefix: Path,
) -> dict[str, Path]:
    fnn_log = _load_training_log(fnn_training_log)
    unet_log = _load_training_log(unet_training_log)
    summary = _load_summary(summary_by_snr)
    metrics = _load_metrics(per_sample_metrics)
    prefix = Path(output_prefix).expanduser()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    _set_editable_figure_defaults()

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), constrained_layout=True)
    fig.patch.set_facecolor("white")
    _plot_training_panel(axes[0, 0], fnn_log, unet_log)
    _plot_metric_panel(
        axes[0, 1],
        summary,
        metrics,
        metric="snr_improvement",
        ylabel="SNR improvement (dB)",
    )
    _plot_metric_panel(
        axes[1, 0],
        summary,
        metrics,
        metric="output_snr",
        ylabel="Output SNR (dB)",
    )
    _plot_metric_panel(
        axes[1, 1],
        summary,
        metrics,
        metric="magnitude_l1",
        ylabel="Magnitude L1",
    )
    for ax, label in zip(axes.flat, ["a", "b", "c", "d"]):
        _add_panel_label(ax, label)

    outputs = {
        "png": prefix.with_suffix(".png"),
        "svg": prefix.with_suffix(".svg"),
        "pdf": prefix.with_suffix(".pdf"),
    }
    for suffix, path in outputs.items():
        save_kwargs = {"dpi": 600} if suffix == "png" else {}
        fig.savefig(path, bbox_inches="tight", **save_kwargs)
    plt.close(fig)
    return outputs


def _set_editable_figure_defaults() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 8,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _first_existing_column(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    for column in candidates:
        if column in frame.columns:
            return column
    return None


def _load_training_log(path: Path) -> pd.DataFrame:
    log_path = Path(path).expanduser()
    if not log_path.is_file():
        raise FileNotFoundError(f"Training log not found: {log_path}")
    log = pd.read_csv(log_path)
    required = {"epoch"}
    missing = required - set(log.columns)
    if missing:
        raise ValueError(f"Training log missing columns: {', '.join(sorted(missing))}")
    if _first_existing_column(log, ("train_loss", "train_mse", "train_l1")) is None:
        raise ValueError(f"Training log lacks train loss columns: {log_path}")
    if _first_existing_column(log, ("val_loss", "val_mse", "val_l1")) is None:
        raise ValueError(f"Training log lacks validation loss columns: {log_path}")
    return log


def _load_summary(path: Path) -> pd.DataFrame:
    summary_path = Path(path).expanduser()
    if not summary_path.is_file():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")
    summary = pd.read_csv(summary_path)
    required = {"snr_db", "method", "snr_improvement", "output_snr", "magnitude_l1"}
    missing = required - set(summary.columns)
    if missing:
        raise ValueError(f"summary_by_snr missing columns: {', '.join(sorted(missing))}")
    return summary


def _load_metrics(path: Path) -> pd.DataFrame:
    metrics_path = Path(path).expanduser()
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Per-sample metrics file not found: {metrics_path}")
    metrics = pd.read_csv(metrics_path)
    required = {"snr_db", "method", "snr_improvement", "output_snr", "magnitude_l1"}
    missing = required - set(metrics.columns)
    if missing:
        raise ValueError(f"per_sample_metrics missing columns: {', '.join(sorted(missing))}")
    return metrics


def _plot_training_panel(ax: plt.Axes, fnn_log: pd.DataFrame, unet_log: pd.DataFrame) -> None:
    curves = [
        (fnn_log, "FNN train", _first_existing_column(fnn_log, ("train_loss", "train_mse")), "#7884B4", "-"),
        (fnn_log, "FNN val", _first_existing_column(fnn_log, ("val_loss", "val_mse")), "#7884B4", "--"),
        (unet_log, "U-Net train", _first_existing_column(unet_log, ("train_loss", "train_l1")), "#F0C0CC", "-"),
        (unet_log, "U-Net val", _first_existing_column(unet_log, ("val_loss", "val_l1")), "#F0C0CC", "--"),
    ]
    for log, label, column, color, linestyle in curves:
        if column is None:
            continue
        ax.plot(log["epoch"], log[column], label=label, color=color, linewidth=1.6, linestyle=linestyle)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training convergence", loc="left", fontsize=9)
    ax.legend(fontsize=6, ncol=2)
    _finish_axis(ax)


def _plot_metric_panel(
    ax: plt.Axes,
    summary: pd.DataFrame,
    metrics: pd.DataFrame,
    metric: str,
    ylabel: str,
) -> None:
    plot_summary = summary.loc[summary["snr_db"].astype(str) != "overall"].copy()
    snr_values = _sorted_snr_values(plot_summary["snr_db"])
    methods = [method for method in ["noisy", "fnn", "unet"] if method in set(plot_summary["method"])]
    x = np.arange(len(snr_values), dtype=float)
    width = 0.22
    offsets = np.linspace(-width, width, num=max(len(methods), 1))
    for offset, method in zip(offsets, methods):
        values = []
        errors = []
        for snr in snr_values:
            subset = plot_summary.loc[
                (plot_summary["method"] == method)
                & (pd.to_numeric(plot_summary["snr_db"], errors="coerce") == float(snr))
            ]
            values.append(float(subset[metric].iloc[0]) if not subset.empty else np.nan)
            sample_subset = metrics.loc[
                (metrics["method"] == method)
                & (pd.to_numeric(metrics["snr_db"], errors="coerce") == float(snr))
            ]
            errors.append(_sem(sample_subset[metric]) if not sample_subset.empty else np.nan)
        ax.bar(
            x + offset,
            values,
            yerr=errors,
            width=width,
            color=METHOD_COLORS.get(method, "#A8A8A8"),
            edgecolor="#272727",
            linewidth=0.4,
            capsize=2,
            label=METHOD_LABELS.get(method, method),
        )
    ax.axhline(0.0, color="#767676", linewidth=0.7, linestyle=":") if metric == "snr_improvement" else None
    ax.set_xticks(x)
    ax.set_xticklabels([_format_snr_label(value) for value in snr_values])
    ax.set_xlabel("Input SNR (dB)")
    ax.set_ylabel(ylabel)
    ax.set_title(_metric_title(metric), loc="left", fontsize=9)
    ax.legend(fontsize=6, ncol=len(methods), loc="best")
    _finish_axis(ax)


def _add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.16,
        1.07,
        label,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def _finish_axis(ax: plt.Axes) -> None:
    ax.tick_params(axis="both", labelsize=7, length=3, width=0.7)
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)


def _sorted_snr_values(values: Sequence[object]) -> list[float]:
    numeric = sorted({float(value) for value in pd.to_numeric(pd.Series(values), errors="coerce").dropna()})
    return numeric


def _format_snr_label(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def _metric_title(metric: str) -> str:
    return {
        "snr_improvement": "Denoising gain",
        "output_snr": "Residual error SNR",
        "magnitude_l1": "Spectral magnitude error",
    }.get(metric, metric)


def _sem(values: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if len(numeric) <= 1:
        return 0.0
    return float(numeric.std(ddof=1) / np.sqrt(len(numeric)))


if __name__ == "__main__":
    main()
