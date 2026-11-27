"""Lightweight plotting helpers for classification summaries."""

from pathlib import Path
from typing import Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve


PathLike = Union[str, Path]
THRESHOLD_COLUMNS = {
    "default_0.5": "threshold_default_0_5",
    "spec70_split_threshold": "threshold_spec70_split_threshold",
}


def _test_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    if "split" not in predictions.columns:
        return predictions
    return predictions.loc[predictions["split"].eq("test")].copy()


def _save_figure(fig: plt.Figure, output_path: PathLike) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_pooled_roc(predictions: pd.DataFrame, output_path: PathLike) -> Path:
    """Save a pooled outer-test ROC curve."""
    pooled = _test_predictions(predictions)
    fpr, tpr, _ = roc_curve(pooled["y_true"].to_numpy(), pooled["p_hat"].to_numpy())
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(fpr, tpr, color="black", linewidth=1.5)
    ax.plot([0, 1], [0, 1], color="0.7", linestyle="--", linewidth=1.0)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Pooled ROC")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return _save_figure(fig, output_path)


def plot_pooled_pr_curve(predictions: pd.DataFrame, output_path: PathLike) -> Path:
    """Save a pooled outer-test precision-recall curve."""
    pooled = _test_predictions(predictions)
    precision, recall, _ = precision_recall_curve(
        pooled["y_true"].to_numpy(),
        pooled["p_hat"].to_numpy(),
    )
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(recall, precision, color="black", linewidth=1.5)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Pooled PR")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return _save_figure(fig, output_path)


def plot_confusion_matrix(
    predictions: pd.DataFrame,
    output_path: PathLike,
    *,
    threshold_strategy: str,
) -> Path:
    """Save a confusion matrix for one threshold strategy."""
    if threshold_strategy not in THRESHOLD_COLUMNS:
        raise ValueError(f"Unknown threshold strategy: {threshold_strategy}")
    pooled = _test_predictions(predictions)
    threshold_column = THRESHOLD_COLUMNS[threshold_strategy]
    thresholds = pooled[threshold_column].to_numpy(dtype=float)
    y_pred = (pooled["p_hat"].to_numpy() >= thresholds).astype(int)
    matrix = confusion_matrix(pooled["y_true"].to_numpy(), y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(4, 4))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1], labels=["True 0", "True 1"])
    ax.set_title(f"Confusion matrix ({threshold_strategy})")
    for row in range(2):
        for column in range(2):
            ax.text(column, row, int(matrix[row, column]), ha="center", va="center")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    return _save_figure(fig, output_path)


def plot_rep_level_comparison(
    rep_summary: pd.DataFrame,
    output_path: PathLike,
    *,
    metric: str,
) -> Path:
    """Save a compact rep-level model comparison plot for one metric."""
    metric_column = metric
    if metric_column not in rep_summary.columns:
        raise ValueError(f"Rep summary is missing metric column: {metric_column}")

    grouped = (
        rep_summary.groupby(["feature_type", "model_name", "threshold_strategy"], sort=True)[
            metric_column
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    labels = [
        f"{row.feature_type}\n{row.model_name}\n{row.threshold_strategy}"
        for row in grouped.itertuples(index=False)
    ]
    x = np.arange(len(grouped))
    fig, ax = plt.subplots(figsize=(max(4, len(grouped) * 1.4), 4))
    ax.bar(x, grouped["mean"], yerr=grouped["std"].fillna(0.0), color="0.25")
    ax.set_xticks(x, labels=labels, rotation=30, ha="right")
    ax.set_ylabel(metric)
    ax.set_title("Rep-level comparison")
    return _save_figure(fig, output_path)
