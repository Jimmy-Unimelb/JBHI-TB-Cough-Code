"""Helpers for TB/non-TB transfer ROC analyses."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


FOLDS = tuple(range(5))


def _positive_label_column(table: pd.DataFrame) -> str:
    if "y_true" in table.columns:
        return "y_true"
    if "label" in table.columns:
        return "label"
    raise ValueError("Target table must contain either 'y_true' or 'label'")


def _validate_fold_predictions(
    target: pd.DataFrame,
    fold_predictions: Mapping[int, Sequence[float]],
) -> dict[int, np.ndarray]:
    missing = [fold for fold in FOLDS if fold not in fold_predictions]
    if missing:
        raise ValueError(f"Missing outer-fold predictions: {missing}")
    validated = {}
    for fold in FOLDS:
        values = np.asarray(fold_predictions[fold], dtype=float)
        if values.ndim != 1:
            raise ValueError(f"Fold {fold} predictions must be one-dimensional")
        if len(values) != len(target):
            raise ValueError(
                f"Fold {fold} prediction length mismatch: "
                f"{len(values)} != {len(target)}"
            )
        if not np.isfinite(values).all():
            raise ValueError(f"Fold {fold} predictions contain non-finite values")
        validated[fold] = values
    return validated


def _base_prediction_frame(
    target: pd.DataFrame,
    *,
    source_series: str,
    target_dataset: str,
) -> pd.DataFrame:
    label_column = _positive_label_column(target)
    columns = [
        column
        for column in ["ID", "filename", "path", "fold", label_column]
        if column in target.columns
    ]
    frame = target[columns].copy()
    if label_column != "y_true":
        frame = frame.rename(columns={label_column: "y_true"})
    frame.insert(0, "target_dataset", target_dataset)
    frame.insert(0, "source_series", source_series)
    return frame


def combine_fold_aware_predictions(
    target: pd.DataFrame,
    fold_predictions: Mapping[int, Sequence[float]],
    *,
    source_series: str,
    target_dataset: str,
) -> pd.DataFrame:
    """Use matched outer-fold predictions when possible, else 5-fold mean.

    Rows with a valid ``fold`` value use the prediction from the same outer fold.
    Rows without a fold assignment use the mean probability across all five
    outer-fold models.
    """
    if "fold" not in target.columns:
        raise ValueError("Fold-aware transfer requires a 'fold' column")
    predictions = _validate_fold_predictions(target, fold_predictions)
    stacked = np.vstack([predictions[fold] for fold in FOLDS])
    p_hat = stacked.mean(axis=0)
    prediction_rule = np.repeat("mean_5fold", len(target)).astype(object)
    prediction_fold = np.repeat(-1, len(target)).astype(int)

    fold_values = pd.to_numeric(target["fold"], errors="coerce")
    for fold in FOLDS:
        mask = fold_values.eq(fold).to_numpy()
        p_hat[mask] = predictions[fold][mask]
        prediction_rule[mask] = "fold_matched"
        prediction_fold[mask] = fold

    frame = _base_prediction_frame(
        target,
        source_series=source_series,
        target_dataset=target_dataset,
    )
    frame["prediction_rule"] = prediction_rule
    frame["prediction_fold"] = prediction_fold
    frame["p_hat"] = p_hat.astype(float)
    return frame


def combine_mean_ensemble_predictions(
    target: pd.DataFrame,
    fold_predictions: Mapping[int, Sequence[float]],
    *,
    source_series: str,
    target_dataset: str,
) -> pd.DataFrame:
    """Average all five outer-fold model probabilities for each target row."""
    predictions = _validate_fold_predictions(target, fold_predictions)
    stacked = np.vstack([predictions[fold] for fold in FOLDS])
    frame = _base_prediction_frame(
        target,
        source_series=source_series,
        target_dataset=target_dataset,
    )
    frame["prediction_rule"] = "mean_5fold"
    frame["prediction_fold"] = -1
    frame["p_hat"] = stacked.mean(axis=0).astype(float)
    return frame


def build_roc_tables(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build ROC source points and one-row-per-series AUC summary."""
    required = {"source_series", "target_dataset", "y_true", "p_hat"}
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError(f"Predictions table is missing columns: {missing}")

    summary_rows = []
    source_rows = []
    group_columns = ["source_series", "target_dataset"]
    for (source_series, target_dataset), group in predictions.groupby(group_columns):
        y_true = group["y_true"].astype(int).to_numpy()
        p_hat = group["p_hat"].astype(float).to_numpy()
        labels = set(y_true.tolist())
        if labels == {0, 1}:
            auc = float(roc_auc_score(y_true, p_hat))
            fpr, tpr, thresholds = roc_curve(y_true, p_hat)
        else:
            auc = float("nan")
            fpr = np.array([0.0, 1.0])
            tpr = np.array([0.0, 1.0])
            thresholds = np.array([float("inf"), float("-inf")])
        counts = pd.Series(y_true).value_counts()
        rule_counts = group["prediction_rule"].value_counts()
        summary_rows.append(
            {
                "source_series": source_series,
                "target_dataset": target_dataset,
                "n_events": int(len(group)),
                "n_non_tb": int(counts.get(0, 0)),
                "n_tb": int(counts.get(1, 0)),
                "n_fold_matched": int(rule_counts.get("fold_matched", 0)),
                "n_mean_5fold": int(rule_counts.get("mean_5fold", 0)),
                "auc": auc,
            }
        )
        for point_index, (x_value, y_value, threshold) in enumerate(
            zip(fpr, tpr, thresholds)
        ):
            source_rows.append(
                {
                    "panel": "roc",
                    "source_series": source_series,
                    "target_dataset": target_dataset,
                    "point_index": point_index,
                    "false_positive_rate": float(x_value),
                    "true_positive_rate": float(y_value),
                    "threshold": float(threshold),
                    "auc": auc,
                }
            )
    summary = pd.DataFrame(summary_rows).sort_values(group_columns).reset_index(drop=True)
    source = pd.DataFrame(source_rows).sort_values(
        [*group_columns, "point_index"]
    ).reset_index(drop=True)
    return summary, source


def plot_transfer_roc(
    roc_source: pd.DataFrame,
    summary: pd.DataFrame,
    output_stem: Path,
    *,
    formats: Sequence[str],
    title: str = "TB/non-TB transfer ROC",
) -> list[Path]:
    """Plot all transfer ROC curves in one figure."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "legend.frameon": False,
        }
    )
    fig, ax = plt.subplots(figsize=(7.2, 5.4), constrained_layout=True)
    ax.plot([0, 1], [0, 1], color="#808080", linewidth=0.8, linestyle="--")
    colors = [
        "#0F4D92",
        "#42949E",
        "#B64342",
        "#9A4D8E",
        "#2F6F73",
        "#8F4A3A",
        "#5B6770",
        "#D97706",
        "#2563EB",
        "#16A34A",
        "#9333EA",
        "#DC2626",
    ]
    linestyles = ["-", "-", "-", "-", "--", "--", "--", "--", ":", ":", ":", ":"]
    summary_lookup = {
        (row.source_series, row.target_dataset): row
        for row in summary.itertuples(index=False)
    }
    for index, ((source_series, target_dataset), group) in enumerate(
        roc_source.groupby(["source_series", "target_dataset"])
    ):
        row = summary_lookup[(source_series, target_dataset)]
        label = f"{source_series} -> {target_dataset} (AUC={row.auc:.3f})"
        ax.plot(
            group["false_positive_rate"],
            group["true_positive_rate"],
            color=colors[index % len(colors)],
            linestyle=linestyles[index % len(linestyles)],
            linewidth=1.2,
            label=label,
        )
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=6)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        path = output_stem.with_suffix(f".{fmt}")
        fig.savefig(path, dpi=300)
        paths.append(path)
    plt.close(fig)
    return paths
