"""Threshold-transparent binary classification metrics."""

from __future__ import annotations

from typing import Mapping

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


DEFAULT_THRESHOLD = 0.5
TARGET_SPECIFICITY = 0.70
DEFAULT_THRESHOLD_NAME = "default_0.5"
SPECIFICITY_THRESHOLD_NAME = "spec70_split_threshold"


def _as_1d_array(values: np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    return array


def _validate_labels_and_probabilities(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    y = _as_1d_array(y_true, name="y_true").astype(int)
    p = _as_1d_array(y_prob, name="y_prob").astype(float)
    if len(y) != len(p):
        raise ValueError(f"y_true and y_prob length mismatch: {len(y)} != {len(p)}")
    if not np.isfinite(p).all():
        raise ValueError("y_prob contains non-finite values")
    invalid_labels = ~np.isin(y, [0, 1])
    if invalid_labels.any():
        raise ValueError("y_true must contain only binary labels 0 and 1")
    return y, p


def safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Return AUROC, or nan when labels contain a single class."""
    y, p = _validate_labels_and_probabilities(y_true, y_prob)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def safe_prauc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Return AUPRC, or nan when labels contain a single class."""
    y, p = _validate_labels_and_probabilities(y_true, y_prob)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, p))


def pick_threshold_by_specificity(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_spec: float = TARGET_SPECIFICITY,
) -> float:
    """Pick the lowest split threshold with specificity at least target_spec."""
    y, p = _validate_labels_and_probabilities(y_true, y_prob)
    if len(np.unique(y)) < 2:
        return DEFAULT_THRESHOLD
    negatives = int((y == 0).sum())
    if negatives == 0:
        return DEFAULT_THRESHOLD

    valid_thresholds = []
    thresholds = sorted(set(p))
    if thresholds:
        thresholds.append(float(np.nextafter(max(thresholds), np.inf)))
    for threshold in thresholds:
        y_pred = p >= threshold
        specificity = float(((y_pred == 0) & (y == 0)).sum() / negatives)
        if specificity >= target_spec:
            valid_thresholds.append(float(threshold))
    if not valid_thresholds:
        return DEFAULT_THRESHOLD
    return min(valid_thresholds)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float | np.ndarray,
) -> dict[str, float]:
    """Compute probability metrics and thresholded binary metrics."""
    y, p = _validate_labels_and_probabilities(y_true, y_prob)
    threshold_array = np.asarray(threshold, dtype=float)
    if threshold_array.ndim == 0:
        y_pred = (p >= float(threshold_array)).astype(int)
    else:
        threshold_array = _as_1d_array(threshold_array, name="threshold")
        if len(threshold_array) != len(p):
            raise ValueError(
                f"threshold length mismatch: {len(threshold_array)} != {len(p)}"
            )
        if not np.isfinite(threshold_array).all():
            raise ValueError("threshold contains non-finite values")
        y_pred = (p >= threshold_array).astype(int)

    tp = int(((y_pred == 1) & (y == 1)).sum())
    fp = int(((y_pred == 1) & (y == 0)).sum())
    tn = int(((y_pred == 0) & (y == 0)).sum())
    fn = int(((y_pred == 0) & (y == 1)).sum())
    total = len(y)

    sensitivity_denominator = tp + fn
    specificity_denominator = tn + fp
    return {
        "auroc": safe_auc(y, p),
        "auprc": safe_prauc(y, p),
        "accuracy": float((tp + tn) / total) if total else float("nan"),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "sensitivity": (
            float(tp / sensitivity_denominator)
            if sensitivity_denominator
            else float("nan")
        ),
        "specificity": (
            float(tn / specificity_denominator)
            if specificity_denominator
            else float("nan")
        ),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def build_thresholds(y_val: np.ndarray, p_val: np.ndarray) -> dict[str, float]:
    """Build predefined operating thresholds from one prediction split."""
    return {
        DEFAULT_THRESHOLD_NAME: DEFAULT_THRESHOLD,
        SPECIFICITY_THRESHOLD_NAME: pick_threshold_by_specificity(y_val, p_val),
    }


def build_metrics_rows(
    split_predictions: Mapping[str, tuple[np.ndarray, np.ndarray]],
    thresholds: Mapping[str, Mapping[str, float]] | None = None,
) -> list[dict[str, float | str]]:
    """Return long-format metrics rows for each split and threshold strategy."""
    rows: list[dict[str, float | str]] = []
    for split, (y_true, y_prob) in split_predictions.items():
        split_thresholds = (
            build_thresholds(y_true, y_prob)
            if thresholds is None
            else thresholds[split]
        )
        for threshold_strategy, threshold in split_thresholds.items():
            metrics = compute_binary_metrics(y_true, y_prob, threshold)
            rows.append(
                {
                    "split": split,
                    "threshold_strategy": threshold_strategy,
                    "threshold": float(threshold),
                    **metrics,
                }
            )
    return rows
