"""Export predictions and run artifacts for classification experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence, Union

import joblib
import numpy as np
import pandas as pd


PathLike = Union[str, Path]

DEFAULT_THRESHOLD_NAME = "default_0.5"
SPECIFICITY_THRESHOLD_NAME = "spec70_split_threshold"
PREDICTION_METADATA_COLUMNS = [
    "split",
    "ID",
    "filename",
    "event_stem",
    "cough_mode",
    "tb_status",
    "sound_prediction_score",
    "y_true",
]
PREDICTION_COLUMNS = [
    "task_name",
    "feature_type",
    "model_name",
    "sampling_design",
    "passive_rep",
    "longitudinal_rep",
    "outer_test_fold",
    "selected_inner_val_fold",
    "split",
    "ID",
    "filename",
    "event_stem",
    "cough_mode",
    "tb_status",
    "sound_prediction_score",
    "y_true",
    "p_hat",
    "threshold_default_0_5",
    "y_pred_default_0_5",
    "threshold_spec70_split_threshold",
    "y_pred_spec70_split_threshold",
]
ACTIVATION_METADATA_REQUIRED_COLUMNS = [
    "tb_status",
    "p_hat",
    "split",
    "sampling_design",
    "longitudinal_rep",
    "cough_mode",
    "passive_rep",
    "outer_test_fold",
    "selected_inner_val_fold",
]


def _require_columns(
    table: pd.DataFrame,
    required_columns: Sequence[str],
    *,
    table_name: str,
) -> None:
    missing_columns = [
        column for column in required_columns if column not in table.columns
    ]
    if missing_columns:
        raise ValueError(f"{table_name} is missing required columns: {missing_columns}")


def _ensure_output_available(path: Path, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {path}")


def build_prediction_frame(
    metadata: pd.DataFrame,
    *,
    p_hat: Sequence[float],
    thresholds: Mapping[str, float],
    task_name: str,
    feature_type: str,
    model_name: str,
    passive_rep: int,
    outer_test_fold: int,
    selected_inner_val_fold: int,
    sampling_design: str | None = None,
    longitudinal_rep: int | None = None,
) -> pd.DataFrame:
    """Build a prediction table using the shared classification schema."""
    _require_columns(
        metadata,
        PREDICTION_METADATA_COLUMNS,
        table_name="Prediction metadata",
    )
    if DEFAULT_THRESHOLD_NAME not in thresholds:
        raise ValueError(f"Missing threshold strategy: {DEFAULT_THRESHOLD_NAME}")
    if SPECIFICITY_THRESHOLD_NAME not in thresholds:
        raise ValueError(f"Missing threshold strategy: {SPECIFICITY_THRESHOLD_NAME}")

    probabilities = np.asarray(p_hat, dtype=float)
    if probabilities.ndim != 1:
        raise ValueError(f"p_hat must be one-dimensional, got shape {probabilities.shape}")
    if len(probabilities) != len(metadata):
        raise ValueError(
            f"p_hat length does not match metadata rows: {len(probabilities)} != {len(metadata)}"
        )
    if not np.isfinite(probabilities).all():
        raise ValueError("p_hat contains non-finite values")

    default_threshold = float(thresholds[DEFAULT_THRESHOLD_NAME])
    specificity_threshold = float(thresholds[SPECIFICITY_THRESHOLD_NAME])
    predictions = metadata[PREDICTION_METADATA_COLUMNS].copy()
    if "sampling_design" in metadata.columns:
        predictions["sampling_design"] = metadata["sampling_design"]
    else:
        predictions["sampling_design"] = (
            "" if sampling_design is None else sampling_design
        )
    if "longitudinal_rep" in metadata.columns:
        predictions["longitudinal_rep"] = metadata["longitudinal_rep"]
    else:
        predictions["longitudinal_rep"] = (
            passive_rep if longitudinal_rep is None else longitudinal_rep
        )
    predictions.insert(0, "selected_inner_val_fold", selected_inner_val_fold)
    predictions.insert(0, "outer_test_fold", outer_test_fold)
    predictions.insert(0, "passive_rep", passive_rep)
    predictions.insert(0, "model_name", model_name)
    predictions.insert(0, "feature_type", feature_type)
    predictions.insert(0, "task_name", task_name)
    predictions["p_hat"] = probabilities
    predictions["threshold_default_0_5"] = default_threshold
    predictions["y_pred_default_0_5"] = (probabilities >= default_threshold).astype(int)
    predictions["threshold_spec70_split_threshold"] = specificity_threshold
    predictions["y_pred_spec70_split_threshold"] = (
        probabilities >= specificity_threshold
    ).astype(int)
    return predictions[PREDICTION_COLUMNS]


def _json_ready_thresholds(thresholds: Mapping[str, Any]) -> dict[str, Any]:
    ready: dict[str, Any] = {}
    for name, value in thresholds.items():
        if isinstance(value, Mapping):
            ready[name] = _json_ready_thresholds(value)
        else:
            ready[name] = float(value)
    return ready


def experiment_output_dir(
    output_root: PathLike,
    *,
    task_name: str,
    feature_type: str,
    model_name: str,
    passive_rep: int,
    outer_test_fold: int,
) -> Path:
    """Return the deterministic artifact directory for one selected model."""
    if "tb_non_tb" in task_name:
        task_dir = Path(output_root) / task_name
        if task_name.startswith("longitudinal_tb_non_tb_") and passive_rep != 0:
            task_dir = task_dir / f"rep_{passive_rep:02d}"
        return (
            task_dir
            / feature_type
            / model_name
            / f"outer_fold_{outer_test_fold}"
        )
    return (
        Path(output_root)
        / task_name
        / feature_type
        / model_name
        / f"rep_{passive_rep:02d}"
        / f"outer_fold_{outer_test_fold}"
    )


def write_predictions(
    predictions: pd.DataFrame,
    path: PathLike,
    *,
    overwrite: bool = False,
) -> Path:
    """Write a prediction CSV without overwriting existing files by default."""
    output_path = Path(path)
    _ensure_output_available(output_path, overwrite=overwrite)
    _require_columns(predictions, PREDICTION_COLUMNS, table_name="Predictions")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions[PREDICTION_COLUMNS].to_csv(output_path, index=False)
    return output_path


def write_metadata_json(
    path: PathLike,
    *,
    task_name: str,
    feature_type: str,
    model_name: str,
    passive_rep: int,
    outer_test_fold: int,
    selected_inner_val_fold: int,
    train_folds: Sequence[int],
    val_fold: int,
    test_fold: int,
    thresholds: Mapping[str, float],
    scaler_policy: Mapping[str, Any],
    seed: int,
    overwrite: bool = False,
) -> Path:
    """Write selected-model run metadata as JSON."""
    output_path = Path(path)
    _ensure_output_available(output_path, overwrite=overwrite)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "task_name": task_name,
        "feature_type": feature_type,
        "model_name": model_name,
        "passive_rep": int(passive_rep),
        "outer_test_fold": int(outer_test_fold),
        "selected_inner_val_fold": int(selected_inner_val_fold),
        "train_folds": [int(fold) for fold in train_folds],
        "val_fold": int(val_fold),
        "test_fold": int(test_fold),
        "thresholds": _json_ready_thresholds(thresholds),
        "scaler_policy": dict(scaler_policy),
        "seed": int(seed),
    }
    output_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output_path


def write_scaler_artifact(
    scaler: Any,
    path: PathLike,
    *,
    overwrite: bool = False,
) -> Path:
    """Write a scaler artifact with joblib without overwriting by default."""
    output_path = Path(path)
    _ensure_output_available(output_path, overwrite=overwrite)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, output_path)
    return output_path


def write_activation_outputs(
    output_dir: PathLike,
    split: str,
    activations: np.ndarray,
    metadata: pd.DataFrame,
    *,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Write MLP activations and aligned activation metadata."""
    activation_array = np.asarray(activations, dtype=float)
    if activation_array.ndim != 2:
        raise ValueError(
            f"activations must be two-dimensional, got shape {activation_array.shape}"
        )
    if len(metadata) != activation_array.shape[0]:
        raise ValueError(
            "Activation metadata row count must match activation row count: "
            f"{len(metadata)} != {activation_array.shape[0]}"
        )
    _require_columns(
        metadata,
        ACTIVATION_METADATA_REQUIRED_COLUMNS,
        table_name="Activation metadata",
    )

    directory = Path(output_dir)
    activation_path = directory / f"activations_{split}.npz"
    metadata_path = directory / f"activations_{split}_metadata.csv"
    _ensure_output_available(activation_path, overwrite=overwrite)
    _ensure_output_available(metadata_path, overwrite=overwrite)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(activation_path, activations=activation_array)
    metadata.to_csv(metadata_path, index=False)
    return activation_path, metadata_path
