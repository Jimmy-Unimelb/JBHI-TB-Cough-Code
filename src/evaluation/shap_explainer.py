"""SHAP eligibility, sampling, and output helpers for handcrafted features."""

from pathlib import Path
from typing import Any, Sequence, Union

import numpy as np
import pandas as pd


PathLike = Union[str, Path]

RANDOM_SEED = 76
HANDCRAFTED_FEATURE_TYPE = "handcrafted"
SUPPORTED_SHAP_MODELS = {"LogisticRegression", "LightGBM", "MLP"}
MODEL_NAME_ALIASES = {
    "logisticregression": "LogisticRegression",
    "logistic_regression": "LogisticRegression",
    "lr": "LogisticRegression",
    "lightgbm": "LightGBM",
    "lgbm": "LightGBM",
    "mlp": "MLP",
}
SHAP_METADATA_COLUMNS = [
    "ID",
    "filename",
    "event_stem",
    "cough_mode",
    "tb_status",
]


def _canonical_model_name(model_name: str) -> str:
    normalized = str(model_name).replace(" ", "").replace("-", "_")
    return MODEL_NAME_ALIASES.get(normalized.lower(), str(model_name))


def is_shap_supported(feature_type: str, model_name: str) -> bool:
    """Return whether SHAP is supported for a feature/model combination."""
    return (
        str(feature_type).lower() == HANDCRAFTED_FEATURE_TYPE
        and _canonical_model_name(model_name) in SUPPORTED_SHAP_MODELS
    )


def sample_shap_background(
    X: np.ndarray,
    *,
    n_background: int,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Sample deterministic background rows for SHAP explainers."""
    X_array = np.asarray(X, dtype=float)
    if X_array.ndim != 2:
        raise ValueError(f"X must be two-dimensional, got shape {X_array.shape}")
    if n_background <= 0:
        raise ValueError(f"n_background must be positive: {n_background}")
    if len(X_array) <= n_background:
        return X_array.copy()

    rng = np.random.default_rng(seed)
    selected = rng.choice(len(X_array), size=n_background, replace=False)
    return X_array[selected].copy()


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


def write_shap_outputs(
    output_dir: PathLike,
    shap_values: np.ndarray,
    metadata: pd.DataFrame,
    feature_names: Sequence[str],
    *,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Write SHAP values and aligned metadata."""
    values = np.asarray(shap_values, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"shap_values must be two-dimensional, got shape {values.shape}")
    names = list(feature_names)
    if values.shape[1] != len(names):
        raise ValueError(
            "SHAP feature count must match feature_names: "
            f"{values.shape[1]} != {len(names)}"
        )
    if len(metadata) != values.shape[0]:
        raise ValueError(
            "SHAP metadata row count must match SHAP value row count: "
            f"{len(metadata)} != {values.shape[0]}"
        )
    _require_columns(metadata, SHAP_METADATA_COLUMNS, table_name="SHAP metadata")

    directory = Path(output_dir)
    shap_path = directory / "shap_values.npz"
    metadata_path = directory / "shap_metadata.csv"
    _ensure_output_available(shap_path, overwrite=overwrite)
    _ensure_output_available(metadata_path, overwrite=overwrite)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(shap_path, shap_values=values, feature_names=np.asarray(names, dtype=object))
    metadata.to_csv(metadata_path, index=False)
    return shap_path, metadata_path


def explain_handcrafted_model(
    model: Any,
    X_background: np.ndarray,
    X_explain: np.ndarray,
    *,
    feature_type: str,
    model_name: str,
) -> np.ndarray:
    """Run a package-specific SHAP explainer for supported handcrafted models."""
    if not is_shap_supported(feature_type, model_name):
        raise ValueError(
            "SHAP is only supported for handcrafted features with "
            f"{sorted(SUPPORTED_SHAP_MODELS)} models"
        )
    try:
        import shap
    except ImportError as exc:
        raise ImportError("SHAP explanation requires the optional shap dependency") from exc

    X_background = np.asarray(X_background, dtype=float)
    X_explain = np.asarray(X_explain, dtype=float)
    canonical_name = _canonical_model_name(model_name)
    if canonical_name == "MLP":
        explainer = shap.DeepExplainer(model, X_background)
        values = explainer.shap_values(X_explain)
    elif canonical_name in {"LogisticRegression", "LightGBM"}:
        explainer = shap.Explainer(model, X_background)
        values = explainer(X_explain).values
    else:
        raise ValueError(f"Unsupported SHAP model: {model_name}")

    if isinstance(values, list):
        values = values[-1]
    return np.asarray(values, dtype=float)
