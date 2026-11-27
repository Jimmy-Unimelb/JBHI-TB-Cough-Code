"""Create model-ready feature matrices and train-only scalers."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


PathLike = Union[str, Path]

TARGET_COLUMN = "y_true"
EMBEDDING_PATH_COLUMN = "embedding_path"
FEATURE_CACHE_ROW_INDEX_COLUMN = "__feature_cache_row_index"
RESERVED_COLUMNS = {
    "ID",
    "filename",
    "event_stem",
    "cough_mode",
    "tb_status",
    "sound_prediction_score",
    TARGET_COLUMN,
    "sampling_design",
    "longitudinal_rep",
    "passive_rep",
    "fold",
    "split",
    "path",
    "label",
    "feature_source",
    "augmentation",
    EMBEDDING_PATH_COLUMN,
    FEATURE_CACHE_ROW_INDEX_COLUMN,
}


@dataclass
class FeatureMatrix:
    X: np.ndarray
    y: np.ndarray
    metadata: pd.DataFrame
    feature_names: list[str]


@dataclass(frozen=True)
class EmbeddingMatrixCache:
    matrix_path: Path
    index_path: Path
    metadata_path: Path
    feature_names: list[str]
    row_index_column: str = FEATURE_CACHE_ROW_INDEX_COLUMN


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


def _target_array(df: pd.DataFrame) -> np.ndarray:
    _require_columns(df, [TARGET_COLUMN], table_name="Feature table")
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if y.isna().any():
        raise ValueError("Feature table contains missing or non-numeric y_true values")
    return y.astype(int).to_numpy()


def _assert_finite_matrix(X: np.ndarray, *, table_name: str) -> None:
    if not np.isfinite(X).all():
        raise ValueError(f"{table_name} contains non-finite values")


def build_handcrafted_matrix(
    df: pd.DataFrame,
    *,
    expected_dim: int = 92,
) -> FeatureMatrix:
    """Infer handcrafted feature columns and return a numeric design matrix."""
    feature_names = [
        column for column in df.columns if column not in RESERVED_COLUMNS
    ]
    if len(feature_names) != expected_dim:
        raise ValueError(
            f"Expected {expected_dim} handcrafted features, found {len(feature_names)}"
        )

    X = df[feature_names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    _assert_finite_matrix(X, table_name="Handcrafted feature table")
    metadata = df[[column for column in df.columns if column in RESERVED_COLUMNS]].copy()
    return FeatureMatrix(
        X=X,
        y=_target_array(df),
        metadata=metadata,
        feature_names=feature_names,
    )


def _resolve_embedding_path(path_value: object, *, project_root: Path) -> Path:
    if not isinstance(path_value, (str, Path)) or not str(path_value).strip():
        raise ValueError("Embedding metadata contains a missing embedding_path")
    embedding_path = Path(path_value).expanduser()
    if not embedding_path.is_absolute():
        embedding_path = project_root / embedding_path
    return embedding_path


def build_embedding_matrix(
    df: pd.DataFrame,
    *,
    project_root: PathLike,
) -> FeatureMatrix:
    """Load embedding vectors from embedding_path into a numeric design matrix."""
    _require_columns(df, [TARGET_COLUMN, EMBEDDING_PATH_COLUMN], table_name="Embedding metadata")
    root = Path(project_root).expanduser()
    vectors = []
    expected_shape = None
    for path_value in df[EMBEDDING_PATH_COLUMN]:
        embedding_path = _resolve_embedding_path(path_value, project_root=root)
        if not embedding_path.is_file():
            raise FileNotFoundError(f"Embedding file not found: {embedding_path}")
        vector = np.load(embedding_path)
        vector = np.asarray(vector, dtype=float)
        if vector.ndim != 1:
            raise ValueError(f"Embedding vector must be one-dimensional: {embedding_path}")
        if not np.isfinite(vector).all():
            raise ValueError(f"Embedding vector contains non-finite values: {embedding_path}")
        if expected_shape is None:
            expected_shape = vector.shape
        elif vector.shape != expected_shape:
            raise ValueError(
                "Embedding vectors have inconsistent dimensions: "
                f"expected {expected_shape[0]}, found {vector.shape[0]}"
            )
        vectors.append(vector)

    if vectors:
        X = np.vstack(vectors)
    else:
        X = np.empty((0, 0), dtype=float)
    feature_names = [f"embedding_{index}" for index in range(X.shape[1])]
    return FeatureMatrix(
        X=X,
        y=_target_array(df),
        metadata=df.copy(),
        feature_names=feature_names,
    )


def _resolved_embedding_paths(
    df: pd.DataFrame,
    *,
    project_root: Path,
) -> list[Path]:
    _require_columns(df, [EMBEDDING_PATH_COLUMN], table_name="Embedding metadata")
    return [
        _resolve_embedding_path(path_value, project_root=project_root)
        for path_value in df[EMBEDDING_PATH_COLUMN]
    ]


def _cache_index_matches(index_path: Path, embedding_paths: Sequence[Path]) -> bool:
    if not index_path.is_file():
        return False
    try:
        cached = pd.read_csv(index_path)
    except Exception:
        return False
    required_columns = {"row_index", "embedding_path"}
    if not required_columns.issubset(cached.columns):
        return False
    if len(cached) != len(embedding_paths):
        return False
    expected_paths = [str(path) for path in embedding_paths]
    return cached["embedding_path"].astype(str).tolist() == expected_paths


def prepare_embedding_matrix_cache(
    df: pd.DataFrame,
    *,
    project_root: PathLike,
    cache_dir: PathLike,
    overwrite: bool = False,
) -> tuple[pd.DataFrame, EmbeddingMatrixCache]:
    """Create or reuse a disk-backed embedding matrix for an aligned table."""
    _require_columns(df, [TARGET_COLUMN, EMBEDDING_PATH_COLUMN], table_name="Embedding metadata")
    root = Path(project_root).expanduser()
    cache_root = Path(cache_dir).expanduser()
    cache_root.mkdir(parents=True, exist_ok=True)
    matrix_path = cache_root / "matrix.npy"
    index_path = cache_root / "index.csv"
    metadata_path = cache_root / "metadata.json"
    embedding_paths = _resolved_embedding_paths(df, project_root=root)

    can_reuse = (
        not overwrite
        and matrix_path.is_file()
        and metadata_path.is_file()
        and _cache_index_matches(index_path, embedding_paths)
    )
    if can_reuse:
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        feature_names = list(metadata["feature_names"])
    else:
        expected_shape = None
        for row_index, embedding_path in enumerate(embedding_paths):
            if not embedding_path.is_file():
                raise FileNotFoundError(f"Embedding file not found: {embedding_path}")
            vector = np.asarray(np.load(embedding_path), dtype=float)
            if vector.ndim != 1:
                raise ValueError(f"Embedding vector must be one-dimensional: {embedding_path}")
            if not np.isfinite(vector).all():
                raise ValueError(f"Embedding vector contains non-finite values: {embedding_path}")
            if expected_shape is None:
                expected_shape = vector.shape
                matrix = np.lib.format.open_memmap(
                    matrix_path,
                    mode="w+",
                    dtype=np.float64,
                    shape=(len(embedding_paths), expected_shape[0]),
                )
            elif vector.shape != expected_shape:
                raise ValueError(
                    "Embedding vectors have inconsistent dimensions: "
                    f"expected {expected_shape[0]}, found {vector.shape[0]}"
                )
            matrix[row_index, :] = vector

        if expected_shape is None:
            matrix = np.lib.format.open_memmap(
                matrix_path,
                mode="w+",
                dtype=np.float64,
                shape=(0, 0),
            )
            feature_names = []
        else:
            matrix.flush()
            feature_names = [f"embedding_{index}" for index in range(expected_shape[0])]

        index_table = pd.DataFrame(
            {
                "row_index": np.arange(len(embedding_paths), dtype=int),
                "embedding_path": [str(path) for path in embedding_paths],
            }
        )
        index_table.to_csv(index_path, index=False)
        with metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "matrix_path": str(matrix_path),
                    "rows": int(len(embedding_paths)),
                    "n_features": int(len(feature_names)),
                    "dtype": "float64",
                    "feature_names": feature_names,
                },
                handle,
                indent=2,
            )

    aligned = df.copy()
    aligned[FEATURE_CACHE_ROW_INDEX_COLUMN] = np.arange(len(aligned), dtype=int)
    return aligned, EmbeddingMatrixCache(
        matrix_path=matrix_path,
        index_path=index_path,
        metadata_path=metadata_path,
        feature_names=feature_names,
    )


def build_cached_embedding_matrix(
    df: pd.DataFrame,
    *,
    cache: EmbeddingMatrixCache,
) -> FeatureMatrix:
    """Build a feature matrix by slicing a prepared disk-backed embedding cache."""
    _require_columns(
        df,
        [TARGET_COLUMN, cache.row_index_column],
        table_name="Cached embedding metadata",
    )
    row_indices = pd.to_numeric(df[cache.row_index_column], errors="coerce")
    if row_indices.isna().any():
        raise ValueError("Cached embedding metadata contains missing row indices")
    matrix = np.load(cache.matrix_path, mmap_mode="r")
    X = np.asarray(matrix[row_indices.astype(int).to_numpy()], dtype=float)
    _assert_finite_matrix(X, table_name="Cached embedding matrix")
    metadata = df.drop(columns=[cache.row_index_column], errors="ignore").copy()
    return FeatureMatrix(
        X=X,
        y=_target_array(df),
        metadata=metadata,
        feature_names=list(cache.feature_names),
    )


def build_fused_embedding_handcrafted_matrix(
    df: pd.DataFrame,
    *,
    project_root: PathLike,
    expected_handcrafted_dim: int = 92,
) -> FeatureMatrix:
    """Concatenate embedding vectors with aligned handcrafted features."""
    embedding_matrix = build_embedding_matrix(df, project_root=project_root)
    handcrafted_matrix = build_handcrafted_matrix(
        df,
        expected_dim=expected_handcrafted_dim,
    )
    if not np.array_equal(embedding_matrix.y, handcrafted_matrix.y):
        raise ValueError("Embedding and handcrafted targets do not match")
    X = np.hstack([embedding_matrix.X, handcrafted_matrix.X])
    feature_names = [
        *embedding_matrix.feature_names,
        *handcrafted_matrix.feature_names,
    ]
    return FeatureMatrix(
        X=X,
        y=handcrafted_matrix.y,
        metadata=handcrafted_matrix.metadata,
        feature_names=feature_names,
    )


def _clinical_feature_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if column.startswith("clinical__")]


def _clinical_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    feature_names = _clinical_feature_columns(df)
    if not feature_names:
        raise ValueError("Clinical feature columns are required")
    X = df[feature_names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    _assert_finite_matrix(X, table_name="Clinical feature columns")
    return X, feature_names


def build_handcrafted_clinical_matrix(
    df: pd.DataFrame,
    *,
    expected_handcrafted_dim: int = 92,
) -> FeatureMatrix:
    """Concatenate handcrafted features with prefixed clinical columns."""
    clinical_columns = _clinical_feature_columns(df)
    handcrafted_matrix = build_handcrafted_matrix(
        df.drop(columns=clinical_columns),
        expected_dim=expected_handcrafted_dim,
    )
    clinical_X, clinical_names = _clinical_feature_matrix(df)
    X = np.hstack([handcrafted_matrix.X, clinical_X])
    return FeatureMatrix(
        X=X,
        y=handcrafted_matrix.y,
        metadata=handcrafted_matrix.metadata,
        feature_names=[*handcrafted_matrix.feature_names, *clinical_names],
    )


def build_embedding_clinical_matrix(
    df: pd.DataFrame,
    *,
    project_root: PathLike,
) -> FeatureMatrix:
    """Concatenate embedding vectors with prefixed clinical columns."""
    embedding_matrix = build_embedding_matrix(df, project_root=project_root)
    clinical_X, clinical_names = _clinical_feature_matrix(df)
    X = np.hstack([embedding_matrix.X, clinical_X])
    return FeatureMatrix(
        X=X,
        y=embedding_matrix.y,
        metadata=embedding_matrix.metadata,
        feature_names=[*embedding_matrix.feature_names, *clinical_names],
    )


def fit_train_scaler(
    X_train: np.ndarray,
    feature_names: Sequence[str],
) -> StandardScaler:
    """Fit a z-score scaler on train rows only."""
    X_train = np.asarray(X_train, dtype=float)
    if X_train.ndim != 2:
        raise ValueError(f"X_train must be two-dimensional, got shape {X_train.shape}")
    if X_train.shape[1] != len(feature_names):
        raise ValueError(
            "X_train feature count does not match feature_names: "
            f"{X_train.shape[1]} != {len(feature_names)}"
        )
    _assert_finite_matrix(X_train, table_name="Training feature matrix")
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


def scaler_metadata(
    scaler: StandardScaler,
    feature_names: Sequence[str],
) -> dict[str, Any]:
    """Serialize scaler statistics needed to reproduce inference preprocessing."""
    names = list(feature_names)
    if len(names) != int(scaler.n_features_in_):
        raise ValueError(
            "Scaler feature count does not match feature_names: "
            f"{int(scaler.n_features_in_)} != {len(names)}"
        )
    return {
        "feature_names": names,
        "mean": scaler.mean_.astype(float).tolist(),
        "scale": scaler.scale_.astype(float).tolist(),
        "var": scaler.var_.astype(float).tolist(),
        "n_features": int(scaler.n_features_in_),
        "with_mean": bool(scaler.with_mean),
        "with_std": bool(scaler.with_std),
        "fitted_on_train_only": True,
    }
