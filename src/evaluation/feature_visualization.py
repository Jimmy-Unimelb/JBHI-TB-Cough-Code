"""Feature-space and MLP-activation visualization helpers."""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler, normalize


PathLike = Union[str, Path]
RANDOM_STATE = 76
DEFAULT_RUN_ROOT = Path(
    "4.cough type classification/classification_active_passive_full_20260603"
)
DEFAULT_OUTPUT_DIR = Path("outputs/visualization")
DEFAULT_SELECTED_RAW_MODELS = {
    "handcrafted": "lightgbm",
    "whisper": "mlp",
    "wav2vec": "mlp",
    "hubert": "mlp",
}
DEFAULT_SELECTED_ACTIVATION_MODEL = "mlp"
DEFAULT_COLOR_BY = "cough_mode"
RESERVED_FEATURE_COLUMNS = {
    "ID",
    "filename",
    "path",
    "label",
    "event_stem",
    "cough_mode",
    "tb_status",
    "sound_prediction_score",
    "y_true",
    "split",
    "fold",
    "passive_rep",
    "longitudinal_rep",
    "sampling_design",
    "embedding_path",
}
FEATURE_LABELS = {
    "raw_handcrafted": "Hand-crafted features",
    "raw_wav2vec": "wav2vec embeddings",
    "raw_hubert": "HuBERT embeddings",
    "raw_whisper": "Whisper embeddings",
    "activation_handcrafted_mlp": "Hand-crafted MLP activations",
    "activation_wav2vec_mlp": "wav2vec MLP activations",
    "activation_hubert_mlp": "HuBERT MLP activations",
    "activation_whisper_mlp": "Whisper MLP activations",
}
METHOD_LABELS = {
    "pca": ("PCA", "PC1", "PC2"),
    "umap": ("UMAP", "UMAP1", "UMAP2"),
    "tsne": ("t-SNE", "t-SNE1", "t-SNE2"),
}
COUGH_MODE_COLORS = {
    "passive": "#2F6FB3",
    "active": "#C94741",
    "longitudinal": "#2F6FB3",
    "solicited": "#C94741",
}
COUGH_MODE_DISPLAY_LABELS = {
    "passive": "longitudinal",
    "active": "solicited",
}


@dataclass
class VisualizationInput:
    X: np.ndarray
    metadata: pd.DataFrame
    feature_columns: list[str]
    feature_kind: str
    feature_name: str
    source_paths: list[Path]


def apply_nature_style() -> None:
    """Apply compact publication-style Matplotlib settings."""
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


def category_color(category: object, index: int) -> str:
    """Return deterministic category colours, with cough modes fixed to blue/red."""
    category_key = str(category).strip().lower()
    if category_key in COUGH_MODE_COLORS:
        return COUGH_MODE_COLORS[category_key]
    cmap = plt.get_cmap("tab10")
    return cmap(index % 10)


def category_label(category: object) -> str:
    """Return display labels for plotting categories."""
    category_text = str(category)
    category_key = category_text.strip().lower()
    return COUGH_MODE_DISPLAY_LABELS.get(category_key, category_text)


def event_stem_from_filename(value: object) -> str:
    """Return a file stem that is stable across .wav, .npy, and path strings."""
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("filename value is missing")
    return Path(str(value)).stem


def _require_columns(
    table: pd.DataFrame,
    required_columns: Sequence[str],
    *,
    table_name: str,
) -> None:
    missing = [column for column in required_columns if column not in table.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")


def _assert_2d_finite(X: np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(X, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional, got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return array


def select_best_passive_reps(
    rep_summary: pd.DataFrame,
    selected_models: Mapping[str, str],
    *,
    metric_column: str = "auroc",
) -> dict[tuple[str, str], int]:
    """Select the highest-AUROC passive rep for each selected feature/model pair."""
    required = ["feature_type", "model_name", "passive_rep", metric_column]
    _require_columns(rep_summary, required, table_name="Rep-level summary")
    unique_rows = rep_summary[required].drop_duplicates()
    selected: dict[tuple[str, str], int] = {}
    for feature_type, model_name in selected_models.items():
        group = unique_rows.loc[
            unique_rows["feature_type"].eq(feature_type)
            & unique_rows["model_name"].eq(model_name)
        ].copy()
        if group.empty:
            raise ValueError(
                f"No rep summary rows for feature/model pair: {feature_type}/{model_name}"
            )
        group = group.sort_values(
            [metric_column, "passive_rep"],
            ascending=[False, True],
        )
        selected[(feature_type, model_name)] = int(group.iloc[0]["passive_rep"])
    return selected


def select_test_metadata(
    predictions: pd.DataFrame,
    *,
    feature_type: str,
    model_name: str,
    passive_rep: int,
) -> pd.DataFrame:
    """Select pooled outer-test metadata for one feature/model/passive-rep run."""
    required = [
        "feature_type",
        "model_name",
        "passive_rep",
        "ID",
        "filename",
        "cough_mode",
    ]
    _require_columns(predictions, required, table_name="Pooled predictions")
    selected = predictions.loc[
        predictions["feature_type"].eq(feature_type)
        & predictions["model_name"].eq(model_name)
        & predictions["passive_rep"].eq(passive_rep)
    ].copy()
    if "split" in selected.columns:
        selected = selected.loc[selected["split"].eq("test")].copy()
    if selected.empty:
        raise ValueError(
            "No pooled test metadata for "
            f"{feature_type}/{model_name}/rep_{passive_rep:02d}"
        )
    if "event_stem" not in selected.columns:
        selected["event_stem"] = selected["filename"].map(event_stem_from_filename)
    return selected.reset_index(drop=True)


def validate_sampling_frame(
    metadata: pd.DataFrame,
    *,
    expected_participants: int | None = None,
    max_per_subject_mode: int = 8,
) -> dict[str, int]:
    """Validate participant count and the per-subject/per-cough-mode sampling cap."""
    _require_columns(metadata, ["ID", "event_stem", "cough_mode"], table_name="Metadata")
    duplicate_count = int(metadata.duplicated(["ID", "event_stem"]).sum())
    if duplicate_count:
        raise ValueError(f"Metadata contains duplicated ID/event_stem rows: {duplicate_count}")
    n_participants = int(metadata["ID"].nunique())
    if expected_participants is not None and n_participants != expected_participants:
        raise ValueError(
            "Unexpected participant count: "
            f"{n_participants} != {expected_participants}"
        )
    per_subject_mode = metadata.groupby(["ID", "cough_mode"], sort=False).size()
    max_observed = int(per_subject_mode.max()) if not per_subject_mode.empty else 0
    if max_observed > max_per_subject_mode:
        raise ValueError(
            "Per-subject/per-cough-mode sample cap exceeded: "
            f"{max_observed} > {max_per_subject_mode}"
        )
    return {
        "n_rows": int(len(metadata)),
        "n_participants": n_participants,
        "max_per_subject_mode": max_observed,
    }


def _merge_metadata_keys(table: pd.DataFrame) -> pd.DataFrame:
    keyed = table.copy()
    _require_columns(keyed, ["ID", "filename"], table_name="Feature table")
    if "event_stem" not in keyed.columns:
        keyed["event_stem"] = keyed["filename"].map(event_stem_from_filename)
    if keyed.duplicated(["ID", "event_stem"]).any():
        duplicate_count = int(keyed.duplicated(["ID", "event_stem"]).sum())
        raise ValueError(
            f"Feature table contains duplicated ID/event_stem rows: {duplicate_count}"
        )
    return keyed


def align_feature_table_to_metadata(
    feature_table: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    feature_columns: Sequence[str] | None = None,
) -> VisualizationInput:
    """Align a raw feature table to selected metadata using ID and event_stem."""
    keyed_features = _merge_metadata_keys(feature_table)
    keyed_metadata = metadata.copy()
    _require_columns(keyed_metadata, ["ID", "event_stem"], table_name="Metadata")
    if feature_columns is None:
        feature_columns = [
            column
            for column in keyed_features.columns
            if column not in RESERVED_FEATURE_COLUMNS
        ]
    if not feature_columns:
        raise ValueError("No feature columns were selected")
    missing_feature_columns = [
        column for column in feature_columns if column not in keyed_features.columns
    ]
    if missing_feature_columns:
        raise ValueError(f"Feature table is missing columns: {missing_feature_columns}")

    aligned = keyed_metadata.merge(
        keyed_features[["ID", "event_stem", *feature_columns]],
        on=["ID", "event_stem"],
        how="left",
        validate="one_to_one",
    )
    missing_rows = aligned[feature_columns].isna().any(axis=1)
    if missing_rows.any():
        examples = aligned.loc[missing_rows, ["ID", "event_stem"]].head(5).to_dict("records")
        raise ValueError(
            "Selected metadata rows were not found in feature table; "
            f"examples: {examples}"
        )
    X = aligned[list(feature_columns)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    X = _assert_2d_finite(X, name="Aligned feature matrix")
    metadata_columns = [column for column in keyed_metadata.columns if column in aligned.columns]
    return VisualizationInput(
        X=X,
        metadata=aligned[metadata_columns].copy(),
        feature_columns=list(feature_columns),
        feature_kind="handcrafted",
        feature_name="raw_handcrafted",
        source_paths=[],
    )


def load_activation_matrix(npz_path: PathLike) -> np.ndarray:
    """Load a 2D activation matrix from common npz keys."""
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing activation file: {path}")
    data = np.load(path)
    for key in ["activations", "X", "features", "embeddings"]:
        if key in data.files:
            return _assert_2d_finite(data[key], name=f"{path}:{key}")
    for key in data.files:
        array = np.asarray(data[key])
        if array.ndim == 2:
            return _assert_2d_finite(array, name=f"{path}:{key}")
    raise ValueError(f"No valid 2D activation array found in {path}; keys={data.files}")


def load_activation_test_folds(
    run_root: PathLike,
    *,
    feature_type: str,
    passive_rep: int,
    model_name: str = DEFAULT_SELECTED_ACTIVATION_MODEL,
) -> VisualizationInput:
    """Load and concatenate activations_test.npz across outer folds."""
    base = (
        Path(run_root)
        / feature_type
        / "active_passive"
        / feature_type
        / model_name
        / f"rep_{passive_rep:02d}"
    )
    if not base.exists():
        raise FileNotFoundError(f"Missing activation run directory: {base}")
    matrices = []
    metadata_frames = []
    source_paths = []
    for fold_dir in sorted(base.glob("outer_fold_*")):
        activation_path = fold_dir / "activations_test.npz"
        metadata_path = fold_dir / "activations_test_metadata.csv"
        if not activation_path.exists() and not metadata_path.exists():
            continue
        if not activation_path.exists():
            raise FileNotFoundError(f"Missing activation file: {activation_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Missing activation metadata file: {metadata_path}")
        X_fold = load_activation_matrix(activation_path)
        metadata = pd.read_csv(metadata_path)
        if len(metadata) != X_fold.shape[0]:
            raise ValueError(
                "Activation rows do not match metadata rows for "
                f"{fold_dir}: {X_fold.shape[0]} != {len(metadata)}"
            )
        if "event_stem" not in metadata.columns:
            metadata["event_stem"] = metadata["filename"].map(event_stem_from_filename)
        matrices.append(X_fold)
        metadata_frames.append(metadata)
        source_paths.extend([activation_path, metadata_path])
    if not matrices:
        raise FileNotFoundError(f"No activations_test.npz files found under {base}")
    X = np.vstack(matrices)
    metadata = pd.concat(metadata_frames, ignore_index=True)
    return VisualizationInput(
        X=_assert_2d_finite(X, name="Concatenated activation matrix"),
        metadata=metadata,
        feature_columns=[f"activation_{index}" for index in range(X.shape[1])],
        feature_kind="activation",
        feature_name=f"activation_{feature_type}_mlp",
        source_paths=source_paths,
    )


def load_table(path: PathLike) -> pd.DataFrame:
    """Load a csv, xlsx, npy, or npz table-like file where reasonable."""
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(input_path)
    if suffix in {".xls", ".xlsx"}:
        return pd.read_excel(input_path)
    if suffix == ".npy":
        array = np.load(input_path)
        return pd.DataFrame(_assert_2d_finite(array, name=str(input_path)))
    if suffix == ".npz":
        array = load_activation_matrix(input_path)
        return pd.DataFrame(array)
    raise ValueError(f"Unsupported input file format: {input_path}")


def load_raw_handcrafted_input(
    feature_paths: Sequence[PathLike],
    metadata: pd.DataFrame,
) -> VisualizationInput:
    """Load hand-crafted features and align them to selected metadata."""
    tables = [load_table(path) for path in feature_paths]
    combined = pd.concat(tables, ignore_index=True)
    aligned = align_feature_table_to_metadata(combined, metadata)
    aligned.source_paths = [Path(path) for path in feature_paths]
    return aligned


def load_raw_embedding_input(
    feature_name: str,
    metadata_paths: Sequence[PathLike],
    selected_metadata: pd.DataFrame,
    *,
    project_root: PathLike,
) -> VisualizationInput:
    """Load selected embedding vectors through xlsx/csv metadata files."""
    tables = [load_table(path) for path in metadata_paths]
    combined = _merge_metadata_keys(pd.concat(tables, ignore_index=True))
    _require_columns(combined, ["embedding_path"], table_name=f"{feature_name} metadata")
    selected = selected_metadata.copy()
    _require_columns(selected, ["ID", "event_stem"], table_name="Selected metadata")
    aligned = selected.merge(
        combined[["ID", "event_stem", "embedding_path"]],
        on=["ID", "event_stem"],
        how="left",
        validate="one_to_one",
    )
    if aligned["embedding_path"].isna().any():
        examples = aligned.loc[
            aligned["embedding_path"].isna(),
            ["ID", "event_stem"],
        ].head(5)
        raise ValueError(
            "Selected metadata rows were not found in embedding metadata; "
            f"examples: {examples.to_dict('records')}"
        )

    root = Path(project_root)
    vectors = []
    for value in aligned["embedding_path"]:
        vector_path = Path(str(value)).expanduser()
        if not vector_path.is_absolute():
            vector_path = root / vector_path
        if not vector_path.exists():
            raise FileNotFoundError(f"Embedding file not found: {vector_path}")
        vector = np.asarray(np.load(vector_path), dtype=float)
        if vector.ndim != 1:
            raise ValueError(f"Embedding vector must be 1D: {vector_path}")
        if not np.isfinite(vector).all():
            raise ValueError(f"Embedding vector contains NaN or infinite values: {vector_path}")
        vectors.append(vector)
    if not vectors:
        raise ValueError(f"No embedding vectors selected for {feature_name}")
    X = np.vstack(vectors)
    return VisualizationInput(
        X=_assert_2d_finite(X, name=f"{feature_name} embedding matrix"),
        metadata=selected.reset_index(drop=True),
        feature_columns=[f"embedding_{index}" for index in range(X.shape[1])],
        feature_kind="embedding",
        feature_name=f"raw_{feature_name}",
        source_paths=[Path(path) for path in metadata_paths],
    )


def preprocess_features(
    X: np.ndarray,
    *,
    feature_kind: str,
    method: str,
) -> tuple[np.ndarray, dict[str, object]]:
    """Apply feature-type-specific preprocessing before dimensionality reduction."""
    X = _assert_2d_finite(X, name="Feature matrix")
    if X.shape[0] < 2:
        raise ValueError("At least two samples are required for visualization")
    if feature_kind == "embedding":
        if method == "pca":
            return normalize(X, norm="l2"), {"steps": ["l2_normalize"], "metric": "euclidean"}
        X_norm = normalize(X, norm="l2")
        n_components = min(50, X_norm.shape[0], X_norm.shape[1])
        X_pca = PCA(
            n_components=n_components,
            whiten=False,
            random_state=RANDOM_STATE,
        ).fit_transform(X_norm)
        return normalize(X_pca, norm="l2"), {
            "steps": ["l2_normalize", f"pca_{n_components}", "l2_normalize"],
            "metric": "cosine",
        }
    if feature_kind in {"handcrafted", "activation"}:
        X_scaled = StandardScaler().fit_transform(X)
        steps = ["standard_scaler"]
        if feature_kind == "activation" and method in {"umap", "tsne"} and X_scaled.shape[1] > 50:
            n_components = min(50, X_scaled.shape[0], X_scaled.shape[1])
            X_scaled = PCA(
                n_components=n_components,
                whiten=False,
                random_state=RANDOM_STATE,
            ).fit_transform(X_scaled)
            steps.append(f"pca_{n_components}")
        return X_scaled, {"steps": steps, "metric": "euclidean"}
    raise ValueError(f"Unknown feature kind: {feature_kind}")


def run_pca(X: np.ndarray) -> np.ndarray:
    """Run 2D PCA with fixed parameters."""
    n_components = min(2, X.shape[0], X.shape[1])
    if n_components < 2:
        raise ValueError(f"PCA requires at least two components, got shape {X.shape}")
    return PCA(n_components=2, whiten=False, random_state=RANDOM_STATE).fit_transform(X)


def run_umap(X: np.ndarray, *, metric: str) -> np.ndarray:
    """Run 2D UMAP with fixed parameters."""
    try:
        from umap import UMAP
    except ImportError as exc:
        raise ImportError(
            "UMAP visualization requires the 'umap-learn' package. "
            "Install it or run only PCA/t-SNE."
        ) from exc
    return UMAP(
        n_components=2,
        n_neighbors=30,
        min_dist=0.3,
        metric=metric,
        random_state=RANDOM_STATE,
    ).fit_transform(X)


def _tsne_kwargs(*, metric: str) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "n_components": 2,
        "perplexity": 30,
        "learning_rate": "auto",
        "init": "pca",
        "metric": metric,
        "random_state": RANDOM_STATE,
    }
    signature = inspect.signature(TSNE)
    if "max_iter" in signature.parameters:
        kwargs["max_iter"] = 1000
    else:
        kwargs["n_iter"] = 1000
    return kwargs


def run_tsne(X: np.ndarray, *, metric: str) -> np.ndarray:
    """Run 2D t-SNE with scikit-learn iteration-argument compatibility."""
    if X.shape[0] <= 30:
        raise ValueError("t-SNE requires more than 30 samples for perplexity=30")
    return TSNE(**_tsne_kwargs(metric=metric)).fit_transform(X)


def run_projection(
    X: np.ndarray,
    *,
    feature_kind: str,
    method: str,
) -> tuple[np.ndarray, dict[str, object]]:
    """Preprocess and run one projection method."""
    method_key = method.lower()
    if method_key not in METHOD_LABELS:
        raise ValueError(f"Unknown projection method: {method}")
    X_processed, preprocessing = preprocess_features(
        X,
        feature_kind=feature_kind,
        method=method_key,
    )
    if method_key == "pca":
        coordinates = run_pca(X_processed)
        params = {"n_components": 2, "whiten": False, "random_state": RANDOM_STATE}
    elif method_key == "umap":
        coordinates = run_umap(X_processed, metric=str(preprocessing["metric"]))
        params = {
            "n_components": 2,
            "n_neighbors": 30,
            "min_dist": 0.3,
            "metric": preprocessing["metric"],
            "random_state": RANDOM_STATE,
        }
    else:
        coordinates = run_tsne(X_processed, metric=str(preprocessing["metric"]))
        params = _tsne_kwargs(metric=str(preprocessing["metric"]))
    return _assert_2d_finite(coordinates, name=f"{method} coordinates"), {
        "preprocessing": preprocessing,
        "parameters": params,
        "processed_shape": list(X_processed.shape),
    }


def save_coordinates(
    coordinates: np.ndarray,
    metadata: pd.DataFrame,
    *,
    output_path: PathLike,
    feature_type: str,
    method: str,
) -> Path:
    """Save 2D coordinates with selected metadata columns."""
    coords = _assert_2d_finite(coordinates, name="Coordinates")
    if coords.shape[1] != 2:
        raise ValueError(f"Coordinates must have two columns, got shape {coords.shape}")
    if len(metadata) != coords.shape[0]:
        raise ValueError(
            "Coordinate row count does not match metadata rows: "
            f"{coords.shape[0]} != {len(metadata)}"
        )
    frame = metadata.reset_index(drop=True).copy()
    if "sample_id" not in frame.columns:
        if "event_stem" in frame.columns:
            frame.insert(0, "sample_id", frame["event_stem"].astype(str))
        elif "filename" in frame.columns:
            frame.insert(0, "sample_id", frame["filename"].map(event_stem_from_filename))
    if "subject_id" not in frame.columns and "ID" in frame.columns:
        insert_at = 1 if "sample_id" in frame.columns else 0
        frame.insert(insert_at, "subject_id", frame["ID"].astype(str))
    frame["feature_type"] = feature_type
    frame["method"] = method
    frame["dim1"] = coords[:, 0]
    frame["dim2"] = coords[:, 1]
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def plot_projection(
    coordinates: np.ndarray,
    metadata: pd.DataFrame,
    *,
    output_base: PathLike,
    feature_name: str,
    method: str,
    color_by: str | None = DEFAULT_COLOR_BY,
) -> list[Path]:
    """Save a publication-friendly scatter plot as png, pdf, and svg."""
    apply_nature_style()
    coords = _assert_2d_finite(coordinates, name="Coordinates")
    method_title, x_label, y_label = METHOD_LABELS[method]
    title = f"{FEATURE_LABELS.get(feature_name, feature_name)} - {method_title}"
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    plot_df = metadata.reset_index(drop=True).copy()
    plot_df["dim1"] = coords[:, 0]
    plot_df["dim2"] = coords[:, 1]
    if color_by and color_by in plot_df.columns:
        categories = list(pd.Series(plot_df[color_by]).dropna().astype(str).unique())
        categories = sorted(categories)
        for index, category in enumerate(categories):
            group = plot_df.loc[plot_df[color_by].astype(str).eq(category)]
            ax.scatter(
                group["dim1"],
                group["dim2"],
                s=5,
                alpha=0.55,
                linewidths=0,
                color=category_color(category, index),
                label=category_label(category),
            )
        if len(categories) <= 8:
            ax.legend(
                loc="best",
                fontsize=6,
                markerscale=1.8,
                handletextpad=0.3,
                borderaxespad=0.2,
            )
    else:
        ax.scatter(
            plot_df["dim1"],
            plot_df["dim2"],
            s=5,
            alpha=0.55,
            linewidths=0,
            color="#3A6EA5",
        )
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(False)
    fig.tight_layout()
    base = Path(output_base)
    base.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in [".png", ".pdf", ".svg"]:
        path = base.with_suffix(suffix)
        if suffix == ".png":
            fig.savefig(path, dpi=300, bbox_inches="tight")
        else:
            fig.savefig(path, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def append_log_record(log_path: PathLike, record: Mapping[str, object]) -> Path:
    """Append one JSON log record."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(record), sort_keys=True) + "\n")
    return path


def stratified_subsample(
    X: np.ndarray,
    metadata: pd.DataFrame,
    *,
    n_per_group: int | None,
    group_column: str = DEFAULT_COLOR_BY,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Optionally subsample rows within one metadata group using seed 76."""
    if n_per_group is None:
        return X, metadata
    if n_per_group <= 0:
        raise ValueError("n_per_group must be positive when provided")
    if group_column not in metadata.columns:
        raise ValueError(f"Cannot stratify because metadata lacks column: {group_column}")
    rng = np.random.default_rng(RANDOM_STATE)
    selected_indices: list[int] = []
    for _, group in metadata.groupby(group_column, sort=True):
        indices = group.index.to_numpy()
        if len(indices) > n_per_group:
            indices = rng.choice(indices, size=n_per_group, replace=False)
        selected_indices.extend(indices.tolist())
    selected_indices = sorted(selected_indices)
    return X[selected_indices], metadata.loc[selected_indices].reset_index(drop=True)


def visualize_one_feature_type(
    item: VisualizationInput,
    *,
    output_dir: PathLike,
    methods: Iterable[str],
    color_by: str = DEFAULT_COLOR_BY,
    log_path: PathLike | None = None,
    subsample_per_group: int | None = None,
) -> list[dict[str, object]]:
    """Run requested projection methods and save figures, coordinates, and logs."""
    np.random.seed(RANDOM_STATE)
    output_root = Path(output_dir) / item.feature_name
    X, metadata = stratified_subsample(
        item.X,
        item.metadata,
        n_per_group=subsample_per_group,
        group_column=color_by,
    )
    validate_sampling_frame(metadata, max_per_subject_mode=8)
    records = []
    for method in methods:
        method_key = method.lower()
        coordinates, details = run_projection(
            X,
            feature_kind=item.feature_kind,
            method=method_key,
        )
        figure_paths = plot_projection(
            coordinates,
            metadata,
            output_base=output_root / method_key,
            feature_name=item.feature_name,
            method=method_key,
            color_by=color_by,
        )
        coordinate_path = save_coordinates(
            coordinates,
            metadata,
            output_path=output_root / f"{method_key}_coordinates.csv",
            feature_type=item.feature_name,
            method=method_key,
        )
        record = {
            "feature_type": item.feature_name,
            "feature_kind": item.feature_kind,
            "method": method_key,
            "original_shape": list(item.X.shape),
            "used_shape": list(X.shape),
            "processed_shape": details["processed_shape"],
            "preprocessing": details["preprocessing"],
            "parameters": details["parameters"],
            "figure_paths": [str(path) for path in figure_paths],
            "coordinate_path": str(coordinate_path),
            "source_paths": [str(path) for path in item.source_paths],
        }
        records.append(record)
        if log_path is not None:
            append_log_record(log_path, record)
    return records
