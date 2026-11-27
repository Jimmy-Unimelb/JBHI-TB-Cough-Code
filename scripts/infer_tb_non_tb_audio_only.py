#!/usr/bin/env python
"""Run audio-only TB/non-TB inference for saved fold models."""

from __future__ import annotations

import argparse
from copy import copy
import json
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import numpy as np
from openpyxl import Workbook, load_workbook
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.classification_metrics import (  # noqa: E402
    compute_binary_metrics,
    pick_threshold_by_specificity,
)
from src.models.mlp import predict_mlp_probability  # noqa: E402
from src.models.traditional_ml import predict_positive_probability  # noqa: E402


FOLDS = tuple(range(5))
REPLICATES = tuple(range(1, 6))
DEFAULT_MODEL_ROOT = (
    PROJECT_ROOT
    / "7.TB classification"
    / "tb_non_tb_classification_class_weight_balanced"
    / "solicited_tb_non_tb_8"
    / "handcrafted"
    / "logistic_regression"
)
DEFAULT_TEMPLATE = None
DEFAULT_T1 = PROJECT_ROOT / "1.Baseline characteristics" / "T1.xlsx"
DEFAULT_FOLDS = (
    PROJECT_ROOT / "2.Participant Splitting&Resample" / "T1_participant_folds.csv"
)
DEFAULT_DREAM_FEATURE_ROOT = PROJECT_ROOT / "features"
DEFAULT_TBSCREEN_ROOT = Path(
    os.environ.get("TBSCREEN_CODEX_ROOT", "data/tbscreen")
)
DEFAULT_TBSCREEN_FEATURE_ROOT = Path(
    os.environ.get("TBSCREEN_FEATURE_ROOT", DEFAULT_TBSCREEN_ROOT / "features")
)

FEATURE_DISPLAY = {
    "handcrafted": "Handcrafted",
    "wav2vec": "Wav2vec",
    "hubert": "HuBERT",
    "whisper": "Whisper",
}
MODEL_DISPLAY = {
    "lightgbm": "LightGBM",
    "linear_svm": "SVM",
    "logistic_regression": "Logistic Regression",
    "mlp": "MLP",
}
GROUPABLE_FEATURE_TYPES = {"hubert", "wav2vec", "whisper"}
FEATURE_DIR = {
    "handcrafted": "Handcrafted",
    "wav2vec": "wav2vec",
    "hubert": "HuBERT",
    "whisper": "Whisper",
}
FEATURE_STEM = {
    "handcrafted": "handcrafted_features.csv",
    "wav2vec": "wav2vec.xlsx",
    "hubert": "hubert.xlsx",
    "whisper": "whisper.xlsx",
}
COUGH_MODES = ("solicited", "longitudinal")
COHORTS = ("T1", "T2", "T3")
SUMMARY_COLUMNS = {
    "solicited": (6, 7, 8, 9, 10),
    "longitudinal": (11, 12, 13, 14, 15),
}
Z_975 = 1.959963984540054
METADATA_COLUMNS = {
    "ID",
    "filename",
    "path",
    "label",
    "embedding_path",
    "tb_status",
    "fold",
    "cohort",
    "cough_mode",
    "y_true",
    "event_stem",
    "event_key",
    "task_name",
    "feature_type",
    "model_name",
    "outer_test_fold",
    "selected_inner_val_fold",
    "split",
    "p_hat",
    "prediction_rule",
    "prediction_fold",
    "sound_prediction_score",
}


@dataclass(frozen=True)
class ModelSpec:
    model_root: Path
    setting_root: Path
    setting_name: str
    task_name: str
    feature_type: str
    model_name: str
    feature_display: str
    model_display: str
    rep_name: str | None = None


@dataclass(frozen=True)
class FoldArtifact:
    fold: int
    model: object
    scaler: object | None
    feature_names: tuple[str, ...]
    selected_inner_val_fold: int


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run audio-only inference for saved TB/non-TB fold models."
    )
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument(
        "--task-root",
        type=Path,
        default=None,
        help="Run every complete feature/model directory under this task root.",
    )
    parser.add_argument(
        "--exclude-model-root",
        type=Path,
        action="append",
        default=[],
        help="Model root to skip in --task-root mode. Can be supplied multiple times.",
    )
    parser.add_argument(
        "--batch-run-id",
        default=None,
        help="Shared run id for --task-root mode. Defaults to YYYYMMDD_HHMMSS.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--template-workbook", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--t1-path", type=Path, default=DEFAULT_T1)
    parser.add_argument("--participant-folds", type=Path, default=DEFAULT_FOLDS)
    parser.add_argument("--dream-feature-root", type=Path, default=DEFAULT_DREAM_FEATURE_ROOT)
    parser.add_argument(
        "--tbscreen-feature-root",
        type=Path,
        default=DEFAULT_TBSCREEN_FEATURE_ROOT,
    )
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--save-event-predictions", action="store_true")
    parser.add_argument(
        "--skip-root-aggregate",
        action="store_true",
        help="Skip updating the setting-level metrics_summary.xlsx after a task-root batch.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def require_path(path: Path, *, kind: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {kind}: {path}")


def default_output_dir(model_root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return model_root / "inference" / f"audio_only_{stamp}"


def batch_output_dir(model_root: Path, batch_run_id: str) -> Path:
    return model_root / "inference" / f"audio_only_{batch_run_id}"


def is_complete_model_root(model_root: Path) -> bool:
    return all(
        (model_root / f"outer_fold_{fold}" / "model.joblib").is_file()
        and (model_root / f"outer_fold_{fold}" / "metadata.json").is_file()
        for fold in FOLDS
    )


def is_replicate_model_root(model_root: Path) -> bool:
    model_root = model_root.expanduser().resolve()
    return model_root.parent.parent.name.startswith("rep_")


def discover_model_roots(
    task_root: Path,
    *,
    exclude_model_roots: Sequence[Path] | None = None,
) -> list[Path]:
    task_root = task_root.expanduser().resolve()
    require_path(task_root, kind="task root")
    excluded = {
        path.expanduser().resolve()
        for path in (exclude_model_roots or [])
    }
    discovered = []
    for feature_root in sorted(path for path in task_root.iterdir() if path.is_dir()):
        if feature_root.name == "inference":
            continue
        for model_root in sorted(path for path in feature_root.iterdir() if path.is_dir()):
            resolved = model_root.resolve()
            if resolved in excluded:
                continue
            if is_complete_model_root(resolved):
                discovered.append(resolved)
    return discovered


def replicate_model_roots_from_model_root(model_root: Path) -> list[Path]:
    spec = resolve_model_spec(model_root)
    if spec.rep_name is None:
        raise ValueError(f"Model root is not under a replicate directory: {model_root}")

    task_root = spec.model_root.parent.parent.parent
    model_roots = [
        task_root / f"rep_{rep:02d}" / spec.feature_type / spec.model_name
        for rep in REPLICATES
    ]
    missing = [path for path in model_roots if not is_complete_model_root(path)]
    if missing:
        raise FileNotFoundError(
            "Missing incomplete replicate model roots: "
            + ", ".join(str(path) for path in missing[:5])
        )
    return [path.resolve() for path in model_roots]


def replicate_virtual_model_root(model_roots: Sequence[Path]) -> Path:
    if not model_roots:
        raise ValueError("No replicate model roots supplied")
    specs = [resolve_model_spec(model_root) for model_root in model_roots]
    first = specs[0]
    for spec in specs:
        if spec.rep_name is None:
            raise ValueError(f"Model root is not under a replicate directory: {spec.model_root}")
        if (
            spec.setting_root != first.setting_root
            or spec.task_name != first.task_name
            or spec.feature_type != first.feature_type
            or spec.model_name != first.model_name
        ):
            raise ValueError("Replicate model roots do not describe the same logical model")
    task_root = first.model_root.parent.parent.parent
    return (task_root / first.feature_type / first.model_name).resolve()


def discover_replicate_model_groups(
    task_root: Path,
    *,
    exclude_model_roots: Sequence[Path] | None = None,
) -> list[list[Path]]:
    task_root = task_root.expanduser().resolve()
    require_path(task_root, kind="task root")
    excluded = {
        path.expanduser().resolve()
        for path in (exclude_model_roots or [])
    }
    rep_dirs = [
        task_root / f"rep_{rep:02d}"
        for rep in REPLICATES
    ]
    missing_rep_dirs = [path for path in rep_dirs if not path.is_dir()]
    if missing_rep_dirs:
        raise FileNotFoundError(
            "Missing replicate directories: "
            + ", ".join(str(path) for path in missing_rep_dirs)
        )

    keys: set[tuple[str, str]] = set()
    for rep_dir in rep_dirs:
        for feature_root in sorted(path for path in rep_dir.iterdir() if path.is_dir()):
            feature_type = feature_root.name.lower()
            if feature_type not in FEATURE_DISPLAY:
                continue
            for model_root in sorted(path for path in feature_root.iterdir() if path.is_dir()):
                if model_root.name in MODEL_DISPLAY:
                    keys.add((feature_type, model_root.name))

    groups: list[list[Path]] = []
    for feature_type, model_name in sorted(keys):
        model_roots = [
            (task_root / f"rep_{rep:02d}" / feature_type / model_name).resolve()
            for rep in REPLICATES
        ]
        virtual_root = (task_root / feature_type / model_name).resolve()
        if virtual_root in excluded or any(path in excluded for path in model_roots):
            continue
        if all(is_complete_model_root(path) for path in model_roots):
            groups.append(model_roots)
    return groups


def is_replicate_task_root(task_root: Path) -> bool:
    task_root = task_root.expanduser().resolve()
    return all((task_root / f"rep_{rep:02d}").is_dir() for rep in REPLICATES)


def resolve_model_spec(model_root: Path) -> ModelSpec:
    model_root = model_root.expanduser().resolve()
    require_path(model_root, kind="model root")
    model_name = model_root.name
    feature_type = model_root.parent.name.lower()
    rep_name = None
    if model_root.parent.parent.name.startswith("rep_"):
        rep_name = model_root.parent.parent.name
        task_name = model_root.parent.parent.parent.name
        setting_root = model_root.parent.parent.parent.parent
    else:
        task_name = model_root.parent.parent.name
        setting_root = model_root.parent.parent.parent
    if feature_type not in FEATURE_DISPLAY:
        raise ValueError(f"Unsupported feature type from model path: {feature_type}")
    if model_name not in MODEL_DISPLAY:
        raise ValueError(f"Unsupported model name from model path: {model_name}")
    return ModelSpec(
        model_root=model_root,
        setting_root=setting_root,
        setting_name=setting_root.name,
        task_name=task_name,
        feature_type=feature_type,
        model_name=model_name,
        feature_display=FEATURE_DISPLAY[feature_type],
        model_display=MODEL_DISPLAY[model_name],
        rep_name=rep_name,
    )


def feature_table_path(feature_root: Path, feature_type: str, cough_mode: str) -> Path:
    if feature_type not in FEATURE_DIR:
        raise ValueError(f"Unsupported feature type: {feature_type}")
    if cough_mode not in COUGH_MODES:
        raise ValueError(f"Unsupported cough mode: {cough_mode}")
    return (
        feature_root.expanduser()
        / FEATURE_DIR[feature_type]
        / f"{cough_mode}_{FEATURE_STEM[feature_type]}"
    )


def read_feature_table(path: Path) -> pd.DataFrame:
    require_path(path, kind="feature table")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported feature table type: {path}")


def load_t1_ids_and_folds(t1_path: Path, folds_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    require_path(t1_path, kind="T1 workbook")
    require_path(folds_path, kind="participant folds")
    t1 = pd.read_excel(t1_path, sheet_name="T1")
    folds = pd.read_csv(folds_path)
    for table_name, table, columns in [
        ("T1", t1, ["ID", "tb_status"]),
        ("participant folds", folds, ["ID", "fold"]),
    ]:
        missing = [column for column in columns if column not in table.columns]
        if missing:
            raise ValueError(f"{table_name} is missing columns: {missing}")
        if table["ID"].duplicated().any():
            duplicated = table.loc[table["ID"].duplicated(), "ID"].head(10).tolist()
            raise ValueError(f"{table_name} has duplicated IDs: {duplicated}")
    t1 = t1[["ID", "tb_status"]].copy()
    folds = folds[["ID", "fold"]].copy()
    t1["ID"] = t1["ID"].astype(str)
    folds["ID"] = folds["ID"].astype(str)
    folds["fold"] = folds["fold"].astype(int)
    return t1, folds


def prepare_target_table(
    feature_table: pd.DataFrame,
    *,
    cohort: str,
    cough_mode: str,
    t1: pd.DataFrame,
    folds: pd.DataFrame,
    missing_rows: list[dict[str, object]],
) -> pd.DataFrame:
    required = ["ID", "filename", "path", "label"]
    missing = [column for column in required if column not in feature_table.columns]
    if missing:
        raise ValueError(f"{cohort} {cough_mode} feature table is missing columns: {missing}")

    table = feature_table.copy()
    table["ID"] = table["ID"].astype(str)
    table["label"] = table["label"].astype(int)
    t1_ids = set(t1["ID"])

    if cohort == "T1":
        table = table.loc[table["ID"].isin(t1_ids)].copy()
        missing_t1_ids = sorted(t1_ids - set(table["ID"]))
        for participant_id in missing_t1_ids:
            missing_rows.append(
                {
                    "cohort": cohort,
                    "cough_mode": cough_mode,
                    "ID": participant_id,
                    "issue": "t1_id_missing_from_feature_table",
                }
            )
        if missing_t1_ids:
            raise ValueError(
                f"{cohort} {cough_mode} is missing T1 IDs from feature table: "
                f"{missing_t1_ids[:10]}"
            )

    table = table.merge(t1, on="ID", how="left", validate="many_to_one")
    table = table.merge(folds, on="ID", how="left", validate="many_to_one")
    if cohort == "T1" and table["fold"].isna().any():
        missing_fold_ids = sorted(table.loc[table["fold"].isna(), "ID"].unique())
        raise ValueError(f"T1 rows missing fold assignments: {missing_fold_ids[:10]}")

    overlap = table.loc[table["tb_status"].notna(), ["ID", "label", "tb_status"]]
    if not overlap.empty:
        mismatch = overlap.loc[
            overlap["label"].astype(int) != overlap["tb_status"].astype(int)
        ]
        if not mismatch.empty:
            ids = mismatch["ID"].drop_duplicates().head(10).tolist()
            raise ValueError(f"{cohort} {cough_mode} label/tb_status mismatch: {ids}")

    table["cohort"] = cohort
    table["cough_mode"] = cough_mode
    table["y_true"] = table["label"].astype(int)
    table["event_stem"] = table["filename"].astype(str).map(lambda value: Path(value).stem)
    table["event_key"] = (
        table["cohort"].astype(str)
        + "|"
        + table["cough_mode"].astype(str)
        + "|"
        + table["ID"].astype(str)
        + "|"
        + table["filename"].astype(str)
    )
    if table["event_key"].duplicated().any():
        duplicated = table.loc[table["event_key"].duplicated(), "event_key"].head(10)
        raise ValueError(f"Duplicated event keys in {cohort} {cough_mode}: {duplicated.tolist()}")
    return table.reset_index(drop=True)


def _is_generic_feature_names(feature_names: Sequence[str]) -> bool:
    return all(name == f"Column_{index}" for index, name in enumerate(feature_names))


def _read_feature_names(
    metadata: Mapping[str, object],
    metadata_path: Path,
    model_artifact: object | None = None,
) -> tuple[str, ...]:
    scaler_policy = metadata.get("scaler_policy")
    if not isinstance(scaler_policy, dict):
        raise ValueError(f"Missing scaler_policy in {metadata_path}")
    scaler_metadata = scaler_policy.get("scaler_metadata")
    if isinstance(scaler_metadata, dict):
        feature_names = scaler_metadata.get("feature_names")
        if feature_names:
            return tuple(str(name) for name in feature_names)
    if model_artifact is not None:
        estimator = getattr(model_artifact, "estimator", model_artifact)
        n_features = getattr(estimator, "n_features_in_", None)
        if n_features is not None:
            return tuple(f"Column_{index}" for index in range(int(n_features)))
    raise ValueError(f"Missing feature names in {metadata_path}")


def load_artifacts(model_root: Path) -> dict[int, FoldArtifact]:
    artifacts: dict[int, FoldArtifact] = {}
    reference_features: tuple[str, ...] | None = None
    for fold in FOLDS:
        fold_dir = model_root / f"outer_fold_{fold}"
        model_path = fold_dir / "model.joblib"
        metadata_path = fold_dir / "metadata.json"
        require_path(model_path, kind=f"outer fold {fold} model")
        require_path(metadata_path, kind=f"outer fold {fold} metadata")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        model = joblib.load(model_path)
        feature_names = _read_feature_names(metadata, metadata_path, model)
        if reference_features is None:
            reference_features = feature_names
        elif feature_names != reference_features:
            raise ValueError(f"Feature names differ in {fold_dir}")

        scaler_path = fold_dir / "scaler.joblib"
        scaler_used = bool(metadata.get("scaler_policy", {}).get("scaler_used", False))
        if scaler_used:
            require_path(scaler_path, kind=f"outer fold {fold} scaler")
            scaler = joblib.load(scaler_path)
        else:
            scaler = joblib.load(scaler_path) if scaler_path.exists() else None
        artifacts[fold] = FoldArtifact(
            fold=fold,
            model=model,
            scaler=scaler,
            feature_names=feature_names,
            selected_inner_val_fold=int(metadata.get("selected_inner_val_fold", -1)),
        )
    return artifacts


def _resolve_embedding_path(value: object, *, feature_root: Path) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("Missing embedding_path value")
    path = Path(value).expanduser()
    if path.is_absolute():
        return path

    if path.parts and path.parts[0] == "features":
        candidates = [feature_root.parent / path, feature_root / path, PROJECT_ROOT / path]
    else:
        candidates = [feature_root / path, feature_root.parent / path, PROJECT_ROOT / path]

    unique_candidates = list(dict.fromkeys(candidates))
    for candidate in unique_candidates:
        if candidate.is_file():
            return candidate
    return unique_candidates[0]


def build_feature_matrix(
    batch: pd.DataFrame,
    *,
    feature_type: str,
    feature_names: Sequence[str],
    feature_root: Path,
) -> np.ndarray:
    if feature_type == "handcrafted":
        requested_feature_names = list(feature_names)
        selected_feature_names = requested_feature_names
        missing = [name for name in requested_feature_names if name not in batch.columns]
        if missing and _is_generic_feature_names(requested_feature_names):
            selected_feature_names = [
                column for column in batch.columns if column not in METADATA_COLUMNS
            ]
            if len(selected_feature_names) != len(requested_feature_names):
                raise ValueError(
                    "Generic LightGBM feature count does not match handcrafted "
                    f"columns: {len(requested_feature_names)} != {len(selected_feature_names)}"
                )
            if len(selected_feature_names) != len(set(selected_feature_names)):
                raise ValueError("Handcrafted feature columns contain duplicates")
            if len(selected_feature_names) == 0:
                raise ValueError("No handcrafted feature columns found")
        missing = [name for name in selected_feature_names if name not in batch.columns]
        if missing:
            raise ValueError(f"Feature table is missing feature columns: {missing[:10]}")
        matrix = batch.loc[:, selected_feature_names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    else:
        if "embedding_path" not in batch.columns:
            raise ValueError(f"{feature_type} feature table is missing embedding_path")
        vectors = []
        for value in batch["embedding_path"]:
            path = _resolve_embedding_path(value, feature_root=feature_root)
            if not path.is_file():
                raise FileNotFoundError(f"Embedding file not found: {path}")
            vectors.append(np.asarray(np.load(path), dtype=float))
        matrix = np.vstack(vectors)
    if matrix.ndim != 2 or matrix.shape[1] != len(feature_names):
        raise ValueError(
            f"Feature matrix shape mismatch: {matrix.shape} != (*, {len(feature_names)})"
        )
    if not np.isfinite(matrix).all():
        raise ValueError("Feature matrix contains non-finite values")
    return matrix


def predict_model_probability(model_artifact: object, X: np.ndarray) -> np.ndarray:
    if hasattr(model_artifact, "model"):
        return predict_mlp_probability(model_artifact.model, X)
    if hasattr(model_artifact, "estimator"):
        return predict_positive_probability(model_artifact, X)
    if hasattr(model_artifact, "predict_proba"):
        return np.asarray(model_artifact.predict_proba(X), dtype=float)[:, 1]
    raise TypeError(f"Unsupported model artifact type: {type(model_artifact)}")


def predict_all_folds(
    target: pd.DataFrame,
    *,
    artifacts: Mapping[int, FoldArtifact],
    feature_type: str,
    feature_root: Path,
    batch_size: int,
) -> dict[int, np.ndarray]:
    predictions = {fold: np.empty(len(target), dtype=float) for fold in FOLDS}
    feature_names = artifacts[0].feature_names
    for start in range(0, len(target), batch_size):
        stop = min(start + batch_size, len(target))
        batch = target.iloc[start:stop]
        X = build_feature_matrix(
            batch,
            feature_type=feature_type,
            feature_names=feature_names,
            feature_root=feature_root,
        )
        for fold in FOLDS:
            artifact = artifacts[fold]
            X_fold = artifact.scaler.transform(X) if artifact.scaler is not None else X
            predictions[fold][start:stop] = predict_model_probability(
                artifact.model,
                X_fold,
            )
    for fold, values in predictions.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Fold {fold} produced non-finite probabilities")
    return predictions


def predict_model_groups_all_folds(
    target: pd.DataFrame,
    *,
    artifact_groups: Mapping[str, Mapping[int, FoldArtifact]],
    feature_type: str,
    feature_root: Path,
    batch_size: int,
) -> dict[str, dict[int, np.ndarray]]:
    if not artifact_groups:
        raise ValueError("No artifact groups supplied for prediction")
    predictions = {
        group_name: {fold: np.empty(len(target), dtype=float) for fold in FOLDS}
        for group_name in artifact_groups
    }
    reference_artifacts = next(iter(artifact_groups.values()))
    reference_feature_names = reference_artifacts[0].feature_names
    for group_name, artifacts in artifact_groups.items():
        if set(artifacts) != set(FOLDS):
            raise ValueError(f"{group_name} does not contain all outer folds")
        feature_names = artifacts[0].feature_names
        if len(feature_names) != len(reference_feature_names):
            raise ValueError(
                f"{group_name} feature count differs from grouped reference: "
                f"{len(feature_names)} != {len(reference_feature_names)}"
            )
        if feature_type == "handcrafted" and feature_names != reference_feature_names:
            raise ValueError("Handcrafted feature groups must use identical feature names")

    for start in range(0, len(target), batch_size):
        stop = min(start + batch_size, len(target))
        batch = target.iloc[start:stop]
        X = build_feature_matrix(
            batch,
            feature_type=feature_type,
            feature_names=reference_feature_names,
            feature_root=feature_root,
        )
        for group_name, artifacts in artifact_groups.items():
            for fold in FOLDS:
                artifact = artifacts[fold]
                X_fold = artifact.scaler.transform(X) if artifact.scaler is not None else X
                predictions[group_name][fold][start:stop] = predict_model_probability(
                    artifact.model,
                    X_fold,
                )

    for group_name, fold_predictions in predictions.items():
        for fold, values in fold_predictions.items():
            if not np.isfinite(values).all():
                raise ValueError(f"{group_name} fold {fold} produced non-finite probabilities")
    return predictions


def predict_replicates_all_folds(
    target: pd.DataFrame,
    *,
    artifacts_by_rep: Mapping[int, Mapping[int, FoldArtifact]],
    feature_type: str,
    feature_root: Path,
    batch_size: int,
) -> dict[int, dict[int, np.ndarray]]:
    grouped_predictions = predict_model_groups_all_folds(
        target,
        artifact_groups={
            str(rep_number): artifacts
            for rep_number, artifacts in artifacts_by_rep.items()
        },
        feature_type=feature_type,
        feature_root=feature_root,
        batch_size=batch_size,
    )
    return {
        int(rep_number): fold_predictions
        for rep_number, fold_predictions in grouped_predictions.items()
    }


def predict_replicate_model_groups_all_folds(
    target: pd.DataFrame,
    *,
    artifact_groups: Mapping[str, Mapping[int, Mapping[int, FoldArtifact]]],
    feature_type: str,
    feature_root: Path,
    batch_size: int,
) -> dict[str, dict[int, dict[int, np.ndarray]]]:
    if not artifact_groups:
        raise ValueError("No replicate artifact groups supplied for prediction")
    predictions = {
        group_name: {
            rep_number: {fold: np.empty(len(target), dtype=float) for fold in FOLDS}
            for rep_number in artifacts_by_rep
        }
        for group_name, artifacts_by_rep in artifact_groups.items()
    }
    first_group = next(iter(artifact_groups.values()))
    first_rep = next(iter(first_group.values()))
    reference_feature_names = first_rep[0].feature_names
    for group_name, artifacts_by_rep in artifact_groups.items():
        for rep_number, artifacts in artifacts_by_rep.items():
            if set(artifacts) != set(FOLDS):
                raise ValueError(f"{group_name} rep {rep_number} does not contain all outer folds")
            feature_names = artifacts[0].feature_names
            if len(feature_names) != len(reference_feature_names):
                raise ValueError(
                    f"{group_name} rep {rep_number} feature count differs from grouped "
                    f"reference: {len(feature_names)} != {len(reference_feature_names)}"
                )
            if feature_type == "handcrafted" and feature_names != reference_feature_names:
                raise ValueError("Handcrafted replicate groups must use identical feature names")

    for start in range(0, len(target), batch_size):
        stop = min(start + batch_size, len(target))
        batch = target.iloc[start:stop]
        X = build_feature_matrix(
            batch,
            feature_type=feature_type,
            feature_names=reference_feature_names,
            feature_root=feature_root,
        )
        for group_name, artifacts_by_rep in artifact_groups.items():
            for rep_number, artifacts in artifacts_by_rep.items():
                for fold in FOLDS:
                    artifact = artifacts[fold]
                    X_fold = artifact.scaler.transform(X) if artifact.scaler is not None else X
                    predictions[group_name][rep_number][fold][start:stop] = (
                        predict_model_probability(artifact.model, X_fold)
                    )

    for group_name, predictions_by_rep in predictions.items():
        for rep_number, fold_predictions in predictions_by_rep.items():
            for fold, values in fold_predictions.items():
                if not np.isfinite(values).all():
                    raise ValueError(
                        f"{group_name} rep {rep_number} fold {fold} produced non-finite probabilities"
                    )
    return predictions


def build_prediction_tables(
    target: pd.DataFrame,
    fold_predictions: Mapping[int, Sequence[float]],
    *,
    task_name: str,
    feature_type: str,
    model_name: str,
    cohort: str,
    cough_mode: str,
    selected_inner_val_folds: Mapping[int, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    for fold in FOLDS:
        if fold not in fold_predictions:
            raise ValueError(f"Missing predictions for outer fold {fold}")
        values = np.asarray(fold_predictions[fold], dtype=float)
        if values.shape != (len(target),):
            raise ValueError(
                f"Fold {fold} prediction length mismatch: {values.shape} != {(len(target),)}"
            )

    working = target.copy().reset_index(drop=True)
    if "fold" not in working.columns:
        working["fold"] = np.nan
    fold_values = pd.to_numeric(working["fold"], errors="coerce")
    y_true = working["y_true"].astype(int) if "y_true" in working.columns else working["label"].astype(int)

    base_columns = [
        "event_key",
        "ID",
        "filename",
        "path",
        "event_stem",
        "cohort",
        "cough_mode",
    ]
    for column in base_columns:
        if column not in working.columns:
            working[column] = ""
    if working["event_key"].astype(str).eq("").all():
        working["event_key"] = (
            str(cohort)
            + "|"
            + str(cough_mode)
            + "|"
            + working["ID"].astype(str)
            + "|"
            + working["filename"].astype(str)
        )
    if working["event_stem"].astype(str).eq("").all():
        working["event_stem"] = working["filename"].astype(str).map(
            lambda value: Path(value).stem
        )
    working["cohort"] = cohort
    working["cough_mode"] = cough_mode

    fold_rows = []
    for fold in FOLDS:
        matched_mask = fold_values.eq(fold).to_numpy()
        mean_component_mask = fold_values.isna().to_numpy()
        include_mask = matched_mask | mean_component_mask
        if not include_mask.any():
            continue
        subset = working.loc[include_mask, base_columns].copy()
        subset["task_name"] = task_name
        subset["feature_type"] = feature_type
        subset["model_name"] = model_name
        subset["outer_test_fold"] = fold
        subset["selected_inner_val_fold"] = int(selected_inner_val_folds.get(fold, -1))
        subset["split"] = "inference"
        subset["tb_status"] = y_true.loc[include_mask].to_numpy(dtype=int)
        subset["y_true"] = y_true.loc[include_mask].to_numpy(dtype=int)
        subset["p_hat"] = np.asarray(fold_predictions[fold], dtype=float)[include_mask]
        subset["prediction_rule"] = np.where(
            matched_mask[include_mask],
            "fold_matched",
            "mean_5fold_component",
        )
        subset["prediction_fold"] = fold
        fold_rows.append(subset)

    fold_table = pd.concat(fold_rows, ignore_index=True) if fold_rows else pd.DataFrame()

    stacked = np.vstack([np.asarray(fold_predictions[fold], dtype=float) for fold in FOLDS])
    final_p_hat = stacked.mean(axis=0)
    prediction_fold = np.repeat(-1, len(working)).astype(int)
    prediction_rule = np.repeat("mean_5fold", len(working)).astype(object)
    for fold in FOLDS:
        mask = fold_values.eq(fold).to_numpy()
        final_p_hat[mask] = np.asarray(fold_predictions[fold], dtype=float)[mask]
        prediction_fold[mask] = fold
        prediction_rule[mask] = "fold_matched"

    final_table = working[base_columns].copy()
    final_table["task_name"] = task_name
    final_table["feature_type"] = feature_type
    final_table["model_name"] = model_name
    final_table["split"] = "inference"
    final_table["tb_status"] = y_true.to_numpy(dtype=int)
    final_table["y_true"] = y_true.to_numpy(dtype=int)
    final_table["p_hat"] = final_p_hat.astype(float)
    final_table["prediction_rule"] = prediction_rule
    final_table["prediction_fold"] = prediction_fold
    return fold_table.reset_index(drop=True), final_table.reset_index(drop=True)


def build_replicate_prediction_tables(
    target: pd.DataFrame,
    rep_fold_predictions: Mapping[int, Mapping[int, Sequence[float]]],
    *,
    task_name: str,
    feature_type: str,
    model_name: str,
    cohort: str,
    cough_mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not rep_fold_predictions:
        raise ValueError("No replicate predictions supplied")
    n_reps = len(rep_fold_predictions)
    averaged_fold_predictions: dict[int, np.ndarray] = {}
    for fold in FOLDS:
        fold_stack = []
        for rep, fold_predictions in sorted(rep_fold_predictions.items()):
            if fold not in fold_predictions:
                raise ValueError(f"Missing predictions for rep {rep} outer fold {fold}")
            values = np.asarray(fold_predictions[fold], dtype=float)
            if values.shape != (len(target),):
                raise ValueError(
                    f"Rep {rep} fold {fold} prediction length mismatch: "
                    f"{values.shape} != {(len(target),)}"
                )
            fold_stack.append(values)
        averaged_fold_predictions[fold] = np.vstack(fold_stack).mean(axis=0)

    fold_table, final_table = build_prediction_tables(
        target,
        averaged_fold_predictions,
        task_name=task_name,
        feature_type=feature_type,
        model_name=model_name,
        cohort=cohort,
        cough_mode=cough_mode,
        selected_inner_val_folds={fold: -1 for fold in FOLDS},
    )
    fold_table["replicate_rule"] = f"mean_{n_reps}rep_same_fold"
    fold_table["replicate_count"] = n_reps
    final_table["replicate_rule"] = np.where(
        final_table["prediction_rule"].eq("fold_matched"),
        f"mean_{n_reps}rep_same_fold",
        f"mean_{n_reps}rep_5fold",
    )
    final_table["replicate_count"] = n_reps
    return fold_table.reset_index(drop=True), final_table.reset_index(drop=True)


def delong_auc_ci(y_true: Sequence[int], y_score: Sequence[float]) -> tuple[float, float, float]:
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(y_score, dtype=float)
    if len(y) != len(scores):
        raise ValueError("y_true and y_score length mismatch")
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan"), float("nan")
    positives = np.sort(scores[y == 1])
    negatives = np.sort(scores[y == 0])
    m = len(positives)
    n = len(negatives)
    neg_less = np.searchsorted(negatives, positives, side="left")
    neg_leq = np.searchsorted(negatives, positives, side="right")
    v10 = (neg_less + 0.5 * (neg_leq - neg_less)) / n
    pos_less = np.searchsorted(positives, negatives, side="left")
    pos_leq = np.searchsorted(positives, negatives, side="right")
    v01 = ((m - pos_leq) + 0.5 * (pos_leq - pos_less)) / m
    auc = float(v10.mean())
    var10 = float(np.var(v10, ddof=1)) if m > 1 else 0.0
    var01 = float(np.var(v01, ddof=1)) if n > 1 else 0.0
    variance = max(var10 / m + var01 / n, 0.0)
    se = float(np.sqrt(variance))
    lower = max(0.0, auc - Z_975 * se)
    upper = min(1.0, auc + Z_975 * se)
    return auc, lower, upper


def pick_threshold_by_specificity_fast(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    target_spec: float = 0.70,
) -> float:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p):
        raise ValueError("y_true and y_prob must be one-dimensional arrays of equal length")
    if len(np.unique(y)) < 2:
        return 0.5
    negatives = np.sort(p[y == 0])
    if len(negatives) == 0:
        return 0.5
    required = target_spec * len(negatives)
    thresholds = np.unique(p)
    for threshold in thresholds:
        specificity = np.searchsorted(negatives, threshold, side="left") / len(negatives)
        if specificity >= required / len(negatives):
            return float(threshold)
    return float(np.nextafter(float(thresholds[-1]), np.inf))


def compute_fold_metrics(fold_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_columns = ["cohort", "cough_mode", "outer_test_fold"]
    for group_values, group in fold_table.groupby(group_columns, sort=True):
        cohort, cough_mode, fold = group_values
        y_true = group["y_true"].to_numpy(dtype=int)
        p_hat = group["p_hat"].to_numpy(dtype=float)
        default_metrics = compute_binary_metrics(y_true, p_hat, 0.5)
        rows.append(
            {
                "cohort": cohort,
                "cough_mode": cough_mode,
                "outer_test_fold": int(fold),
                "threshold_strategy": "default_0.5",
                "threshold": 0.5,
                "n_events": int(len(group)),
                "n_participants": int(group["ID"].nunique()),
                **default_metrics,
            }
        )
        spec70_threshold = pick_threshold_by_specificity_fast(y_true, p_hat, 0.70)
        spec70_metrics = compute_binary_metrics(y_true, p_hat, spec70_threshold)
        rows.append(
            {
                "cohort": cohort,
                "cough_mode": cough_mode,
                "outer_test_fold": int(fold),
                "threshold_strategy": "spec70_split_threshold",
                "threshold": float(spec70_threshold),
                "n_events": int(len(group)),
                "n_participants": int(group["ID"].nunique()),
                **spec70_metrics,
            }
        )
    return pd.DataFrame(rows)


def compute_combined_metrics(final_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cohort, cough_mode), group in final_table.groupby(["cohort", "cough_mode"], sort=True):
        auc, ci_lower, ci_upper = delong_auc_ci(
            group["y_true"].to_numpy(dtype=int),
            group["p_hat"].to_numpy(dtype=float),
        )
        rows.append(
            {
                "cohort": cohort,
                "cough_mode": cough_mode,
                "n_events": int(len(group)),
                "n_participants": int(group["ID"].nunique()),
                "n_fold_matched": int(group["prediction_rule"].eq("fold_matched").sum()),
                "n_mean_5fold": int(group["prediction_rule"].eq("mean_5fold").sum()),
                "auroc": auc,
                "auroc_ci_lower": ci_lower,
                "auroc_ci_upper": ci_upper,
            }
        )
    return pd.DataFrame(rows)


def copy_metrics_template(
    template_path: Path | None,
    output_path: Path,
    *,
    setting_name: str | None = None,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if template_path is None:
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Metrics summary"
        sheet["F1"] = "solicited"
        sheet["K1"] = "longitudinal"
        labels = ["AUC", "Sensitivity", "Specificity", "Sensitivity at 70% specificity", "Combined AUC"]
        sheet.append(["Setting", "Training task", "Feature", "Model", "Cohort", *labels, *labels])
        tasks = ["solicited_tb_non_tb_8"] + [
            f"longitudinal_tb_non_tb_{count}"
            for count in (8, 50, 100, 150, 200, 250, 272)
        ]
        representations = list(FEATURE_DISPLAY.values())
        representations.extend(f"{name} + clinical" for name in FEATURE_DISPLAY.values())
        representations.extend(
            f"{name} + handcrafted" for name in FEATURE_DISPLAY.values()
            if name != "Handcrafted"
        )
        for task in tasks:
            for feature in representations:
                for model in MODEL_DISPLAY.values():
                    for cohort in COHORTS:
                        sheet.append([setting_name, task, feature, model, cohort])
        workbook.save(output_path)
        return output_path

    require_path(template_path, kind="metrics summary template")
    shutil.copy2(template_path, output_path)
    workbook = load_workbook(output_path)
    sheet = workbook.active
    sheet["F1"] = "solicited"
    sheet["K1"] = "longitudinal"
    if setting_name is not None:
        for row in range(3, sheet.max_row + 1):
            sheet.cell(row=row, column=1).value = setting_name
    workbook.save(output_path)
    normalize_metrics_summary_workbook(output_path, setting_name=setting_name)
    return output_path


def normalize_metrics_summary_workbook(
    workbook_path: Path,
    *,
    setting_name: str | None = None,
) -> Path:
    require_path(workbook_path, kind="metrics summary workbook")
    workbook = load_workbook(workbook_path)
    sheet = workbook.active
    key_columns = range(1, 5)
    merged_ranges = list(sheet.merged_cells.ranges)
    for merged_range in merged_ranges:
        if merged_range.max_row < 3:
            continue
        if merged_range.max_col < 1 or merged_range.min_col > 4:
            continue
        top_left = sheet.cell(merged_range.min_row, merged_range.min_col)
        value = top_left.value
        style = copy(top_left._style)
        number_format = top_left.number_format
        alignment = copy(top_left.alignment)
        fill = copy(top_left.fill)
        font = copy(top_left.font)
        border = copy(top_left.border)
        sheet.unmerge_cells(str(merged_range))
        for row in range(merged_range.min_row, merged_range.max_row + 1):
            for column in range(max(1, merged_range.min_col), min(4, merged_range.max_col) + 1):
                cell = sheet.cell(row=row, column=column)
                cell.value = value
                cell._style = copy(style)
                cell.number_format = number_format
                cell.alignment = copy(alignment)
                cell.fill = copy(fill)
                cell.font = copy(font)
                cell.border = copy(border)

    for column in key_columns:
        current_value = None
        current_style = None
        for row in range(3, sheet.max_row + 1):
            cell = sheet.cell(row=row, column=column)
            if cell.value is not None:
                current_value = cell.value
                current_style = (
                    copy(cell._style),
                    cell.number_format,
                    copy(cell.alignment),
                    copy(cell.fill),
                    copy(cell.font),
                    copy(cell.border),
                )
            elif current_value is not None:
                cell.value = current_value
                if current_style is not None:
                    style, number_format, alignment, fill, font, border = current_style
                    cell._style = copy(style)
                    cell.number_format = number_format
                    cell.alignment = copy(alignment)
                    cell.fill = copy(fill)
                    cell.font = copy(font)
                    cell.border = copy(border)

    if setting_name is not None:
        for row in range(3, sheet.max_row + 1):
            sheet.cell(row=row, column=1).value = setting_name

    workbook.save(workbook_path)
    return workbook_path


def _format_mean_sd(values: Sequence[float]) -> str:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return "NA"
    mean = float(np.mean(array))
    sd = float(np.std(array, ddof=1)) if len(array) > 1 else 0.0
    return f"{mean:.3f} ± {sd:.3f}"


def _format_auc_ci(row: pd.Series | None) -> str:
    if row is None:
        return "NA"
    values = [row.get("auroc"), row.get("auroc_ci_lower"), row.get("auroc_ci_upper")]
    if not all(np.isfinite(float(value)) for value in values):
        return "NA"
    return f"{float(values[0]):.3f} (95% CI {float(values[1]):.3f}-{float(values[2]):.3f})"


def build_workbook_values(
    *,
    fold_metrics: pd.DataFrame,
    combined_metrics: pd.DataFrame,
) -> dict[tuple[str, str], list[str]]:
    values: dict[tuple[str, str], list[str]] = {}
    for cohort in COHORTS:
        for cough_mode in COUGH_MODES:
            group = fold_metrics.loc[
                fold_metrics["cohort"].eq(cohort)
                & fold_metrics["cough_mode"].eq(cough_mode)
            ]
            default = group.loc[group["threshold_strategy"].eq("default_0.5")]
            spec70 = group.loc[group["threshold_strategy"].eq("spec70_split_threshold")]
            combined_group = combined_metrics.loc[
                combined_metrics["cohort"].eq(cohort)
                & combined_metrics["cough_mode"].eq(cough_mode)
            ]
            combined_row = None if combined_group.empty else combined_group.iloc[0]
            values[(cohort, cough_mode)] = [
                _format_mean_sd(default["auroc"].to_numpy(dtype=float)),
                _format_mean_sd(default["sensitivity"].to_numpy(dtype=float)),
                _format_mean_sd(default["specificity"].to_numpy(dtype=float)),
                _format_mean_sd(spec70["sensitivity"].to_numpy(dtype=float)),
                _format_auc_ci(combined_row),
            ]
    return values


def build_final_counts(final_predictions: pd.DataFrame) -> list[dict[str, object]]:
    counts = (
        final_predictions.groupby(["cohort", "cough_mode"], sort=True)
        .size()
        .reset_index(name="n_events")
    )
    counts["n_events"] = counts["n_events"].astype(int)
    return counts.to_dict(orient="records")


def fill_metrics_summary(
    workbook_path: Path,
    *,
    spec: ModelSpec,
    fold_metrics: pd.DataFrame,
    combined_metrics: pd.DataFrame,
) -> Path:
    workbook = load_workbook(workbook_path)
    sheet = workbook.active
    values = build_workbook_values(
        fold_metrics=fold_metrics,
        combined_metrics=combined_metrics,
    )
    current = {"setting": None, "task": None, "feature": None, "model": None}
    for row in range(3, sheet.max_row + 1):
        setting_value = sheet.cell(row=row, column=1).value
        task_value = sheet.cell(row=row, column=2).value
        feature_value = sheet.cell(row=row, column=3).value
        model_value = sheet.cell(row=row, column=4).value
        test_set = sheet.cell(row=row, column=5).value
        if setting_value is not None:
            current["setting"] = str(setting_value)
        if task_value is not None:
            current["task"] = str(task_value)
        if feature_value is not None:
            current["feature"] = str(feature_value)
        if model_value is not None:
            current["model"] = str(model_value)
        if (
            current["task"] == spec.task_name
            and current["feature"] == spec.feature_display
            and current["model"] == spec.model_display
            and test_set in COHORTS
        ):
            for cough_mode, columns in SUMMARY_COLUMNS.items():
                for column, value in zip(columns, values[(str(test_set), cough_mode)]):
                    sheet.cell(row=row, column=column).value = value
    workbook.save(workbook_path)
    return workbook_path


def aggregate_metrics_summaries(
    *,
    template_path: Path | None,
    source_paths: Sequence[Path],
    output_path: Path,
    setting_name: str | None = None,
) -> Path:
    if not source_paths:
        raise ValueError("No metrics summary workbooks supplied for aggregation")
    output_path = output_path.expanduser()
    copy_metrics_template(template_path, output_path, setting_name=setting_name)
    workbook = load_workbook(output_path)
    sheet = workbook.active
    for row in range(3, sheet.max_row + 1):
        for column in range(6, 16):
            sheet.cell(row=row, column=column).value = None

    for source_path in source_paths:
        require_path(source_path, kind="source metrics summary workbook")
        source_workbook = load_workbook(source_path, data_only=False)
        source_sheet = source_workbook.active
        for row in range(3, min(sheet.max_row, source_sheet.max_row) + 1):
            values = [
                source_sheet.cell(row=row, column=column).value
                for column in range(6, 16)
            ]
            if any(value is not None for value in values):
                for column, value in zip(range(6, 16), values):
                    sheet.cell(row=row, column=column).value = value

    sheet["F1"] = "solicited"
    sheet["K1"] = "longitudinal"
    workbook.save(output_path)
    return output_path


def collect_setting_metrics_summary_paths(setting_root: Path) -> list[Path]:
    setting_root = setting_root.expanduser().resolve()
    require_path(setting_root, kind="setting root")
    paths: list[Path] = []

    for metrics_path in sorted(setting_root.glob("audio_only_*/metrics_summary.xlsx")):
        paths.append(metrics_path.resolve())

    latest_by_task: dict[Path, tuple[str, Path]] = {}
    for summary_path in sorted(setting_root.glob("*/inference/audio_only_batch_*/batch_summary.csv")):
        try:
            summary = pd.read_csv(summary_path)
        except Exception:  # noqa: BLE001 - skip unreadable partial batch summaries.
            continue
        if "status" not in summary.columns or "output_dir" not in summary.columns:
            continue
        if summary.empty or not summary["status"].eq("complete").all():
            continue
        task_root = summary_path.parents[2]
        batch_id = summary_path.parent.name.removeprefix("audio_only_batch_")
        current = latest_by_task.get(task_root)
        if current is None or batch_id > current[0]:
            latest_by_task[task_root] = (batch_id, summary_path)

    for _, summary_path in sorted(latest_by_task.values(), key=lambda item: str(item[1])):
        summary = pd.read_csv(summary_path)
        for output_dir in summary["output_dir"].dropna():
            metrics_path = Path(str(output_dir)).expanduser().resolve() / "metrics_summary.xlsx"
            if metrics_path.is_file():
                paths.append(metrics_path)

    return list(dict.fromkeys(paths))


def write_outputs(
    output_dir: Path,
    *,
    template_path: Path | None,
    spec: ModelSpec,
    fold_metrics: pd.DataFrame,
    combined_metrics: pd.DataFrame,
    missing_rows: list[dict[str, object]],
    fold_predictions: pd.DataFrame,
    final_predictions: pd.DataFrame,
    run_config: dict[str, object],
    save_event_predictions: bool,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_summary = copy_metrics_template(
        template_path,
        output_dir / "metrics_summary.xlsx",
        setting_name=spec.setting_name,
    )
    fill_metrics_summary(
        metrics_summary,
        spec=spec,
        fold_metrics=fold_metrics,
        combined_metrics=combined_metrics,
    )
    paths = {
        "metrics_summary": metrics_summary,
        "fold_metrics": output_dir / "fold_metrics.csv",
        "combined_metrics": output_dir / "combined_metrics.csv",
        "missing_report": output_dir / "missing_report.csv",
        "run_config": output_dir / "run_config.json",
    }
    fold_metrics.to_csv(paths["fold_metrics"], index=False)
    combined_metrics.to_csv(paths["combined_metrics"], index=False)
    missing_report = pd.DataFrame(
        missing_rows,
        columns=["cohort", "cough_mode", "ID", "issue"],
    )
    missing_report.to_csv(paths["missing_report"], index=False)
    paths["run_config"].write_text(
        json.dumps(run_config, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    if save_event_predictions:
        paths["fold_predictions"] = output_dir / "fold_predictions.csv"
        paths["final_predictions"] = output_dir / "final_predictions.csv"
        fold_predictions.to_csv(paths["fold_predictions"], index=False)
        final_predictions.to_csv(paths["final_predictions"], index=False)
    return paths


def _replicate_number(spec: ModelSpec) -> int:
    if spec.rep_name is None:
        raise ValueError(f"Missing replicate name for {spec.model_root}")
    try:
        return int(spec.rep_name.removeprefix("rep_"))
    except ValueError as exc:
        raise ValueError(f"Invalid replicate name: {spec.rep_name}") from exc


def _logical_replicate_spec(model_roots: Sequence[Path]) -> ModelSpec:
    virtual_root = replicate_virtual_model_root(model_roots)
    first = resolve_model_spec(model_roots[0])
    return ModelSpec(
        model_root=virtual_root,
        setting_root=first.setting_root,
        setting_name=first.setting_name,
        task_name=first.task_name,
        feature_type=first.feature_type,
        model_name=first.model_name,
        feature_display=first.feature_display,
        model_display=first.model_display,
        rep_name=None,
    )


def run_replicate_inference(
    args: argparse.Namespace,
    *,
    model_roots: Sequence[Path],
    output_dir: Path,
) -> dict[str, Path]:
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {output_dir}")

    model_roots = [path.expanduser().resolve() for path in model_roots]
    spec = _logical_replicate_spec(model_roots)
    rep_specs = [resolve_model_spec(model_root) for model_root in model_roots]
    rep_numbers = [_replicate_number(rep_spec) for rep_spec in rep_specs]
    if sorted(rep_numbers) != list(REPLICATES):
        raise ValueError(f"Expected replicate numbers {list(REPLICATES)}, got {sorted(rep_numbers)}")

    t1, folds = load_t1_ids_and_folds(args.t1_path, args.participant_folds)
    artifacts_by_rep = {
        rep_number: load_artifacts(rep_spec.model_root)
        for rep_number, rep_spec in zip(rep_numbers, rep_specs)
    }
    missing_rows: list[dict[str, object]] = []
    fold_prediction_tables = []
    final_prediction_tables = []
    input_paths: dict[str, str] = {}

    for cohort in COHORTS:
        for cough_mode in COUGH_MODES:
            feature_root = (
                args.tbscreen_feature_root if cohort == "T3" else args.dream_feature_root
            )
            path = feature_table_path(feature_root, spec.feature_type, cough_mode)
            input_paths[f"{cohort}_{cough_mode}"] = str(path)
            target = prepare_target_table(
                read_feature_table(path),
                cohort=cohort,
                cough_mode=cough_mode,
                t1=t1,
                folds=folds,
                missing_rows=missing_rows,
            )
            rep_fold_predictions = predict_replicates_all_folds(
                target,
                artifacts_by_rep=artifacts_by_rep,
                feature_type=spec.feature_type,
                feature_root=feature_root,
                batch_size=args.batch_size,
            )
            fold_table, final_table = build_replicate_prediction_tables(
                target,
                rep_fold_predictions,
                task_name=spec.task_name,
                feature_type=spec.feature_type,
                model_name=spec.model_name,
                cohort=cohort,
                cough_mode=cough_mode,
            )
            fold_prediction_tables.append(fold_table)
            final_prediction_tables.append(final_table)

    fold_predictions = pd.concat(fold_prediction_tables, ignore_index=True)
    final_predictions = pd.concat(final_prediction_tables, ignore_index=True)
    fold_metrics = compute_fold_metrics(fold_predictions)
    combined_metrics = compute_combined_metrics(final_predictions)

    run_config = {
        "model_root": str(spec.model_root),
        "replicate_model_roots": [str(path) for path in model_roots],
        "replicate_names": [rep_spec.rep_name for rep_spec in rep_specs],
        "n_replicates": len(model_roots),
        "task_layout": f"replicate_{len(model_roots)}",
        "replicate_fold_aggregation": f"mean_{len(model_roots)}rep_same_fold",
        "replicate_combined_aggregation": (
            f"fold_matched_mean_{len(model_roots)}rep_same_fold_else_"
            f"mean_{len(model_roots)}rep_5fold"
        ),
        "setting_root": str(spec.setting_root),
        "setting_name": spec.setting_name,
        "task_name": spec.task_name,
        "feature_type": spec.feature_type,
        "model_name": spec.model_name,
        "template_workbook": str(args.template_workbook),
        "t1_path": str(args.t1_path),
        "participant_folds": str(args.participant_folds),
        "dream_feature_root": str(args.dream_feature_root),
        "tbscreen_feature_root": str(args.tbscreen_feature_root),
        "feature_tables": input_paths,
        "batch_size": int(args.batch_size),
        "save_event_predictions": bool(args.save_event_predictions),
        "n_fold_prediction_rows": int(len(fold_predictions)),
        "n_final_prediction_rows": int(len(final_predictions)),
        "final_counts": build_final_counts(final_predictions),
    }
    return write_outputs(
        output_dir,
        template_path=args.template_workbook,
        spec=spec,
        fold_metrics=fold_metrics,
        combined_metrics=combined_metrics,
        missing_rows=missing_rows,
        fold_predictions=fold_predictions,
        final_predictions=final_predictions,
        run_config=run_config,
        save_event_predictions=args.save_event_predictions,
    )


def run_inference(args: argparse.Namespace) -> dict[str, Path]:
    model_root = args.model_root.expanduser().resolve()
    if is_replicate_model_root(model_root):
        model_roots = replicate_model_roots_from_model_root(model_root)
        logical_root = replicate_virtual_model_root(model_roots)
        output_dir = args.output_dir or default_output_dir(logical_root)
        output_dir = output_dir.expanduser().resolve()
        if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
            raise FileExistsError(f"Output directory is not empty: {output_dir}")
        return run_replicate_inference(
            args,
            model_roots=model_roots,
            output_dir=output_dir,
        )

    spec = resolve_model_spec(model_root)
    output_dir = args.output_dir or default_output_dir(model_root)
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    t1, folds = load_t1_ids_and_folds(args.t1_path, args.participant_folds)
    artifacts = load_artifacts(model_root)
    selected_inner_val_folds = {
        fold: artifact.selected_inner_val_fold for fold, artifact in artifacts.items()
    }
    missing_rows: list[dict[str, object]] = []
    fold_prediction_tables = []
    final_prediction_tables = []
    input_paths: dict[str, str] = {}

    for cohort in COHORTS:
        for cough_mode in COUGH_MODES:
            feature_root = (
                args.tbscreen_feature_root if cohort == "T3" else args.dream_feature_root
            )
            path = feature_table_path(feature_root, spec.feature_type, cough_mode)
            input_paths[f"{cohort}_{cough_mode}"] = str(path)
            target = prepare_target_table(
                read_feature_table(path),
                cohort=cohort,
                cough_mode=cough_mode,
                t1=t1,
                folds=folds,
                missing_rows=missing_rows,
            )
            predictions = predict_all_folds(
                target,
                artifacts=artifacts,
                feature_type=spec.feature_type,
                feature_root=feature_root,
                batch_size=args.batch_size,
            )
            fold_table, final_table = build_prediction_tables(
                target,
                predictions,
                task_name=spec.task_name,
                feature_type=spec.feature_type,
                model_name=spec.model_name,
                cohort=cohort,
                cough_mode=cough_mode,
                selected_inner_val_folds=selected_inner_val_folds,
            )
            fold_prediction_tables.append(fold_table)
            final_prediction_tables.append(final_table)

    fold_predictions = pd.concat(fold_prediction_tables, ignore_index=True)
    final_predictions = pd.concat(final_prediction_tables, ignore_index=True)
    fold_metrics = compute_fold_metrics(fold_predictions)
    combined_metrics = compute_combined_metrics(final_predictions)

    run_config = {
        "model_root": str(model_root),
        "setting_root": str(spec.setting_root),
        "setting_name": spec.setting_name,
        "task_name": spec.task_name,
        "feature_type": spec.feature_type,
        "model_name": spec.model_name,
        "template_workbook": str(args.template_workbook),
        "t1_path": str(args.t1_path),
        "participant_folds": str(args.participant_folds),
        "dream_feature_root": str(args.dream_feature_root),
        "tbscreen_feature_root": str(args.tbscreen_feature_root),
        "feature_tables": input_paths,
        "batch_size": int(args.batch_size),
        "save_event_predictions": bool(args.save_event_predictions),
        "n_fold_prediction_rows": int(len(fold_predictions)),
        "n_final_prediction_rows": int(len(final_predictions)),
        "final_counts": build_final_counts(final_predictions),
    }
    return write_outputs(
        output_dir,
        template_path=args.template_workbook,
        spec=spec,
        fold_metrics=fold_metrics,
        combined_metrics=combined_metrics,
        missing_rows=missing_rows,
        fold_predictions=fold_predictions,
        final_predictions=final_predictions,
        run_config=run_config,
        save_event_predictions=args.save_event_predictions,
    )


def build_batch_work_items(model_roots: Sequence[Path]) -> list[list[Path]]:
    grouped_by_feature: dict[str, list[Path]] = {}
    for model_root in model_roots:
        feature_type = model_root.parent.name.lower()
        if feature_type in GROUPABLE_FEATURE_TYPES:
            grouped_by_feature.setdefault(feature_type, []).append(model_root)

    emitted_features: set[str] = set()
    work_items: list[list[Path]] = []
    for model_root in model_roots:
        feature_type = model_root.parent.name.lower()
        if feature_type in GROUPABLE_FEATURE_TYPES:
            if feature_type in emitted_features:
                continue
            emitted_features.add(feature_type)
            work_items.append(grouped_by_feature[feature_type])
        else:
            work_items.append([model_root])
    return work_items


def build_replicate_batch_work_items(model_groups: Sequence[Sequence[Path]]) -> list[list[list[Path]]]:
    grouped_by_feature: dict[str, list[list[Path]]] = {}
    for model_group in model_groups:
        spec = _logical_replicate_spec(model_group)
        if spec.feature_type in GROUPABLE_FEATURE_TYPES:
            grouped_by_feature.setdefault(spec.feature_type, []).append(list(model_group))

    emitted_features: set[str] = set()
    work_items: list[list[list[Path]]] = []
    for model_group in model_groups:
        spec = _logical_replicate_spec(model_group)
        if spec.feature_type in GROUPABLE_FEATURE_TYPES:
            if spec.feature_type in emitted_features:
                continue
            emitted_features.add(spec.feature_type)
            work_items.append(grouped_by_feature[spec.feature_type])
        else:
            work_items.append([list(model_group)])
    return work_items


def run_grouped_inference(
    args: argparse.Namespace,
    *,
    model_roots: Sequence[Path],
    output_dirs: Mapping[Path, Path],
) -> dict[Path, dict[str, Path]]:
    if not model_roots:
        raise ValueError("No model roots supplied for grouped inference")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    specs = {model_root: resolve_model_spec(model_root) for model_root in model_roots}
    feature_types = {spec.feature_type for spec in specs.values()}
    if len(feature_types) != 1:
        raise ValueError(f"Grouped inference requires one feature type, got {sorted(feature_types)}")
    feature_type = next(iter(feature_types))
    if feature_type not in GROUPABLE_FEATURE_TYPES:
        raise ValueError(f"Feature type is not groupable: {feature_type}")

    for model_root in model_roots:
        output_dir = output_dirs[model_root].expanduser().resolve()
        if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
            raise FileExistsError(f"Output directory is not empty: {output_dir}")

    t1, folds = load_t1_ids_and_folds(args.t1_path, args.participant_folds)
    artifacts_by_model = {
        model_root: load_artifacts(model_root)
        for model_root in model_roots
    }
    selected_inner_val_folds = {
        model_root: {
            fold: artifact.selected_inner_val_fold
            for fold, artifact in artifacts.items()
        }
        for model_root, artifacts in artifacts_by_model.items()
    }
    missing_rows = {model_root: [] for model_root in model_roots}
    fold_prediction_tables = {model_root: [] for model_root in model_roots}
    final_prediction_tables = {model_root: [] for model_root in model_roots}
    input_paths: dict[str, str] = {}

    for cohort in COHORTS:
        for cough_mode in COUGH_MODES:
            feature_root = (
                args.tbscreen_feature_root if cohort == "T3" else args.dream_feature_root
            )
            path = feature_table_path(feature_root, feature_type, cough_mode)
            input_paths[f"{cohort}_{cough_mode}"] = str(path)
            target_missing_rows: list[dict[str, object]] = []
            target = prepare_target_table(
                read_feature_table(path),
                cohort=cohort,
                cough_mode=cough_mode,
                t1=t1,
                folds=folds,
                missing_rows=target_missing_rows,
            )
            predictions_by_model = predict_model_groups_all_folds(
                target,
                artifact_groups={
                    str(model_root): artifacts
                    for model_root, artifacts in artifacts_by_model.items()
                },
                feature_type=feature_type,
                feature_root=feature_root,
                batch_size=args.batch_size,
            )
            for model_root in model_roots:
                missing_rows[model_root].extend(target_missing_rows)
                spec = specs[model_root]
                fold_table, final_table = build_prediction_tables(
                    target,
                    predictions_by_model[str(model_root)],
                    task_name=spec.task_name,
                    feature_type=spec.feature_type,
                    model_name=spec.model_name,
                    cohort=cohort,
                    cough_mode=cough_mode,
                    selected_inner_val_folds=selected_inner_val_folds[model_root],
                )
                fold_prediction_tables[model_root].append(fold_table)
                final_prediction_tables[model_root].append(final_table)

    outputs: dict[Path, dict[str, Path]] = {}
    for model_root in model_roots:
        spec = specs[model_root]
        fold_predictions = pd.concat(fold_prediction_tables[model_root], ignore_index=True)
        final_predictions = pd.concat(final_prediction_tables[model_root], ignore_index=True)
        fold_metrics = compute_fold_metrics(fold_predictions)
        combined_metrics = compute_combined_metrics(final_predictions)
        run_config = {
            "model_root": str(model_root),
            "setting_root": str(spec.setting_root),
            "setting_name": spec.setting_name,
            "task_name": spec.task_name,
            "feature_type": spec.feature_type,
            "model_name": spec.model_name,
            "template_workbook": str(args.template_workbook),
            "t1_path": str(args.t1_path),
            "participant_folds": str(args.participant_folds),
            "dream_feature_root": str(args.dream_feature_root),
            "tbscreen_feature_root": str(args.tbscreen_feature_root),
            "feature_tables": input_paths,
            "batch_size": int(args.batch_size),
            "save_event_predictions": bool(args.save_event_predictions),
            "grouped_inference": True,
            "n_fold_prediction_rows": int(len(fold_predictions)),
            "n_final_prediction_rows": int(len(final_predictions)),
            "final_counts": build_final_counts(final_predictions),
        }
        outputs[model_root] = write_outputs(
            output_dirs[model_root],
            template_path=args.template_workbook,
            spec=spec,
            fold_metrics=fold_metrics,
            combined_metrics=combined_metrics,
            missing_rows=missing_rows[model_root],
            fold_predictions=fold_predictions,
            final_predictions=final_predictions,
            run_config=run_config,
            save_event_predictions=args.save_event_predictions,
        )
    return outputs


def run_grouped_replicate_inference(
    args: argparse.Namespace,
    *,
    model_groups: Sequence[Sequence[Path]],
    output_dirs: Mapping[Path, Path],
) -> dict[Path, dict[str, Path]]:
    if not model_groups:
        raise ValueError("No replicate model groups supplied for grouped inference")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    logical_specs = {
        replicate_virtual_model_root(model_group): _logical_replicate_spec(model_group)
        for model_group in model_groups
    }
    feature_types = {spec.feature_type for spec in logical_specs.values()}
    if len(feature_types) != 1:
        raise ValueError(f"Grouped replicate inference requires one feature type, got {sorted(feature_types)}")
    feature_type = next(iter(feature_types))
    if feature_type not in GROUPABLE_FEATURE_TYPES:
        raise ValueError(f"Feature type is not groupable: {feature_type}")

    model_groups_by_virtual_root = {
        replicate_virtual_model_root(model_group): [path.expanduser().resolve() for path in model_group]
        for model_group in model_groups
    }
    for virtual_root in model_groups_by_virtual_root:
        output_dir = output_dirs[virtual_root].expanduser().resolve()
        if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
            raise FileExistsError(f"Output directory is not empty: {output_dir}")

    t1, folds = load_t1_ids_and_folds(args.t1_path, args.participant_folds)
    artifacts_by_virtual_root = {}
    rep_specs_by_virtual_root = {}
    for virtual_root, model_roots in model_groups_by_virtual_root.items():
        rep_specs = [resolve_model_spec(model_root) for model_root in model_roots]
        rep_numbers = [_replicate_number(rep_spec) for rep_spec in rep_specs]
        if sorted(rep_numbers) != list(REPLICATES):
            raise ValueError(f"Expected replicate numbers {list(REPLICATES)}, got {sorted(rep_numbers)}")
        rep_specs_by_virtual_root[virtual_root] = rep_specs
        artifacts_by_virtual_root[virtual_root] = {
            rep_number: load_artifacts(rep_spec.model_root)
            for rep_number, rep_spec in zip(rep_numbers, rep_specs)
        }

    missing_rows = {virtual_root: [] for virtual_root in model_groups_by_virtual_root}
    fold_prediction_tables = {virtual_root: [] for virtual_root in model_groups_by_virtual_root}
    final_prediction_tables = {virtual_root: [] for virtual_root in model_groups_by_virtual_root}
    input_paths: dict[str, str] = {}

    for cohort in COHORTS:
        for cough_mode in COUGH_MODES:
            feature_root = (
                args.tbscreen_feature_root if cohort == "T3" else args.dream_feature_root
            )
            path = feature_table_path(feature_root, feature_type, cough_mode)
            input_paths[f"{cohort}_{cough_mode}"] = str(path)
            target_missing_rows: list[dict[str, object]] = []
            target = prepare_target_table(
                read_feature_table(path),
                cohort=cohort,
                cough_mode=cough_mode,
                t1=t1,
                folds=folds,
                missing_rows=target_missing_rows,
            )
            predictions_by_virtual_root = predict_replicate_model_groups_all_folds(
                target,
                artifact_groups={
                    str(virtual_root): artifacts_by_rep
                    for virtual_root, artifacts_by_rep in artifacts_by_virtual_root.items()
                },
                feature_type=feature_type,
                feature_root=feature_root,
                batch_size=args.batch_size,
            )
            for virtual_root, spec in logical_specs.items():
                missing_rows[virtual_root].extend(target_missing_rows)
                fold_table, final_table = build_replicate_prediction_tables(
                    target,
                    predictions_by_virtual_root[str(virtual_root)],
                    task_name=spec.task_name,
                    feature_type=spec.feature_type,
                    model_name=spec.model_name,
                    cohort=cohort,
                    cough_mode=cough_mode,
                )
                fold_prediction_tables[virtual_root].append(fold_table)
                final_prediction_tables[virtual_root].append(final_table)

    outputs: dict[Path, dict[str, Path]] = {}
    for virtual_root, spec in logical_specs.items():
        model_roots = model_groups_by_virtual_root[virtual_root]
        rep_specs = rep_specs_by_virtual_root[virtual_root]
        fold_predictions = pd.concat(fold_prediction_tables[virtual_root], ignore_index=True)
        final_predictions = pd.concat(final_prediction_tables[virtual_root], ignore_index=True)
        fold_metrics = compute_fold_metrics(fold_predictions)
        combined_metrics = compute_combined_metrics(final_predictions)
        run_config = {
            "model_root": str(spec.model_root),
            "replicate_model_roots": [str(path) for path in model_roots],
            "replicate_names": [rep_spec.rep_name for rep_spec in rep_specs],
            "n_replicates": len(model_roots),
            "task_layout": f"replicate_{len(model_roots)}",
            "replicate_fold_aggregation": f"mean_{len(model_roots)}rep_same_fold",
            "replicate_combined_aggregation": (
                f"fold_matched_mean_{len(model_roots)}rep_same_fold_else_"
                f"mean_{len(model_roots)}rep_5fold"
            ),
            "setting_root": str(spec.setting_root),
            "setting_name": spec.setting_name,
            "task_name": spec.task_name,
            "feature_type": spec.feature_type,
            "model_name": spec.model_name,
            "template_workbook": str(args.template_workbook),
            "t1_path": str(args.t1_path),
            "participant_folds": str(args.participant_folds),
            "dream_feature_root": str(args.dream_feature_root),
            "tbscreen_feature_root": str(args.tbscreen_feature_root),
            "feature_tables": input_paths,
            "batch_size": int(args.batch_size),
            "save_event_predictions": bool(args.save_event_predictions),
            "grouped_replicate_inference": True,
            "n_grouped_logical_models": len(model_groups),
            "n_fold_prediction_rows": int(len(fold_predictions)),
            "n_final_prediction_rows": int(len(final_predictions)),
            "final_counts": build_final_counts(final_predictions),
        }
        outputs[virtual_root] = write_outputs(
            output_dirs[virtual_root],
            template_path=args.template_workbook,
            spec=spec,
            fold_metrics=fold_metrics,
            combined_metrics=combined_metrics,
            missing_rows=missing_rows[virtual_root],
            fold_predictions=fold_predictions,
            final_predictions=final_predictions,
            run_config=run_config,
            save_event_predictions=args.save_event_predictions,
        )
    return outputs


def _batch_summary_path(task_root: Path, batch_run_id: str) -> Path:
    return task_root / "inference" / f"audio_only_batch_{batch_run_id}" / "batch_summary.csv"


def _batch_args(base_args: argparse.Namespace, model_root: Path, output_dir: Path) -> argparse.Namespace:
    values = vars(base_args).copy()
    values["task_root"] = None
    values["model_root"] = model_root
    values["output_dir"] = output_dir
    return argparse.Namespace(**values)


def run_batch_inference(args: argparse.Namespace) -> Path:
    task_root = args.task_root.expanduser().resolve()
    if args.output_dir is not None:
        raise ValueError("--output-dir is only supported for single-model mode")
    batch_run_id = args.batch_run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    if is_replicate_task_root(task_root):
        return run_replicate_batch_inference(
            args,
            task_root=task_root,
            batch_run_id=batch_run_id,
        )

    model_roots = discover_model_roots(
        task_root,
        exclude_model_roots=args.exclude_model_root,
    )
    if not model_roots:
        raise ValueError(f"No complete model roots found under {task_root}")

    summary_path = _batch_summary_path(task_root, batch_run_id)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "index": index,
            "n_models": len(model_roots),
            "model_root": str(model_root),
            "output_dir": str(batch_output_dir(model_root, batch_run_id)),
            "status": "pending",
            "message": "",
        }
        for index, model_root in enumerate(model_roots, start=1)
    ]
    row_by_model_root = {
        Path(row["model_root"]): row
        for row in rows
    }
    output_dirs = {
        model_root: Path(row_by_model_root[model_root]["output_dir"])
        for model_root in model_roots
    }
    pd.DataFrame(rows).to_csv(summary_path, index=False)

    for work_item in build_batch_work_items(model_roots):
        label = (
            str(work_item[0])
            if len(work_item) == 1
            else f"{work_item[0].parent} ({len(work_item)} models)"
        )
        for model_root in work_item:
            row_by_model_root[model_root]["status"] = "started"
            row_by_model_root[model_root]["message"] = ""
        pd.DataFrame(rows).to_csv(summary_path, index=False)
        start_index = min(int(row_by_model_root[model_root]["index"]) for model_root in work_item)
        end_index = max(int(row_by_model_root[model_root]["index"]) for model_root in work_item)
        progress = f"{start_index}/{len(model_roots)}" if start_index == end_index else f"{start_index}-{end_index}/{len(model_roots)}"
        print(f"[{progress}] START {label}", flush=True)
        try:
            if len(work_item) == 1:
                model_root = work_item[0]
                run_inference(_batch_args(args, model_root, output_dirs[model_root]))
            else:
                run_grouped_inference(
                    args,
                    model_roots=work_item,
                    output_dirs=output_dirs,
                )
        except Exception as exc:  # noqa: BLE001 - keep batch progress visible.
            for model_root in work_item:
                row_by_model_root[model_root]["status"] = "failed"
                row_by_model_root[model_root]["message"] = f"{type(exc).__name__}: {exc}"
            print(f"[{progress}] FAILED {label}: {exc}", flush=True)
        else:
            for model_root in work_item:
                row_by_model_root[model_root]["status"] = "complete"
                row_by_model_root[model_root]["message"] = ""
            print(f"[{progress}] COMPLETE {label}", flush=True)
        pd.DataFrame(rows).to_csv(summary_path, index=False)
    if all(row["status"] == "complete" for row in rows) and not getattr(args, "skip_root_aggregate", False):
        source_paths = collect_setting_metrics_summary_paths(task_root.parent)
        aggregate_path = aggregate_metrics_summaries(
            template_path=args.template_workbook,
            source_paths=source_paths,
            output_path=task_root.parent / "metrics_summary.xlsx",
            setting_name=task_root.parent.name,
        )
        print(f"Aggregated metrics summary: {aggregate_path}", flush=True)
    return summary_path


def run_replicate_batch_inference(
    args: argparse.Namespace,
    *,
    task_root: Path,
    batch_run_id: str,
) -> Path:
    model_groups = discover_replicate_model_groups(
        task_root,
        exclude_model_roots=args.exclude_model_root,
    )
    if not model_groups:
        raise ValueError(f"No complete replicate model groups found under {task_root}")

    summary_path = _batch_summary_path(task_root, batch_run_id)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, model_roots in enumerate(model_groups, start=1):
        virtual_root = replicate_virtual_model_root(model_roots)
        rows.append(
            {
                "index": index,
                "n_models": len(model_groups),
                "model_root": str(virtual_root),
                "replicate_model_roots": ";".join(str(path) for path in model_roots),
                "output_dir": str(batch_output_dir(virtual_root, batch_run_id)),
                "status": "pending",
                "message": "",
            }
        )
    pd.DataFrame(rows).to_csv(summary_path, index=False)

    row_by_virtual_root = {
        Path(row["model_root"]): row
        for row in rows
    }
    output_dirs = {
        Path(row["model_root"]): Path(row["output_dir"])
        for row in rows
    }

    for work_item in build_replicate_batch_work_items(model_groups):
        virtual_roots = [replicate_virtual_model_root(model_group) for model_group in work_item]
        label = (
            str(virtual_roots[0])
            if len(virtual_roots) == 1
            else f"{virtual_roots[0].parent} ({len(virtual_roots)} models)"
        )
        for virtual_root in virtual_roots:
            row_by_virtual_root[virtual_root]["status"] = "started"
            row_by_virtual_root[virtual_root]["message"] = ""
        pd.DataFrame(rows).to_csv(summary_path, index=False)
        start_index = min(int(row_by_virtual_root[virtual_root]["index"]) for virtual_root in virtual_roots)
        end_index = max(int(row_by_virtual_root[virtual_root]["index"]) for virtual_root in virtual_roots)
        progress = f"{start_index}/{len(model_groups)}" if start_index == end_index else f"{start_index}-{end_index}/{len(model_groups)}"
        print(f"[{progress}] START {label}", flush=True)
        try:
            if len(work_item) == 1:
                virtual_root = virtual_roots[0]
                run_replicate_inference(
                    args,
                    model_roots=work_item[0],
                    output_dir=output_dirs[virtual_root],
                )
            else:
                run_grouped_replicate_inference(
                    args,
                    model_groups=work_item,
                    output_dirs=output_dirs,
                )
        except Exception as exc:  # noqa: BLE001 - keep batch progress visible.
            for virtual_root in virtual_roots:
                row_by_virtual_root[virtual_root]["status"] = "failed"
                row_by_virtual_root[virtual_root]["message"] = f"{type(exc).__name__}: {exc}"
            print(f"[{progress}] FAILED {label}: {exc}", flush=True)
        else:
            for virtual_root in virtual_roots:
                row_by_virtual_root[virtual_root]["status"] = "complete"
                row_by_virtual_root[virtual_root]["message"] = ""
            print(f"[{progress}] COMPLETE {label}", flush=True)
        pd.DataFrame(rows).to_csv(summary_path, index=False)

    if all(row["status"] == "complete" for row in rows) and not getattr(args, "skip_root_aggregate", False):
        source_paths = collect_setting_metrics_summary_paths(task_root.parent)
        aggregate_path = aggregate_metrics_summaries(
            template_path=args.template_workbook,
            source_paths=source_paths,
            output_path=task_root.parent / "metrics_summary.xlsx",
            setting_name=task_root.parent.name,
        )
        print(f"Aggregated metrics summary: {aggregate_path}", flush=True)
    return summary_path


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.task_root is not None:
        summary_path = run_batch_inference(args)
        summary = pd.read_csv(summary_path)
        n_failed = int(summary["status"].eq("failed").sum())
        print(f"Batch summary: {summary_path}")
        print(f"Batch complete={n_failed == 0} failed={n_failed}")
        return 1 if n_failed else 0

    paths = run_inference(args)
    print(f"Output directory: {paths['run_config'].parent}")
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
