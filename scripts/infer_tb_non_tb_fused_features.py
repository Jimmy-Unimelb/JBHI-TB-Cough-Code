#!/usr/bin/env python
"""Run TB/non-TB inference for saved fused or clinical feature fold models."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import infer_tb_non_tb_audio_only as audio  # noqa: E402


DEFAULT_TEMPLATE = audio.DEFAULT_TEMPLATE
DEFAULT_T1 = PROJECT_ROOT / "1.Baseline characteristics" / "T1.xlsx"
DEFAULT_T2 = PROJECT_ROOT / "1.Baseline characteristics" / "T2.xlsx"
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
DEFAULT_T3_CLINICAL = Path(
    os.environ.get(
        "TBSCREEN_CLINICAL_BASELINE",
        DEFAULT_TBSCREEN_ROOT / "baseline_characteristics_aligned_to_T1.xlsx",
    )
)

CLINICAL_VALUE_MAP = {
    "Male": -1,
    "Female": 1,
    "Yes": 1,
    "No": -1,
    "Not sure": 0,
}
CLINICAL_FEATURE_SETS = {
    "full": [
        "sex",
        "age",
        "height",
        "weight",
        "reported_cough_dur",
        "tb_prior",
        "tb_prior_Pul",
        "tb_prior_Extrapul",
        "hemoptysis",
        "heart_rate",
        "temperature",
        "weight_loss",
        "smoke_lweek",
        "fever",
        "night_sweats",
    ],
    "external": [
        "sex",
        "age",
        "reported_cough_dur",
        "tb_prior",
        "hemoptysis",
        "weight_loss",
        "smoke_lweek",
        "fever",
        "night_sweats",
    ],
}
RAW_TBSCREEN_ALIASES = {
    "ID": "subject",
    "sex": "gndr_a",
    "reported_cough_dur": "cough_drtn",
    "tb_prior": "prev_tb",
    "tb_prior_Extrapul": "extrapulmo_tb",
    "hemoptysis": "cough_bld",
    "weight_loss": "un_wght_loss",
    "smoke_lweek": "smkr_a",
    "night_sweats": "nght_swts",
    "tb_status": "class",
}
MODEL_DISPLAY = {
    "lightgbm": "LightGBM",
    "linear_svm": "SVM",
    "logistic_regression": "Logistic Regression",
    "mlp": "MLP",
}
FEATURE_DISPLAY = {
    "handcrafted_clinical": "Handcrafted + clinical",
    "wav2vec_clinical": "Wav2vec + clinical",
    "hubert_clinical": "HuBERT + clinical",
    "whisper_clinical": "Whisper + clinical",
    "wav2vec_handcrafted": "Wav2vec + handcrafted",
    "hubert_handcrafted": "HuBERT + handcrafted",
    "whisper_handcrafted": "Whisper + handcrafted",
}
EMBEDDING_BASE = {
    "wav2vec_clinical": "wav2vec",
    "hubert_clinical": "hubert",
    "whisper_clinical": "whisper",
    "wav2vec_handcrafted": "wav2vec",
    "hubert_handcrafted": "hubert",
    "whisper_handcrafted": "whisper",
}
HANDCRAFTED_FEATURE_TYPES = {
    "handcrafted_clinical",
    "wav2vec_handcrafted",
    "hubert_handcrafted",
    "whisper_handcrafted",
}
CLINICAL_FEATURE_TYPES = {
    "handcrafted_clinical",
    "wav2vec_clinical",
    "hubert_clinical",
    "whisper_clinical",
}
GROUPABLE_FEATURE_TYPES = set(FEATURE_DISPLAY)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run fused/clinical TB/non-TB inference for saved fold models."
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--model-root", type=Path)
    input_group.add_argument("--task-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--batch-run-id", default=None)
    parser.add_argument(
        "--exclude-model-root",
        type=Path,
        action="append",
        default=[],
        help="Model root to skip in --task-root mode. Can be supplied multiple times.",
    )
    parser.add_argument("--template-workbook", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--clinical-baseline", type=Path, default=DEFAULT_T1)
    parser.add_argument("--t2-clinical-baseline", type=Path, default=DEFAULT_T2)
    parser.add_argument("--t3-clinical-baseline", type=Path, default=DEFAULT_T3_CLINICAL)
    parser.add_argument("--participant-folds", type=Path, default=DEFAULT_FOLDS)
    parser.add_argument("--dream-feature-root", type=Path, default=DEFAULT_DREAM_FEATURE_ROOT)
    parser.add_argument("--tbscreen-feature-root", type=Path, default=DEFAULT_TBSCREEN_FEATURE_ROOT)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--cohorts", nargs="+", choices=audio.COHORTS, default=None)
    parser.add_argument("--clinical-feature-set", choices=tuple(CLINICAL_FEATURE_SETS), default=None)
    parser.add_argument(
        "--missing-clinical-policy",
        choices=("error", "drop"),
        default="error",
        help="How to handle rows with missing clinical values after cohort-specific joins.",
    )
    parser.add_argument("--save-event-predictions", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _read_table(path: Path) -> pd.DataFrame:
    audio.require_path(path, kind="input table")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        workbook = pd.ExcelFile(path)
        sheet_name = "T1" if "T1" in workbook.sheet_names else workbook.sheet_names[0]
        return pd.read_excel(path, sheet_name=sheet_name)
    raise ValueError(f"Unsupported table type: {path}")


def _canonicalize_raw_tbscreen_columns(table: pd.DataFrame) -> pd.DataFrame:
    renamed = table.copy()
    for target, source in RAW_TBSCREEN_ALIASES.items():
        if target not in renamed.columns and source in renamed.columns:
            renamed[target] = renamed[source]
    if "reported_cough_dur" in renamed.columns and "cough_drtn" in table.columns:
        renamed["reported_cough_dur"] = pd.to_numeric(
            table["cough_drtn"], errors="coerce"
        ) * 7
    return renamed


def _encode_clinical_column(series: pd.Series) -> pd.Series:
    mapped = series.map(CLINICAL_VALUE_MAP)
    values = mapped.where(mapped.notna(), series)
    numeric = pd.to_numeric(values, errors="coerce")
    binary_mask = numeric.isin([0, 1])
    if binary_mask.all() and not numeric.isna().any():
        numeric = numeric.replace({0: -1, 1: 1})
    return numeric


def read_clinical_features(
    path: Path,
    feature_set: str,
    *,
    allow_unknown_for: Sequence[str] = (),
    required_ids: Sequence[str] | None = None,
    allow_missing: bool = False,
) -> pd.DataFrame:
    if feature_set not in CLINICAL_FEATURE_SETS:
        raise ValueError(f"Unsupported clinical feature set: {feature_set}")
    table = _canonicalize_raw_tbscreen_columns(_read_table(path))
    required = ["ID", *CLINICAL_FEATURE_SETS[feature_set]]
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ValueError(f"Clinical table is missing columns: {missing}")
    if required_ids is not None:
        wanted = {str(value) for value in required_ids}
        table = table.loc[table["ID"].astype(str).isin(wanted)].copy()
    if table["ID"].duplicated().any():
        duplicated = table.loc[table["ID"].duplicated(), "ID"].head(10).tolist()
        raise ValueError(f"Clinical table has duplicated IDs: {duplicated}")

    output = pd.DataFrame({"ID": table["ID"].astype(str)})
    for column in CLINICAL_FEATURE_SETS[feature_set]:
        numeric = _encode_clinical_column(table[column])
        if column in allow_unknown_for:
            numeric = numeric.fillna(0)
        finite_values = numeric.dropna().to_numpy(dtype=float)
        if (not allow_missing and numeric.isna().any()) or not np.isfinite(finite_values).all():
            raise ValueError(f"Clinical column {column} has missing or non-numeric values")
        output[f"clinical__{column}"] = numeric.astype(float)
    return output


def _clinical_status_table(
    path: Path,
    *,
    required_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    table = _canonicalize_raw_tbscreen_columns(_read_table(path))
    if "ID" not in table.columns:
        raise ValueError(f"Clinical table is missing ID: {path}")
    if required_ids is not None:
        wanted = {str(value) for value in required_ids}
        table = table.loc[table["ID"].astype(str).isin(wanted)].copy()
    if table["ID"].duplicated().any():
        duplicated = table.loc[table["ID"].duplicated(), "ID"].head(10).tolist()
        raise ValueError(f"Clinical table has duplicated IDs: {duplicated}")
    output = pd.DataFrame({"ID": table["ID"].astype(str)})
    if "tb_status" in table.columns:
        output["tb_status"] = pd.to_numeric(table["tb_status"], errors="coerce")
    return output


def cohort_scope_for_setting(setting_root: Path) -> tuple[str, ...]:
    name = setting_root.name
    if name.endswith("_clinical_full"):
        return ("T1", "T2")
    return ("T1", "T2", "T3")


def clinical_feature_set_for_setting(setting_root: Path) -> str | None:
    name = setting_root.name
    if name.endswith("_clinical_full"):
        return "full"
    if name.endswith("_clinical_external"):
        return "external"
    return None


def clinical_baseline_path_for_cohort(
    cohort: str,
    *,
    clinical_baseline: Path,
    t2_clinical_baseline: Path,
    t3_clinical_baseline: Path,
) -> Path:
    if cohort == "T1":
        return clinical_baseline
    if cohort == "T2":
        return t2_clinical_baseline
    if cohort == "T3":
        return t3_clinical_baseline
    raise ValueError(f"Unsupported cohort: {cohort}")


def apply_missing_clinical_policy(
    target: pd.DataFrame,
    *,
    clinical_columns: Sequence[str],
    cohort: str,
    cough_mode: str,
    policy: str,
    missing_rows: list[dict[str, object]],
) -> pd.DataFrame:
    if not clinical_columns:
        raise ValueError("No clinical columns found after clinical merge")
    missing_mask = target.loc[:, list(clinical_columns)].isna().any(axis=1)
    if not missing_mask.any():
        return target
    missing_ids = target.loc[missing_mask, "ID"].astype(str).drop_duplicates().tolist()
    if policy == "error":
        raise ValueError(f"{cohort} rows missing clinical features: {missing_ids[:10]}")
    if policy != "drop":
        raise ValueError(f"Unsupported missing clinical policy: {policy}")
    for participant_id in missing_ids:
        missing_rows.append(
            {
                "cohort": cohort,
                "cough_mode": cough_mode,
                "ID": participant_id,
                "issue": "missing_clinical_features_dropped",
            }
        )
    return target.loc[~missing_mask].reset_index(drop=True)


def is_complete_model_root(model_root: Path) -> bool:
    return all(
        (model_root / f"outer_fold_{fold}" / "model.joblib").is_file()
        and (model_root / f"outer_fold_{fold}" / "metadata.json").is_file()
        for fold in audio.FOLDS
    )


def discover_model_roots(
    task_root: Path,
    *,
    exclude_model_roots: Sequence[Path] | None = None,
) -> list[Path]:
    task_root = task_root.expanduser().resolve()
    audio.require_path(task_root, kind="task root")
    excluded = {path.expanduser().resolve() for path in (exclude_model_roots or [])}
    discovered = []
    for feature_root in sorted(path for path in task_root.iterdir() if path.is_dir()):
        if feature_root.name in {"inference"} or feature_root.name.startswith("rep_"):
            continue
        if feature_root.name.lower() not in FEATURE_DISPLAY:
            continue
        for model_root in sorted(path for path in feature_root.iterdir() if path.is_dir()):
            resolved = model_root.resolve()
            if resolved in excluded:
                continue
            if is_complete_model_root(resolved):
                discovered.append(resolved)
    return discovered


def is_replicate_task_root(task_root: Path) -> bool:
    task_root = task_root.expanduser().resolve()
    return all((task_root / f"rep_{rep:02d}").is_dir() for rep in audio.REPLICATES)


def discover_replicate_model_groups(
    task_root: Path,
    *,
    exclude_model_roots: Sequence[Path] | None = None,
) -> list[list[Path]]:
    task_root = task_root.expanduser().resolve()
    audio.require_path(task_root, kind="task root")
    excluded = {path.expanduser().resolve() for path in (exclude_model_roots or [])}
    rep_dirs = [task_root / f"rep_{rep:02d}" for rep in audio.REPLICATES]
    missing = [path for path in rep_dirs if not path.is_dir()]
    if missing:
        raise FileNotFoundError(
            "Missing replicate directories: " + ", ".join(str(path) for path in missing)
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

    groups = []
    for feature_type, model_name in sorted(keys):
        model_roots = [
            (task_root / f"rep_{rep:02d}" / feature_type / model_name).resolve()
            for rep in audio.REPLICATES
        ]
        virtual_root = (task_root / feature_type / model_name).resolve()
        if virtual_root in excluded or any(path in excluded for path in model_roots):
            continue
        if all(is_complete_model_root(path) for path in model_roots):
            groups.append(model_roots)
    return groups


def replicate_virtual_model_root(model_roots: Sequence[Path]) -> Path:
    if not model_roots:
        raise ValueError("No replicate model roots supplied")
    first = resolve_fused_model_spec(model_roots[0])
    if first.rep_name is None:
        raise ValueError(f"Model root is not under a replicate directory: {first.model_root}")
    for model_root in model_roots:
        spec = resolve_fused_model_spec(model_root)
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


def _replicate_number(spec: audio.ModelSpec) -> int:
    if spec.rep_name is None:
        raise ValueError(f"Missing replicate name for {spec.model_root}")
    try:
        return int(spec.rep_name.removeprefix("rep_"))
    except ValueError as exc:
        raise ValueError(f"Invalid replicate name: {spec.rep_name}") from exc


def _logical_replicate_spec(model_roots: Sequence[Path]) -> audio.ModelSpec:
    virtual_root = replicate_virtual_model_root(model_roots)
    first = resolve_fused_model_spec(model_roots[0])
    return audio.ModelSpec(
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


def resolve_fused_model_spec(model_root: Path) -> audio.ModelSpec:
    model_root = model_root.expanduser().resolve()
    audio.require_path(model_root, kind="model root")
    model_name = model_root.name
    feature_type = model_root.parent.name.lower()
    if feature_type not in FEATURE_DISPLAY:
        raise ValueError(f"Unsupported fused feature type from model path: {feature_type}")
    if model_name not in MODEL_DISPLAY:
        raise ValueError(f"Unsupported model name from model path: {model_name}")
    if model_root.parent.parent.name.startswith("rep_"):
        rep_name = model_root.parent.parent.name
        task_name = model_root.parent.parent.parent.name
        setting_root = model_root.parent.parent.parent.parent
    else:
        rep_name = None
        task_name = model_root.parent.parent.name
        setting_root = model_root.parent.parent.parent
    return audio.ModelSpec(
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


def _event_stem(table: pd.DataFrame) -> pd.Series:
    if "event_stem" in table.columns:
        return table["event_stem"].astype(str)
    return table["filename"].astype(str).map(lambda value: Path(value).stem)


def _handcrafted_columns(table: pd.DataFrame) -> list[str]:
    return [column for column in table.columns if column not in audio.METADATA_COLUMNS]


def _merge_handcrafted(
    base: pd.DataFrame,
    handcrafted: pd.DataFrame,
) -> pd.DataFrame:
    for table_name, table in [("base", base), ("handcrafted", handcrafted)]:
        for column in ["ID", "filename"]:
            if column not in table.columns:
                raise ValueError(f"{table_name} feature table is missing {column}")
    left = base.copy()
    right = handcrafted.copy()
    left["event_stem"] = _event_stem(left)
    right["event_stem"] = _event_stem(right)
    key_columns = ["ID", "event_stem"]
    feature_columns = _handcrafted_columns(right)
    merged = left.merge(
        right[[*key_columns, *feature_columns]],
        on=key_columns,
        how="left",
        validate="one_to_one",
    )
    missing = merged[feature_columns].isna().any(axis=1)
    if missing.any():
        examples = merged.loc[missing, key_columns].head(10).to_dict(orient="records")
        raise ValueError(f"Missing handcrafted rows for fused features: {examples}")
    return merged


def feature_table_for_type(
    feature_root: Path,
    *,
    feature_type: str,
    cough_mode: str,
) -> pd.DataFrame:
    if feature_type == "handcrafted_clinical":
        table = audio.read_feature_table(
            audio.feature_table_path(feature_root, "handcrafted", cough_mode)
        )
    elif feature_type in EMBEDDING_BASE:
        embedding = audio.read_feature_table(
            audio.feature_table_path(feature_root, EMBEDDING_BASE[feature_type], cough_mode)
        )
        if feature_type in HANDCRAFTED_FEATURE_TYPES:
            handcrafted = audio.read_feature_table(
                audio.feature_table_path(feature_root, "handcrafted", cough_mode)
            )
            table = _merge_handcrafted(embedding, handcrafted)
        else:
            table = embedding
    else:
        raise ValueError(f"Unsupported feature type: {feature_type}")

    return table


def _load_embedding_vectors(
    batch: pd.DataFrame,
    *,
    feature_root: Path,
) -> np.ndarray:
    if "embedding_path" not in batch.columns:
        raise ValueError("Feature table is missing embedding_path")
    vectors = []
    for value in batch["embedding_path"]:
        path = audio._resolve_embedding_path(value, feature_root=feature_root)
        if not path.is_file():
            raise FileNotFoundError(f"Embedding file not found: {path}")
        vector = np.asarray(np.load(path), dtype=float)
        if vector.ndim != 1:
            raise ValueError(f"Embedding vector must be one-dimensional: {path}")
        vectors.append(vector)
    return np.vstack(vectors)


def _is_generic_feature_names(feature_names: Sequence[str]) -> bool:
    return all(name == f"Column_{index}" for index, name in enumerate(feature_names))


def build_fused_feature_matrix(
    batch: pd.DataFrame,
    *,
    feature_type: str,
    feature_names: Sequence[str],
    feature_root: Path,
) -> np.ndarray:
    feature_names = tuple(str(name) for name in feature_names)
    if _is_generic_feature_names(feature_names):
        matrix_parts = []
        if feature_type in EMBEDDING_BASE:
            matrix_parts.append(_load_embedding_vectors(batch, feature_root=feature_root))
        selected_columns = _handcrafted_columns(batch)
        if selected_columns:
            matrix_parts.append(
                batch.loc[:, selected_columns].apply(
                    pd.to_numeric, errors="coerce"
                ).to_numpy(dtype=float)
            )
        if not matrix_parts:
            raise ValueError(f"No feature columns resolved for {feature_type}")
        matrix = np.hstack(matrix_parts)
        if matrix.shape[1] != len(feature_names):
            raise ValueError(
                "Generic feature count does not match fused matrix columns: "
                f"{matrix.shape[1]} != {len(feature_names)}"
            )
        if not np.isfinite(matrix).all():
            raise ValueError("Feature matrix contains non-finite values")
        return matrix

    embedding_names = [name for name in feature_names if name.startswith("embedding_")]
    matrix_parts = []
    if embedding_names:
        embedding_matrix = _load_embedding_vectors(batch, feature_root=feature_root)
        if embedding_matrix.shape[1] != len(embedding_names):
            raise ValueError(
                "Embedding feature count mismatch: "
                f"{embedding_matrix.shape[1]} != {len(embedding_names)}"
            )
        matrix_parts.append(embedding_matrix)

    table_feature_names = [name for name in feature_names if not name.startswith("embedding_")]
    if table_feature_names:
        missing = [name for name in table_feature_names if name not in batch.columns]
        if missing:
            raise ValueError(f"Feature table is missing columns: {missing[:10]}")
        table_matrix = batch.loc[:, table_feature_names].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=float)
        matrix_parts.append(table_matrix)

    if not matrix_parts:
        raise ValueError(f"No feature columns resolved for {feature_type}")
    matrix = np.hstack(matrix_parts)
    if matrix.shape[1] != len(feature_names):
        raise ValueError(f"Feature matrix shape mismatch: {matrix.shape} != (*, {len(feature_names)})")
    if not np.isfinite(matrix).all():
        raise ValueError("Feature matrix contains non-finite values")
    return matrix


def prepare_fused_target(
    *,
    spec: audio.ModelSpec,
    cohort: str,
    cough_mode: str,
    clinical_path: Path,
    clinical_feature_set: str | None,
    feature_root: Path,
    t1_status: pd.DataFrame,
    folds: pd.DataFrame,
    missing_clinical_policy: str,
    missing_rows: list[dict[str, object]],
    clinical_paths: dict[str, str],
) -> pd.DataFrame:
    target_missing_rows: list[dict[str, object]] = []
    target_clinical_paths: dict[str, str] = {}
    feature_table = feature_table_for_type(
        feature_root,
        feature_type=spec.feature_type,
        cough_mode=cough_mode,
    )
    required_ids = feature_table["ID"].astype(str).unique().tolist()
    status_table = (
        t1_status
        if cohort == "T1"
        else _clinical_status_table(clinical_path, required_ids=required_ids)
    )
    target = audio.prepare_target_table(
        feature_table,
        cohort=cohort,
        cough_mode=cough_mode,
        t1=status_table,
        folds=folds,
        missing_rows=target_missing_rows,
    )
    if spec.feature_type in CLINICAL_FEATURE_TYPES:
        clinical = read_clinical_features(
            clinical_path,
            str(clinical_feature_set),
            required_ids=target["ID"].astype(str).unique().tolist(),
            allow_missing=missing_clinical_policy == "drop",
        )
        target_clinical_paths[cohort] = str(clinical_path)
        target = target.merge(clinical, on="ID", how="left", validate="many_to_one")
        clinical_columns = [
            column for column in target.columns if column.startswith("clinical__")
        ]
        target = apply_missing_clinical_policy(
            target,
            clinical_columns=clinical_columns,
            cohort=cohort,
            cough_mode=cough_mode,
            policy=missing_clinical_policy,
            missing_rows=target_missing_rows,
        )

    missing_rows.extend(dict(row) for row in target_missing_rows)
    clinical_paths.update(target_clinical_paths)
    return target


def _matrix_feature_signature(
    target: pd.DataFrame,
    *,
    feature_type: str,
    feature_names: Sequence[str],
) -> tuple[str, ...]:
    feature_names = tuple(str(name) for name in feature_names)
    if not _is_generic_feature_names(feature_names):
        return feature_names

    selected_columns = _handcrafted_columns(target)
    if feature_type in EMBEDDING_BASE:
        n_embedding = len(feature_names) - len(selected_columns)
        if n_embedding < 0:
            return feature_names
        return (
            *(f"embedding_{index}" for index in range(n_embedding)),
            *selected_columns,
        )
    return tuple(selected_columns)


def predict_all_folds(
    target: pd.DataFrame,
    *,
    artifacts,
    feature_type: str,
    feature_root: Path,
    batch_size: int,
) -> dict[int, np.ndarray]:
    predictions = {fold: np.empty(len(target), dtype=float) for fold in audio.FOLDS}
    feature_names = artifacts[0].feature_names

    for start in range(0, len(target), batch_size):
        stop = min(start + batch_size, len(target))
        batch = target.iloc[start:stop]
        X = build_fused_feature_matrix(
            batch,
            feature_type=feature_type,
            feature_names=feature_names,
            feature_root=feature_root,
        )
        for fold in audio.FOLDS:
            artifact = artifacts[fold]
            X_fold = artifact.scaler.transform(X) if artifact.scaler is not None else X
            predictions[fold][start:stop] = audio.predict_model_probability(
                artifact.model,
                X_fold,
            )
    return predictions


def predict_model_groups_all_folds(
    target: pd.DataFrame,
    *,
    artifact_groups: Mapping[str, Mapping[int, audio.FoldArtifact]],
    feature_type: str,
    feature_root: Path,
    batch_size: int,
) -> dict[str, dict[int, np.ndarray]]:
    if not artifact_groups:
        raise ValueError("No artifact groups supplied for prediction")
    predictions = {
        group_name: {fold: np.empty(len(target), dtype=float) for fold in audio.FOLDS}
        for group_name in artifact_groups
    }
    reference_artifacts = next(iter(artifact_groups.values()))
    reference_feature_names = reference_artifacts[0].feature_names
    reference_signature = _matrix_feature_signature(
        target,
        feature_type=feature_type,
        feature_names=reference_feature_names,
    )
    for group_name, artifacts in artifact_groups.items():
        if set(artifacts) != set(audio.FOLDS):
            raise ValueError(f"{group_name} does not contain all outer folds")
        feature_names = artifacts[0].feature_names
        signature = _matrix_feature_signature(
            target,
            feature_type=feature_type,
            feature_names=feature_names,
        )
        if signature != reference_signature:
            raise ValueError(f"{group_name} feature order differs from grouped reference")

    for start in range(0, len(target), batch_size):
        stop = min(start + batch_size, len(target))
        batch = target.iloc[start:stop]
        X = build_fused_feature_matrix(
            batch,
            feature_type=feature_type,
            feature_names=reference_feature_names,
            feature_root=feature_root,
        )
        for group_name, artifacts in artifact_groups.items():
            for fold in audio.FOLDS:
                artifact = artifacts[fold]
                X_fold = artifact.scaler.transform(X) if artifact.scaler is not None else X
                predictions[group_name][fold][start:stop] = audio.predict_model_probability(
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
    artifacts_by_rep: Mapping[int, Mapping[int, audio.FoldArtifact]],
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
    artifact_groups: Mapping[str, Mapping[int, Mapping[int, audio.FoldArtifact]]],
    feature_type: str,
    feature_root: Path,
    batch_size: int,
) -> dict[str, dict[int, dict[int, np.ndarray]]]:
    if not artifact_groups:
        raise ValueError("No replicate artifact groups supplied for prediction")
    predictions = {
        group_name: {
            rep_number: {fold: np.empty(len(target), dtype=float) for fold in audio.FOLDS}
            for rep_number in artifacts_by_rep
        }
        for group_name, artifacts_by_rep in artifact_groups.items()
    }
    first_group = next(iter(artifact_groups.values()))
    first_rep = next(iter(first_group.values()))
    reference_feature_names = first_rep[0].feature_names
    reference_signature = _matrix_feature_signature(
        target,
        feature_type=feature_type,
        feature_names=reference_feature_names,
    )
    for group_name, artifacts_by_rep in artifact_groups.items():
        for rep_number, artifacts in artifacts_by_rep.items():
            if set(artifacts) != set(audio.FOLDS):
                raise ValueError(f"{group_name} rep {rep_number} does not contain all outer folds")
            feature_names = artifacts[0].feature_names
            signature = _matrix_feature_signature(
                target,
                feature_type=feature_type,
                feature_names=feature_names,
            )
            if signature != reference_signature:
                raise ValueError(
                    f"{group_name} rep {rep_number} feature order differs from grouped reference"
                )

    for start in range(0, len(target), batch_size):
        stop = min(start + batch_size, len(target))
        batch = target.iloc[start:stop]
        X = build_fused_feature_matrix(
            batch,
            feature_type=feature_type,
            feature_names=reference_feature_names,
            feature_root=feature_root,
        )
        for group_name, artifacts_by_rep in artifact_groups.items():
            for rep_number, artifacts in artifacts_by_rep.items():
                for fold in audio.FOLDS:
                    artifact = artifacts[fold]
                    X_fold = artifact.scaler.transform(X) if artifact.scaler is not None else X
                    predictions[group_name][rep_number][fold][start:stop] = (
                        audio.predict_model_probability(artifact.model, X_fold)
                    )

    for group_name, predictions_by_rep in predictions.items():
        for rep_number, fold_predictions in predictions_by_rep.items():
            for fold, values in fold_predictions.items():
                if not np.isfinite(values).all():
                    raise ValueError(
                        f"{group_name} rep {rep_number} fold {fold} produced non-finite probabilities"
                    )
    return predictions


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
    for fold in audio.FOLDS:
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

    fold_table, final_table = audio.build_prediction_tables(
        target,
        averaged_fold_predictions,
        task_name=task_name,
        feature_type=feature_type,
        model_name=model_name,
        cohort=cohort,
        cough_mode=cough_mode,
        selected_inner_val_folds={fold: -1 for fold in audio.FOLDS},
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


def _default_output_dir(model_root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return model_root / "inference" / f"fused_features_{stamp}"


def run_inference(args: argparse.Namespace) -> dict[str, Path]:
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    model_root = args.model_root.expanduser().resolve()
    spec = resolve_fused_model_spec(model_root)
    output_dir = args.output_dir or _default_output_dir(model_root)
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {output_dir}")

    clinical_feature_set = args.clinical_feature_set or clinical_feature_set_for_setting(
        spec.setting_root
    )
    if spec.feature_type in CLINICAL_FEATURE_TYPES and clinical_feature_set is None:
        raise ValueError("--clinical-feature-set is required for clinical feature models")
    cohorts = tuple(args.cohorts) if args.cohorts else cohort_scope_for_setting(spec.setting_root)
    t1_status, folds = audio.load_t1_ids_and_folds(args.clinical_baseline, args.participant_folds)
    artifacts = audio.load_artifacts(model_root)
    selected_inner_val_folds = {
        fold: artifact.selected_inner_val_fold for fold, artifact in artifacts.items()
    }

    missing_rows: list[dict[str, object]] = []
    fold_prediction_tables = []
    final_prediction_tables = []
    input_paths: dict[str, str] = {}
    clinical_paths: dict[str, str] = {}
    imputed_unknown_columns: dict[str, list[str]] = {}

    for cohort in cohorts:
        for cough_mode in audio.COUGH_MODES:
            clinical_path = clinical_baseline_path_for_cohort(
                cohort,
                clinical_baseline=args.clinical_baseline,
                t2_clinical_baseline=args.t2_clinical_baseline,
                t3_clinical_baseline=args.t3_clinical_baseline,
            )
            feature_root = (
                args.tbscreen_feature_root if cohort == "T3" else args.dream_feature_root
            )
            input_paths[f"{cohort}_{cough_mode}"] = str(feature_root)
            target = prepare_fused_target(
                spec=spec,
                cohort=cohort,
                cough_mode=cough_mode,
                clinical_path=clinical_path,
                clinical_feature_set=clinical_feature_set,
                feature_root=feature_root,
                t1_status=t1_status,
                folds=folds,
                missing_clinical_policy=args.missing_clinical_policy,
                missing_rows=missing_rows,
                clinical_paths=clinical_paths,
            )

            predictions = predict_all_folds(
                target,
                artifacts=artifacts,
                feature_type=spec.feature_type,
                feature_root=feature_root,
                batch_size=args.batch_size,
            )
            fold_table, final_table = audio.build_prediction_tables(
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
    fold_metrics = audio.compute_fold_metrics(fold_predictions)
    combined_metrics = audio.compute_combined_metrics(final_predictions)
    run_config = {
        "model_root": str(model_root),
        "setting_root": str(spec.setting_root),
        "setting_name": spec.setting_name,
        "task_name": spec.task_name,
        "feature_type": spec.feature_type,
        "model_name": spec.model_name,
        "cohorts": list(cohorts),
        "clinical_feature_set": clinical_feature_set,
        "clinical_baseline": str(args.clinical_baseline),
        "t2_clinical_baseline": str(args.t2_clinical_baseline),
        "t3_clinical_baseline": str(args.t3_clinical_baseline),
        "clinical_paths": clinical_paths,
        "missing_clinical_policy": args.missing_clinical_policy,
        "t3_unknown_imputation": imputed_unknown_columns,
        "participant_folds": str(args.participant_folds),
        "dream_feature_root": str(args.dream_feature_root),
        "tbscreen_feature_root": str(args.tbscreen_feature_root),
        "feature_tables": input_paths,
        "batch_size": int(args.batch_size),
        "save_event_predictions": bool(args.save_event_predictions),
        "n_fold_prediction_rows": int(len(fold_predictions)),
        "n_final_prediction_rows": int(len(final_predictions)),
        "final_counts": audio.build_final_counts(final_predictions),
    }
    return audio.write_outputs(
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


def run_replicate_inference(
    args: argparse.Namespace,
    *,
    model_roots: Sequence[Path],
    output_dir: Path,
) -> dict[str, Path]:
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    model_roots = [path.expanduser().resolve() for path in model_roots]
    spec = _logical_replicate_spec(model_roots)
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {output_dir}")

    rep_specs = [resolve_fused_model_spec(model_root) for model_root in model_roots]
    rep_numbers = [_replicate_number(rep_spec) for rep_spec in rep_specs]
    if sorted(rep_numbers) != list(audio.REPLICATES):
        raise ValueError(f"Expected replicate numbers {list(audio.REPLICATES)}, got {sorted(rep_numbers)}")

    clinical_feature_set = args.clinical_feature_set or clinical_feature_set_for_setting(
        spec.setting_root
    )
    if spec.feature_type in CLINICAL_FEATURE_TYPES and clinical_feature_set is None:
        raise ValueError("--clinical-feature-set is required for clinical feature models")
    cohorts = tuple(args.cohorts) if args.cohorts else cohort_scope_for_setting(spec.setting_root)
    t1_status, folds = audio.load_t1_ids_and_folds(args.clinical_baseline, args.participant_folds)
    artifacts_by_rep = {
        rep_number: audio.load_artifacts(rep_spec.model_root)
        for rep_number, rep_spec in zip(rep_numbers, rep_specs)
    }

    missing_rows: list[dict[str, object]] = []
    fold_prediction_tables = []
    final_prediction_tables = []
    input_paths: dict[str, str] = {}
    clinical_paths: dict[str, str] = {}

    for cohort in cohorts:
        for cough_mode in audio.COUGH_MODES:
            clinical_path = clinical_baseline_path_for_cohort(
                cohort,
                clinical_baseline=args.clinical_baseline,
                t2_clinical_baseline=args.t2_clinical_baseline,
                t3_clinical_baseline=args.t3_clinical_baseline,
            )
            feature_root = (
                args.tbscreen_feature_root if cohort == "T3" else args.dream_feature_root
            )
            input_paths[f"{cohort}_{cough_mode}"] = str(feature_root)
            target = prepare_fused_target(
                spec=spec,
                cohort=cohort,
                cough_mode=cough_mode,
                clinical_path=clinical_path,
                clinical_feature_set=clinical_feature_set,
                feature_root=feature_root,
                t1_status=t1_status,
                folds=folds,
                missing_clinical_policy=args.missing_clinical_policy,
                missing_rows=missing_rows,
                clinical_paths=clinical_paths,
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
    fold_metrics = audio.compute_fold_metrics(fold_predictions)
    combined_metrics = audio.compute_combined_metrics(final_predictions)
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
        "cohorts": list(cohorts),
        "clinical_feature_set": clinical_feature_set,
        "clinical_baseline": str(args.clinical_baseline),
        "t2_clinical_baseline": str(args.t2_clinical_baseline),
        "t3_clinical_baseline": str(args.t3_clinical_baseline),
        "clinical_paths": clinical_paths,
        "missing_clinical_policy": args.missing_clinical_policy,
        "participant_folds": str(args.participant_folds),
        "dream_feature_root": str(args.dream_feature_root),
        "tbscreen_feature_root": str(args.tbscreen_feature_root),
        "feature_tables": input_paths,
        "batch_size": int(args.batch_size),
        "save_event_predictions": bool(args.save_event_predictions),
        "n_fold_prediction_rows": int(len(fold_predictions)),
        "n_final_prediction_rows": int(len(final_predictions)),
        "final_counts": audio.build_final_counts(final_predictions),
    }
    return audio.write_outputs(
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

    model_roots = [path.expanduser().resolve() for path in model_roots]
    specs = {model_root: resolve_fused_model_spec(model_root) for model_root in model_roots}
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

    reference_spec = next(iter(specs.values()))
    clinical_feature_set = args.clinical_feature_set or clinical_feature_set_for_setting(
        reference_spec.setting_root
    )
    if feature_type in CLINICAL_FEATURE_TYPES and clinical_feature_set is None:
        raise ValueError("--clinical-feature-set is required for clinical feature models")
    cohorts = tuple(args.cohorts) if args.cohorts else cohort_scope_for_setting(
        reference_spec.setting_root
    )
    t1_status, folds = audio.load_t1_ids_and_folds(args.clinical_baseline, args.participant_folds)
    artifacts_by_model = {
        model_root: audio.load_artifacts(model_root)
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
    clinical_paths: dict[str, str] = {}

    for cohort in cohorts:
        for cough_mode in audio.COUGH_MODES:
            clinical_path = clinical_baseline_path_for_cohort(
                cohort,
                clinical_baseline=args.clinical_baseline,
                t2_clinical_baseline=args.t2_clinical_baseline,
                t3_clinical_baseline=args.t3_clinical_baseline,
            )
            feature_root = (
                args.tbscreen_feature_root if cohort == "T3" else args.dream_feature_root
            )
            input_paths[f"{cohort}_{cough_mode}"] = str(feature_root)
            target_missing_rows: list[dict[str, object]] = []
            target = prepare_fused_target(
                spec=reference_spec,
                cohort=cohort,
                cough_mode=cough_mode,
                clinical_path=clinical_path,
                clinical_feature_set=clinical_feature_set,
                feature_root=feature_root,
                t1_status=t1_status,
                folds=folds,
                missing_clinical_policy=args.missing_clinical_policy,
                missing_rows=target_missing_rows,
                clinical_paths=clinical_paths,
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
                fold_table, final_table = audio.build_prediction_tables(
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
        fold_metrics = audio.compute_fold_metrics(fold_predictions)
        combined_metrics = audio.compute_combined_metrics(final_predictions)
        run_config = {
            "model_root": str(model_root),
            "setting_root": str(spec.setting_root),
            "setting_name": spec.setting_name,
            "task_name": spec.task_name,
            "feature_type": spec.feature_type,
            "model_name": spec.model_name,
            "cohorts": list(cohorts),
            "clinical_feature_set": clinical_feature_set,
            "clinical_baseline": str(args.clinical_baseline),
            "t2_clinical_baseline": str(args.t2_clinical_baseline),
            "t3_clinical_baseline": str(args.t3_clinical_baseline),
            "clinical_paths": clinical_paths,
            "missing_clinical_policy": args.missing_clinical_policy,
            "participant_folds": str(args.participant_folds),
            "dream_feature_root": str(args.dream_feature_root),
            "tbscreen_feature_root": str(args.tbscreen_feature_root),
            "feature_tables": input_paths,
            "batch_size": int(args.batch_size),
            "save_event_predictions": bool(args.save_event_predictions),
            "grouped_inference": True,
            "n_fold_prediction_rows": int(len(fold_predictions)),
            "n_final_prediction_rows": int(len(final_predictions)),
            "final_counts": audio.build_final_counts(final_predictions),
        }
        outputs[model_root] = audio.write_outputs(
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

    reference_spec = next(iter(logical_specs.values()))
    clinical_feature_set = args.clinical_feature_set or clinical_feature_set_for_setting(
        reference_spec.setting_root
    )
    if feature_type in CLINICAL_FEATURE_TYPES and clinical_feature_set is None:
        raise ValueError("--clinical-feature-set is required for clinical feature models")
    cohorts = tuple(args.cohorts) if args.cohorts else cohort_scope_for_setting(
        reference_spec.setting_root
    )
    t1_status, folds = audio.load_t1_ids_and_folds(args.clinical_baseline, args.participant_folds)
    artifacts_by_virtual_root = {}
    rep_specs_by_virtual_root = {}
    for virtual_root, model_roots in model_groups_by_virtual_root.items():
        rep_specs = [resolve_fused_model_spec(model_root) for model_root in model_roots]
        rep_numbers = [_replicate_number(rep_spec) for rep_spec in rep_specs]
        if sorted(rep_numbers) != list(audio.REPLICATES):
            raise ValueError(f"Expected replicate numbers {list(audio.REPLICATES)}, got {sorted(rep_numbers)}")
        rep_specs_by_virtual_root[virtual_root] = rep_specs
        artifacts_by_virtual_root[virtual_root] = {
            rep_number: audio.load_artifacts(rep_spec.model_root)
            for rep_number, rep_spec in zip(rep_numbers, rep_specs)
        }

    missing_rows = {virtual_root: [] for virtual_root in model_groups_by_virtual_root}
    fold_prediction_tables = {virtual_root: [] for virtual_root in model_groups_by_virtual_root}
    final_prediction_tables = {virtual_root: [] for virtual_root in model_groups_by_virtual_root}
    input_paths: dict[str, str] = {}
    clinical_paths: dict[str, str] = {}

    for cohort in cohorts:
        for cough_mode in audio.COUGH_MODES:
            clinical_path = clinical_baseline_path_for_cohort(
                cohort,
                clinical_baseline=args.clinical_baseline,
                t2_clinical_baseline=args.t2_clinical_baseline,
                t3_clinical_baseline=args.t3_clinical_baseline,
            )
            feature_root = (
                args.tbscreen_feature_root if cohort == "T3" else args.dream_feature_root
            )
            input_paths[f"{cohort}_{cough_mode}"] = str(feature_root)
            target_missing_rows: list[dict[str, object]] = []
            target = prepare_fused_target(
                spec=reference_spec,
                cohort=cohort,
                cough_mode=cough_mode,
                clinical_path=clinical_path,
                clinical_feature_set=clinical_feature_set,
                feature_root=feature_root,
                t1_status=t1_status,
                folds=folds,
                missing_clinical_policy=args.missing_clinical_policy,
                missing_rows=target_missing_rows,
                clinical_paths=clinical_paths,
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
        fold_metrics = audio.compute_fold_metrics(fold_predictions)
        combined_metrics = audio.compute_combined_metrics(final_predictions)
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
            "cohorts": list(cohorts),
            "clinical_feature_set": clinical_feature_set,
            "clinical_baseline": str(args.clinical_baseline),
            "t2_clinical_baseline": str(args.t2_clinical_baseline),
            "t3_clinical_baseline": str(args.t3_clinical_baseline),
            "clinical_paths": clinical_paths,
            "missing_clinical_policy": args.missing_clinical_policy,
            "participant_folds": str(args.participant_folds),
            "dream_feature_root": str(args.dream_feature_root),
            "tbscreen_feature_root": str(args.tbscreen_feature_root),
            "feature_tables": input_paths,
            "batch_size": int(args.batch_size),
            "save_event_predictions": bool(args.save_event_predictions),
            "grouped_replicate_inference": True,
            "n_fold_prediction_rows": int(len(fold_predictions)),
            "n_final_prediction_rows": int(len(final_predictions)),
            "final_counts": audio.build_final_counts(final_predictions),
        }
        outputs[virtual_root] = audio.write_outputs(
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


def build_replicate_batch_work_items(
    model_groups: Sequence[Sequence[Path]],
) -> list[list[list[Path]]]:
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


def _batch_summary_path(task_root: Path, batch_run_id: str) -> Path:
    return task_root / "inference" / f"fused_features_batch_{batch_run_id}" / "batch_summary.csv"


def _batch_output_dir(model_root: Path, batch_run_id: str) -> Path:
    return model_root / "inference" / f"fused_features_{batch_run_id}"


def _batch_args(base_args: argparse.Namespace, model_root: Path, output_dir: Path) -> argparse.Namespace:
    values = vars(base_args).copy()
    values["task_root"] = None
    values["model_root"] = model_root
    values["output_dir"] = output_dir
    return argparse.Namespace(**values)


def collect_fused_setting_metrics_summary_paths(setting_root: Path) -> list[Path]:
    setting_root = setting_root.expanduser().resolve()
    audio.require_path(setting_root, kind="setting root")
    paths: list[Path] = []

    latest_by_task: dict[Path, tuple[str, Path]] = {}
    for summary_path in sorted(
        setting_root.glob("*/inference/fused_features_batch_*/batch_summary.csv")
    ):
        try:
            summary = pd.read_csv(summary_path)
        except Exception:  # noqa: BLE001 - skip unreadable partial batch summaries.
            continue
        if "status" not in summary.columns or "output_dir" not in summary.columns:
            continue
        if summary.empty or not summary["status"].eq("complete").all():
            continue
        task_root = summary_path.parents[2]
        batch_id = summary_path.parent.name.removeprefix("fused_features_batch_")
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


def should_aggregate_setting_metrics(args: argparse.Namespace) -> bool:
    return args.cohorts is None and not args.exclude_model_root


def run_batch_inference(args: argparse.Namespace) -> Path:
    task_root = args.task_root.expanduser().resolve()
    if args.output_dir is not None:
        raise ValueError("--output-dir is only supported for single-model mode")
    batch_run_id = args.batch_run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = _batch_summary_path(task_root, batch_run_id)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    if is_replicate_task_root(task_root):
        model_groups = discover_replicate_model_groups(
            task_root,
            exclude_model_roots=args.exclude_model_root,
        )
        if not model_groups:
            raise ValueError(f"No complete replicate model groups found under {task_root}")
        rows = []
        for index, model_roots in enumerate(model_groups, start=1):
            virtual_root = replicate_virtual_model_root(model_roots)
            rows.append(
                {
                    "index": index,
                    "n_models": len(model_groups),
                    "model_root": str(virtual_root),
                    "replicate_model_roots": ";".join(str(path) for path in model_roots),
                    "output_dir": str(_batch_output_dir(virtual_root, batch_run_id)),
                    "status": "pending",
                    "message": "",
                }
            )
        pd.DataFrame(rows).to_csv(summary_path, index=False)
        row_by_virtual_root = {Path(row["model_root"]): row for row in rows}
        output_dirs = {
            Path(row["model_root"]): Path(row["output_dir"])
            for row in rows
        }
        for work_item in build_replicate_batch_work_items(model_groups):
            virtual_roots = [
                replicate_virtual_model_root(model_group)
                for model_group in work_item
            ]
            label = (
                str(virtual_roots[0])
                if len(virtual_roots) == 1
                else f"{virtual_roots[0].parent} ({len(virtual_roots)} models)"
            )
            for virtual_root in virtual_roots:
                row_by_virtual_root[virtual_root]["status"] = "started"
                row_by_virtual_root[virtual_root]["message"] = ""
            pd.DataFrame(rows).to_csv(summary_path, index=False)
            start_index = min(
                int(row_by_virtual_root[virtual_root]["index"])
                for virtual_root in virtual_roots
            )
            end_index = max(
                int(row_by_virtual_root[virtual_root]["index"])
                for virtual_root in virtual_roots
            )
            progress = (
                f"{start_index}/{len(rows)}"
                if start_index == end_index
                else f"{start_index}-{end_index}/{len(rows)}"
            )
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
            except Exception as exc:  # noqa: BLE001 - preserve batch progress.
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
        if all(row["status"] == "complete" for row in rows) and should_aggregate_setting_metrics(args):
            source_paths = collect_fused_setting_metrics_summary_paths(task_root.parent)
            if source_paths:
                aggregate_path = audio.aggregate_metrics_summaries(
                    template_path=args.template_workbook,
                    source_paths=source_paths,
                    output_path=task_root.parent / "metrics_summary.xlsx",
                    setting_name=task_root.parent.name,
                )
                print(f"Aggregated metrics summary: {aggregate_path}", flush=True)
        return summary_path

    model_roots = discover_model_roots(
        task_root,
        exclude_model_roots=args.exclude_model_root,
    )
    if not model_roots:
        raise ValueError(f"No complete model roots found under {task_root}")
    rows = [
        {
            "index": index,
            "n_models": len(model_roots),
            "model_root": str(model_root),
            "output_dir": str(_batch_output_dir(model_root, batch_run_id)),
            "status": "pending",
            "message": "",
        }
        for index, model_root in enumerate(model_roots, start=1)
    ]
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    row_by_root = {Path(row["model_root"]): row for row in rows}
    output_dirs = {
        model_root: Path(row_by_root[model_root]["output_dir"])
        for model_root in model_roots
    }
    for work_item in build_batch_work_items(model_roots):
        label = (
            str(work_item[0])
            if len(work_item) == 1
            else f"{work_item[0].parent} ({len(work_item)} models)"
        )
        for model_root in work_item:
            row_by_root[model_root]["status"] = "started"
            row_by_root[model_root]["message"] = ""
        pd.DataFrame(rows).to_csv(summary_path, index=False)
        start_index = min(int(row_by_root[model_root]["index"]) for model_root in work_item)
        end_index = max(int(row_by_root[model_root]["index"]) for model_root in work_item)
        progress = (
            f"{start_index}/{len(rows)}"
            if start_index == end_index
            else f"{start_index}-{end_index}/{len(rows)}"
        )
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
        except Exception as exc:  # noqa: BLE001 - preserve batch progress.
            for model_root in work_item:
                row_by_root[model_root]["status"] = "failed"
                row_by_root[model_root]["message"] = f"{type(exc).__name__}: {exc}"
            print(f"[{progress}] FAILED {label}: {exc}", flush=True)
        else:
            for model_root in work_item:
                row_by_root[model_root]["status"] = "complete"
                row_by_root[model_root]["message"] = ""
            print(f"[{progress}] COMPLETE {label}", flush=True)
        pd.DataFrame(rows).to_csv(summary_path, index=False)
    if all(row["status"] == "complete" for row in rows) and should_aggregate_setting_metrics(args):
        source_paths = collect_fused_setting_metrics_summary_paths(task_root.parent)
        if source_paths:
            aggregate_path = audio.aggregate_metrics_summaries(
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
