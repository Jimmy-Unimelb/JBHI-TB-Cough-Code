#!/usr/bin/env python
"""Validate the TB/non-TB classification pipeline inputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_SPLIT_DIR = PROJECT_ROOT / "2.Participant Splitting&Resample"
DEFAULT_BASELINE_INPUT = PROJECT_ROOT / "1.Baseline characteristics" / "T1.xlsx"
DEFAULT_SOLICITED_INPUT = DEFAULT_SPLIT_DIR / "so_paired_8.xlsx"
DEFAULT_LONGITUDINAL_272_INPUT = DEFAULT_SPLIT_DIR / "lo_paired_272.xlsx"
DEFAULT_PARTICIPANT_FOLDS = DEFAULT_SPLIT_DIR / "T1_participant_folds.csv"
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
DEFAULT_FEATURE_METADATA_BY_TYPE = {
    "handcrafted": (
        PROJECT_ROOT / "features" / "Handcrafted" / "solicited_handcrafted_features.csv",
        PROJECT_ROOT
        / "features"
        / "Handcrafted"
        / "longitudinal_handcrafted_features.csv",
    ),
    "wav2vec": (
        PROJECT_ROOT / "features" / "wav2vec" / "solicited_wav2vec.xlsx",
        PROJECT_ROOT / "features" / "wav2vec" / "longitudinal_wav2vec.xlsx",
    ),
    "hubert": (
        PROJECT_ROOT / "features" / "HuBERT" / "solicited_hubert.xlsx",
        PROJECT_ROOT / "features" / "HuBERT" / "longitudinal_hubert.xlsx",
    ),
    "whisper": (
        PROJECT_ROOT / "features" / "Whisper" / "solicited_whisper.xlsx",
        PROJECT_ROOT / "features" / "Whisper" / "longitudinal_whisper.xlsx",
    ),
}
FUSED_FEATURE_BASES = {
    "wav2vec_handcrafted": "wav2vec",
    "hubert_handcrafted": "hubert",
    "whisper_handcrafted": "whisper",
}
CLINICAL_FEATURE_BASES = {
    "handcrafted_clinical": "handcrafted",
    "wav2vec_clinical": "wav2vec",
    "hubert_clinical": "hubert",
    "whisper_clinical": "whisper",
}
SUPPORTED_FEATURE_TYPES = tuple(
    [
        *DEFAULT_FEATURE_METADATA_BY_TYPE.keys(),
        *FUSED_FEATURE_BASES.keys(),
        *CLINICAL_FEATURE_BASES.keys(),
    ]
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "tb_non_tb_classification"

TASK_SOLICITED = "solicited_tb_non_tb_8"
TASK_LONGITUDINAL_8 = "longitudinal_tb_non_tb_8"
TASK_LONGITUDINAL_272 = "longitudinal_tb_non_tb_272"
TB_LABEL_NAMES = {
    0: "non-TB",
    1: "TB",
}
RESERVED_FEATURE_COLUMNS = {
    "ID",
    "filename",
    "event_stem",
    "cough_mode",
    "tb_status",
    "sound_prediction_score",
    "y_true",
    "sampling_design",
    "longitudinal_rep",
    "passive_rep",
    "fold",
    "split",
    "path",
    "label",
    "feature_source",
    "augmentation",
    "embedding_path",
}
CLINICAL_FEATURE_PREFIX = "clinical__"


def _project_relative(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _read_table(path: Path) -> pd.DataFrame:
    input_path = Path(path).expanduser()
    if not input_path.is_file():
        raise FileNotFoundError(f"Clinical baseline table not found: {input_path}")
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(input_path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(input_path)
    raise ValueError(f"Unsupported clinical baseline table type: {input_path}")


def _read_clinical_features(path: Path, feature_set: str) -> pd.DataFrame:
    if feature_set not in CLINICAL_FEATURE_SETS:
        raise ValueError(f"Unsupported clinical feature set: {feature_set}")
    clinical_columns = CLINICAL_FEATURE_SETS[feature_set]
    table = _read_table(path)
    required_columns = ["ID", *clinical_columns]
    missing_columns = [column for column in required_columns if column not in table.columns]
    if missing_columns:
        raise ValueError(
            f"Clinical baseline table is missing required columns: {missing_columns}"
        )
    clinical = table[required_columns].copy()
    missing_id = clinical["ID"].isna()
    if missing_id.any():
        raise ValueError(
            f"Clinical baseline table contains {int(missing_id.sum())} missing IDs"
        )
    duplicate_ids = clinical["ID"].duplicated(keep=False)
    if duplicate_ids.any():
        raise ValueError(
            "Clinical baseline table contains "
            f"{int(duplicate_ids.sum())} rows with duplicate IDs"
        )
    for column in clinical_columns:
        values = clinical[column]
        if values.dtype == object:
            mapped = values.map(CLINICAL_VALUE_MAP)
            unmapped = values.notna() & mapped.isna()
            if unmapped.any():
                unknown_values = sorted({str(value) for value in values.loc[unmapped]})
                raise ValueError(
                    f"Clinical column {column} contains unmapped values: "
                    f"{unknown_values}"
                )
            clinical[column] = mapped
        clinical[column] = pd.to_numeric(clinical[column], errors="coerce")
        invalid = clinical[column].isna() | ~np.isfinite(clinical[column])
        if invalid.any():
            raise ValueError(
                f"Clinical column {column} contains "
                f"{int(invalid.sum())} missing or non-finite values"
            )
    return clinical.rename(
        columns={column: f"{CLINICAL_FEATURE_PREFIX}{column}" for column in clinical_columns}
    )


def _default_longitudinal_8_path(rep: int) -> Path:
    return DEFAULT_SPLIT_DIR / f"lo_paired_8_rep{rep:02d}.xlsx"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate the TB/non-TB cough classification pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--task",
        required=True,
        choices=[TASK_SOLICITED, TASK_LONGITUDINAL_8, TASK_LONGITUDINAL_272],
        help="TB/non-TB classification task.",
    )
    parser.add_argument(
        "--feature-type",
        required=True,
        choices=SUPPORTED_FEATURE_TYPES,
        help="Feature input type.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model names to run, e.g. lr linear_svm lightgbm mlp.",
    )
    parser.add_argument(
        "--longitudinal-reps",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5],
        help="Longitudinal 8-event replicate numbers.",
    )
    parser.add_argument(
        "--solicited-input",
        type=Path,
        default=DEFAULT_SOLICITED_INPUT,
        help=f"Sampled solicited event table. Default: {_project_relative(DEFAULT_SOLICITED_INPUT)}",
    )
    parser.add_argument(
        "--longitudinal-inputs",
        nargs="*",
        type=Path,
        default=None,
        help="Sampled longitudinal 8-event tables. If omitted, project-relative rep paths are used.",
    )
    parser.add_argument(
        "--longitudinal-272-input",
        type=Path,
        default=DEFAULT_LONGITUDINAL_272_INPUT,
        help=(
            "Sampled longitudinal 272-event table. Default: "
            f"{_project_relative(DEFAULT_LONGITUDINAL_272_INPUT)}"
        ),
    )
    parser.add_argument(
        "--participant-folds",
        type=Path,
        default=DEFAULT_PARTICIPANT_FOLDS,
        help=f"Participant fold CSV. Default: {_project_relative(DEFAULT_PARTICIPANT_FOLDS)}",
    )
    parser.add_argument(
        "--clinical-baseline",
        type=Path,
        default=DEFAULT_BASELINE_INPUT,
        help=f"T1 clinical baseline table. Default: {_project_relative(DEFAULT_BASELINE_INPUT)}",
    )
    parser.add_argument(
        "--clinical-feature-set",
        choices=tuple(CLINICAL_FEATURE_SETS.keys()),
        default="full",
        help="Clinical feature set to append for *_clinical feature types.",
    )
    parser.add_argument(
        "--feature-metadata",
        nargs="*",
        type=Path,
        default=None,
        help=(
            "Feature metadata CSV/XLSX file(s). If omitted, project-relative "
            "feature-type defaults are used."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Output root. Default: {_project_relative(DEFAULT_OUTPUT_ROOT)}",
    )
    parser.add_argument(
        "--class-weighting",
        choices=["none", "balanced"],
        default="none",
        help=(
            "Training-time class imbalance handling. 'balanced' uses "
            "class_weight='balanced' for LR/SVM and n_nonTB/n_TB positive "
            "weighting for LightGBM/MLP."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print counts without training.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow existing output root/files to be overwritten.",
    )
    parser.add_argument(
        "--outer-folds",
        nargs="*",
        type=int,
        default=None,
        help="Optional subset of outer folds for leakage checks.",
    )
    return parser


def _longitudinal_8_paths(
    longitudinal_reps: Sequence[int],
    longitudinal_inputs: Sequence[Path] | None,
) -> list[Path]:
    if longitudinal_inputs:
        if len(longitudinal_inputs) != len(longitudinal_reps):
            raise ValueError(
                "--longitudinal-inputs length must match --longitudinal-reps length: "
                f"{len(longitudinal_inputs)} != {len(longitudinal_reps)}"
            )
        return list(longitudinal_inputs)
    return [_default_longitudinal_8_path(rep) for rep in longitudinal_reps]


def _feature_metadata_paths(
    feature_type: str,
    feature_metadata: Sequence[Path] | None,
) -> list[Path]:
    if feature_metadata:
        return list(feature_metadata)
    if feature_type in FUSED_FEATURE_BASES:
        base_feature_type = FUSED_FEATURE_BASES[feature_type]
        return [
            *DEFAULT_FEATURE_METADATA_BY_TYPE[base_feature_type],
            *DEFAULT_FEATURE_METADATA_BY_TYPE["handcrafted"],
        ]
    if feature_type in CLINICAL_FEATURE_BASES:
        return list(DEFAULT_FEATURE_METADATA_BY_TYPE[CLINICAL_FEATURE_BASES[feature_type]])
    return list(DEFAULT_FEATURE_METADATA_BY_TYPE[feature_type])


def _normalize_model_name(model_name: str) -> str:
    normalized = model_name.lower()
    aliases = {
        "lr": "logistic_regression",
        "logistic_regression": "logistic_regression",
        "svm": "linear_svm",
        "linear_svm": "linear_svm",
        "lgbm": "lightgbm",
        "lightgbm": "lightgbm",
        "mlp": "mlp",
    }
    if normalized not in aliases:
        raise ValueError(f"Unsupported model: {model_name}")
    return aliases[normalized]


def _normalize_model_names(model_names: Sequence[str]) -> tuple[str, ...]:
    normalized_names = tuple(_normalize_model_name(model_name) for model_name in model_names)
    duplicate_names = sorted(
        {
            model_name
            for model_name in normalized_names
            if normalized_names.count(model_name) > 1
        }
    )
    if duplicate_names:
        raise ValueError(
            "Duplicate model aliases normalize to the same model: "
            f"{', '.join(duplicate_names)}"
        )
    return normalized_names


def _build_manifest(args: argparse.Namespace) -> pd.DataFrame:
    from src.datasets.tb_classification_dataset import build_tb_non_tb_manifest

    if args.task == TASK_SOLICITED:
        return build_tb_non_tb_manifest(
            args.solicited_input,
            cough_mode="solicited",
            sampling_design="solicited_8",
            longitudinal_rep=0,
        )
    if args.task == TASK_LONGITUDINAL_272:
        return build_tb_non_tb_manifest(
            args.longitudinal_272_input,
            cough_mode="longitudinal",
            sampling_design="longitudinal_272",
            longitudinal_rep=0,
        )

    manifests = []
    for rep, input_path in zip(
        args.longitudinal_reps,
        _longitudinal_8_paths(args.longitudinal_reps, args.longitudinal_inputs),
    ):
        manifests.append(
            build_tb_non_tb_manifest(
                input_path,
                cough_mode="longitudinal",
                sampling_design="longitudinal_8",
                longitudinal_rep=rep,
            )
        )
    return pd.concat(manifests, ignore_index=True)


def _align_manifest_to_features(
    manifest: pd.DataFrame,
    feature_metadata: pd.DataFrame,
) -> pd.DataFrame:
    from src.datasets.classification_dataset import align_manifest_to_features

    aligned = align_manifest_to_features(manifest, feature_metadata)
    for column in ["sampling_design", "longitudinal_rep"]:
        aligned[column] = manifest[column].reset_index(drop=True)
    return aligned


def _embedding_dimension_from_first_path(aligned: pd.DataFrame) -> int:
    if "embedding_path" not in aligned.columns:
        return 0
    first_path = aligned["embedding_path"].dropna().iloc[0]
    embedding_path = Path(first_path).expanduser()
    if not embedding_path.is_absolute():
        embedding_path = PROJECT_ROOT / embedding_path
    vector = np.load(embedding_path)
    if vector.ndim != 1:
        raise ValueError(f"Embedding vector must be one-dimensional: {embedding_path}")
    return int(vector.shape[0])


def _feature_dimension(aligned: pd.DataFrame, feature_type: str) -> int:
    explicit_feature_columns = [
        column for column in aligned.columns if column not in RESERVED_FEATURE_COLUMNS
    ]
    clinical_columns = [
        column
        for column in explicit_feature_columns
        if column.startswith(CLINICAL_FEATURE_PREFIX)
    ]
    if feature_type in {"handcrafted", "handcrafted_clinical"}:
        return len(explicit_feature_columns)
    embedding_dim = _embedding_dimension_from_first_path(aligned)
    if feature_type in FUSED_FEATURE_BASES:
        return embedding_dim + len(explicit_feature_columns)
    if feature_type in CLINICAL_FEATURE_BASES:
        return embedding_dim + len(clinical_columns)
    return embedding_dim


def _split_fused_feature_metadata(
    feature_metadata_tables: Sequence[pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    embedding_tables = [
        table for table in feature_metadata_tables if "embedding_path" in table.columns
    ]
    handcrafted_tables = [
        table for table in feature_metadata_tables if "embedding_path" not in table.columns
    ]
    if not embedding_tables:
        raise ValueError("Fused feature types require embedding metadata with embedding_path")
    if not handcrafted_tables:
        raise ValueError("Fused feature types require handcrafted feature metadata")
    return (
        pd.concat(embedding_tables, ignore_index=True),
        pd.concat(handcrafted_tables, ignore_index=True),
    )


def _handcrafted_feature_columns(aligned: pd.DataFrame) -> list[str]:
    return [column for column in aligned.columns if column not in RESERVED_FEATURE_COLUMNS]


def _build_aligned_features(
    manifest: pd.DataFrame,
    feature_type: str,
    feature_metadata_paths: Sequence[Path],
    *,
    clinical_baseline: Path | None = None,
    clinical_feature_set: str = "full",
) -> pd.DataFrame:
    from src.datasets.classification_dataset import read_feature_metadata

    feature_metadata_tables = [
        read_feature_metadata(path) for path in feature_metadata_paths
    ]
    if feature_type in CLINICAL_FEATURE_BASES:
        aligned = _align_manifest_to_features(
            manifest,
            pd.concat(feature_metadata_tables, ignore_index=True),
        )
        clinical = _read_clinical_features(
            clinical_baseline or DEFAULT_BASELINE_INPUT,
            clinical_feature_set,
        )
        aligned = aligned.merge(clinical, how="left", on="ID", sort=False)
        clinical_columns = [
            column
            for column in clinical.columns
            if column.startswith(CLINICAL_FEATURE_PREFIX)
        ]
        missing_clinical = aligned[clinical_columns].isna().any(axis=1)
        if missing_clinical.any():
            raise ValueError(
                "Aligned events contain "
                f"{int(missing_clinical.sum())} rows without clinical baseline matches"
            )
        return aligned
    if feature_type not in FUSED_FEATURE_BASES:
        return _align_manifest_to_features(
            manifest,
            pd.concat(feature_metadata_tables, ignore_index=True),
        )

    embedding_metadata, handcrafted_metadata = _split_fused_feature_metadata(
        feature_metadata_tables
    )
    embedding_aligned = _align_manifest_to_features(manifest, embedding_metadata)
    handcrafted_aligned = _align_manifest_to_features(manifest, handcrafted_metadata)
    key_columns = ["ID", "event_stem"]
    if not embedding_aligned[key_columns].equals(handcrafted_aligned[key_columns]):
        raise ValueError("Embedding and handcrafted feature rows do not align")

    aligned = embedding_aligned.copy()
    for column in _handcrafted_feature_columns(handcrafted_aligned):
        if column in aligned.columns:
            raise ValueError(f"Duplicate fused feature column: {column}")
        aligned[column] = handcrafted_aligned[column].to_numpy()
    return aligned


def _nested_specs(outer_folds: Sequence[int] | None):
    from src.datasets.nested_splits import iter_nested_split_specs

    specs = list(iter_nested_split_specs())
    if outer_folds:
        selected_outer_folds = set(outer_folds)
        specs = [
            spec for spec in specs if spec.outer_test_fold in selected_outer_folds
        ]
    if not specs:
        raise ValueError("No nested split specs selected")
    return specs


def _validate_folds_and_leakage(
    manifest: pd.DataFrame,
    participant_folds: pd.DataFrame,
    outer_folds: Sequence[int] | None,
) -> None:
    from src.datasets.nested_splits import assign_nested_split

    for spec in _nested_specs(outer_folds):
        assigned = assign_nested_split(manifest, participant_folds, spec)
        split_ids = {
            split_name: set(split_events["ID"])
            for split_name, split_events in assigned.groupby("split")
        }
        train_ids = split_ids.get("train", set())
        val_ids = split_ids.get("val", set())
        test_ids = split_ids.get("test", set())
        if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
            raise ValueError(
                "Participant leakage detected for "
                f"outer fold {spec.outer_test_fold}, inner fold {spec.inner_val_fold}"
            )


def _print_value_counts(title: str, counts: pd.Series) -> None:
    print(f"{title}:")
    for value, count in counts.items():
        print(f"  {value}: {int(count)}")


def _print_tb_counts(title: str, counts: pd.Series) -> None:
    print(f"{title}:")
    for label in [0, 1]:
        print(f"  {TB_LABEL_NAMES[label]}: {int(counts.get(label, 0))}")


def _balanced_positive_weight(y: Sequence[int]) -> float:
    labels = pd.Series(y).astype(int)
    negatives = int(labels.eq(0).sum())
    positives = int(labels.eq(1).sum())
    if positives == 0 or negatives == 0:
        raise ValueError(
            "Balanced class weighting requires both TB and non-TB rows in training "
            f"data; got non-TB={negatives}, TB={positives}"
        )
    return negatives / positives


def _sklearn_class_weight(class_weighting: str) -> str | None:
    if class_weighting == "balanced":
        return "balanced"
    return None


def _positive_weight_for_training(class_weighting: str, y: Sequence[int]) -> float | None:
    if class_weighting == "balanced":
        return _balanced_positive_weight(y)
    return None


def _run_dry_run(args: argparse.Namespace) -> int:
    from src.datasets.nested_splits import read_participant_folds

    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(f"Output root already exists: {args.output_root}")

    manifest = _build_manifest(args)
    participant_folds = read_participant_folds(args.participant_folds)
    aligned = _build_aligned_features(
        manifest,
        args.feature_type,
        _feature_metadata_paths(args.feature_type, args.feature_metadata),
        clinical_baseline=args.clinical_baseline,
        clinical_feature_set=args.clinical_feature_set,
    )
    _validate_folds_and_leakage(manifest, participant_folds, args.outer_folds)

    print("Dry run: no training executed")
    print(f"Task: {args.task}")
    print(f"Feature type: {args.feature_type}")
    if args.feature_type in CLINICAL_FEATURE_BASES:
        print(f"Clinical feature set: {args.clinical_feature_set}")
    print(f"Models: {', '.join(args.models)}")
    print(f"Class weighting: {args.class_weighting}")
    print(f"Participants: {manifest['ID'].nunique()}")
    print(f"Events: {len(manifest)}")
    print(f"Matched feature rows: {len(aligned)}")
    print(f"Matched participants: {aligned['ID'].nunique()}")
    print(f"Feature dimensions: {_feature_dimension(aligned, args.feature_type)}")
    _print_tb_counts("TB/non-TB event counts", manifest["y_true"].value_counts())
    participant_labels = manifest[["ID", "y_true"]].drop_duplicates()
    _print_tb_counts(
        "TB/non-TB participant counts",
        participant_labels["y_true"].value_counts(),
    )
    _print_value_counts("Cough mode counts", manifest["cough_mode"].value_counts())
    _print_value_counts(
        "Sampling design counts",
        manifest["sampling_design"].value_counts(),
    )
    _print_value_counts(
        "Longitudinal rep counts",
        manifest["longitudinal_rep"].value_counts().sort_index(),
    )
    print("Fold assignment: PASS")
    print("Leakage check: PASS")
    return 0


def _run_training_from_aligned(
    args: argparse.Namespace,
    aligned: pd.DataFrame,
    participant_folds: pd.DataFrame,
    *,
    extra_train_manifest: pd.DataFrame | None = None,
) -> int:
    from src.evaluation.classification_metrics import safe_prauc
    from src.models.traditional_ml import (
        fit_lightgbm_optuna,
        fit_linear_svm,
        fit_logistic_regression,
        predict_positive_probability,
    )
    from src.preprocessing.feature_matrix import (
        FeatureMatrix,
        build_embedding_matrix,
        build_embedding_clinical_matrix,
        build_fused_embedding_handcrafted_matrix,
        build_handcrafted_matrix,
        build_handcrafted_clinical_matrix,
        fit_train_scaler,
        scaler_metadata,
    )
    from src.training.classification_runner import (
        CandidateResult,
        RunConfig,
        TaskSpec,
        run_nested_classification,
    )

    sklearn_class_weight = _sklearn_class_weight(args.class_weighting)

    def build_feature_matrix(events: pd.DataFrame) -> FeatureMatrix:
        if args.feature_type == "handcrafted":
            return build_handcrafted_matrix(events)
        if args.feature_type == "handcrafted_clinical":
            return build_handcrafted_clinical_matrix(events)
        if args.feature_type in CLINICAL_FEATURE_BASES:
            return build_embedding_clinical_matrix(
                events,
                project_root=PROJECT_ROOT,
            )
        if args.feature_type in FUSED_FEATURE_BASES:
            return build_fused_embedding_handcrafted_matrix(
                events,
                project_root=PROJECT_ROOT,
            )
        return build_embedding_matrix(events, project_root=PROJECT_ROOT)

    def scaled_matrices(
        train_matrix: FeatureMatrix,
        val_matrix: FeatureMatrix,
    ):
        scaler = fit_train_scaler(train_matrix.X, train_matrix.feature_names)
        return scaler, scaler.transform(train_matrix.X), scaler.transform(val_matrix.X)

    def traditional_runner(fit_fn):
        def runner(
            train_events: pd.DataFrame,
            val_events: pd.DataFrame,
            spec,
        ) -> CandidateResult:
            train_matrix = build_feature_matrix(train_events)
            val_matrix = build_feature_matrix(val_events)
            scaler, X_train, X_val = scaled_matrices(train_matrix, val_matrix)
            fitted = fit_fn(
                X_train,
                train_matrix.y,
                X_val,
                val_matrix.y,
                seed=76,
                class_weight=sklearn_class_weight,
            )
            val_p_hat = predict_positive_probability(fitted, X_val)

            def predict(events: pd.DataFrame):
                event_matrix = build_feature_matrix(events)
                return predict_positive_probability(
                    fitted,
                    scaler.transform(event_matrix.X),
                )

            return CandidateResult(
                validation_auc=fitted.validation_auc,
                validation_prauc=fitted.validation_prauc,
                val_p_hat=val_p_hat,
                predict=predict,
                model_artifact=fitted,
                scaler_artifact=scaler,
                scaler_metadata=scaler_metadata(scaler, train_matrix.feature_names),
                scaler_used=True,
            )

        return runner

    def lightgbm_runner(
        train_events: pd.DataFrame,
        val_events: pd.DataFrame,
        spec,
    ) -> CandidateResult:
        train_matrix = build_feature_matrix(train_events)
        val_matrix = build_feature_matrix(val_events)
        scale_pos_weight = _positive_weight_for_training(
            args.class_weighting,
            train_matrix.y,
        )
        fitted = fit_lightgbm_optuna(
            train_matrix.X,
            train_matrix.y,
            val_matrix.X,
            val_matrix.y,
            seed=76,
            scale_pos_weight=scale_pos_weight,
        )
        val_p_hat = predict_positive_probability(fitted, val_matrix.X)

        def predict(events: pd.DataFrame):
            event_matrix = build_feature_matrix(events)
            return predict_positive_probability(fitted, event_matrix.X)

        return CandidateResult(
            validation_auc=fitted.validation_auc,
            validation_prauc=fitted.validation_prauc,
            val_p_hat=val_p_hat,
            predict=predict,
            model_artifact=fitted,
            scaler_artifact=None,
            scaler_metadata=None,
            scaler_used=False,
        )

    def mlp_runner(
        train_events: pd.DataFrame,
        val_events: pd.DataFrame,
        spec,
    ) -> CandidateResult:
        from src.models.mlp import (
            MLPTrainingConfig,
            extract_penultimate_activation,
            fit_mlp,
            predict_mlp_probability,
        )

        train_matrix = build_feature_matrix(train_events)
        val_matrix = build_feature_matrix(val_events)
        scaler, X_train, X_val = scaled_matrices(train_matrix, val_matrix)
        pos_weight = _positive_weight_for_training(args.class_weighting, train_matrix.y)
        fitted = fit_mlp(
            X_train,
            train_matrix.y,
            X_val,
            val_matrix.y,
            config=MLPTrainingConfig(seed=76, pos_weight=pos_weight),
        )
        val_p_hat = predict_mlp_probability(fitted.model, X_val)

        def predict(events: pd.DataFrame):
            event_matrix = build_feature_matrix(events)
            return predict_mlp_probability(
                fitted.model,
                scaler.transform(event_matrix.X),
            )

        def activation_predict(events: pd.DataFrame):
            event_matrix = build_feature_matrix(events)
            scaled_X = scaler.transform(event_matrix.X)
            return extract_penultimate_activation(fitted.model, scaled_X)

        return CandidateResult(
            validation_auc=fitted.best_validation_auc,
            validation_prauc=safe_prauc(val_matrix.y, val_p_hat),
            val_p_hat=val_p_hat,
            predict=predict,
            activation_predict=activation_predict,
            model_artifact=fitted,
            scaler_artifact=scaler,
            scaler_metadata=scaler_metadata(scaler, train_matrix.feature_names),
            scaler_used=True,
        )

    model_runner_factories = {
        "logistic_regression": traditional_runner(fit_logistic_regression),
        "linear_svm": traditional_runner(fit_linear_svm),
        "lightgbm": lightgbm_runner,
        "mlp": mlp_runner,
    }
    model_names = _normalize_model_names(args.models)
    model_runners = {
        model_name: model_runner_factories[model_name] for model_name in model_names
    }
    internal_reps = args.longitudinal_reps
    if args.task in {TASK_SOLICITED, TASK_LONGITUDINAL_272}:
        internal_reps = [0]

    task_spec = TaskSpec(
        task_name=args.task,
        positive_label_name="TB",
        negative_label_name="non-TB",
        passive_reps=tuple(internal_reps),
    )
    run_config = RunConfig(
        feature_type=args.feature_type,
        model_names=model_names,
        output_root=args.output_root,
        overwrite=args.overwrite,
        seed=76,
        outer_folds=tuple(args.outer_folds) if args.outer_folds else None,
    )
    selected = run_nested_classification(
        aligned,
        participant_folds,
        task_spec,
        run_config,
        model_runners=model_runners,
        extra_train_manifest=extra_train_manifest,
    )
    print(f"Training complete: selected models={len(selected)}")
    print(f"Output root: {args.output_root}")
    return 0


def _run_training(args: argparse.Namespace) -> int:
    from src.datasets.nested_splits import read_participant_folds

    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(f"Output root already exists: {args.output_root}")

    manifest = _build_manifest(args)
    aligned = _build_aligned_features(
        manifest,
        args.feature_type,
        _feature_metadata_paths(args.feature_type, args.feature_metadata),
        clinical_baseline=args.clinical_baseline,
        clinical_feature_set=args.clinical_feature_set,
    )
    participant_folds = read_participant_folds(args.participant_folds)
    return _run_training_from_aligned(args, aligned, participant_folds)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.dry_run:
            return _run_dry_run(args)
        return _run_training(args)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
