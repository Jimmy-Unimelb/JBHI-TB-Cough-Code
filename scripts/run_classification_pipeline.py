#!/usr/bin/env python
"""Run or validate the active/passive classification pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_SPLIT_DIR = PROJECT_ROOT / "2.Participant Splitting&Resample"
DEFAULT_ACTIVE_INPUT = DEFAULT_SPLIT_DIR / "so_paired_8.xlsx"
DEFAULT_PARTICIPANT_FOLDS = DEFAULT_SPLIT_DIR / "T1_participant_folds.csv"
DEFAULT_FEATURE_METADATA_BY_TYPE = {
    "handcrafted": (
        PROJECT_ROOT / "features" / "Handcrafted" / "solicited_handcrafted_features.csv",
        PROJECT_ROOT / "features" / "Handcrafted" / "longitudinal_handcrafted_features.csv",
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
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "classification"
MANIFEST_COLUMNS = {
    "ID",
    "filename",
    "event_stem",
    "cough_mode",
    "tb_status",
    "sound_prediction_score",
    "y_true",
    "passive_rep",
}
RESERVED_FEATURE_COLUMNS = {
    *MANIFEST_COLUMNS,
    "fold",
    "split",
    "path",
    "label",
    "embedding_path",
}


def _project_relative(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _default_passive_path(rep: int) -> Path:
    return DEFAULT_SPLIT_DIR / f"lo_paired_8_rep{rep:02d}.xlsx"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the binary active/passive cough classification pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--task",
        default="active_passive",
        choices=["active_passive"],
        help="Classification task.",
    )
    parser.add_argument(
        "--feature-type",
        required=True,
        choices=["handcrafted", "wav2vec", "hubert", "whisper"],
        help="Feature input type.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model names to run, e.g. lr linear_svm lightgbm mlp.",
    )
    parser.add_argument(
        "--passive-reps",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5],
        help="Passive replicate numbers.",
    )
    parser.add_argument(
        "--active-input",
        type=Path,
        default=DEFAULT_ACTIVE_INPUT,
        help=f"Sampled active event table. Default: {_project_relative(DEFAULT_ACTIVE_INPUT)}",
    )
    parser.add_argument(
        "--passive-inputs",
        nargs="*",
        type=Path,
        default=None,
        help="Sampled passive event tables. If omitted, project-relative rep paths are used.",
    )
    parser.add_argument(
        "--participant-folds",
        type=Path,
        default=DEFAULT_PARTICIPANT_FOLDS,
        help=f"Participant fold CSV. Default: {_project_relative(DEFAULT_PARTICIPANT_FOLDS)}",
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
        help="Optional subset of outer folds for smoke checks.",
    )
    return parser


def _passive_paths(passive_reps: Sequence[int], passive_inputs: Sequence[Path] | None) -> list[Path]:
    if passive_inputs:
        if len(passive_inputs) != len(passive_reps):
            raise ValueError(
                "--passive-inputs length must match --passive-reps length: "
                f"{len(passive_inputs)} != {len(passive_reps)}"
            )
        return list(passive_inputs)
    return [_default_passive_path(rep) for rep in passive_reps]


def _feature_metadata_paths(feature_type: str, feature_metadata: Sequence[Path] | None) -> list[Path]:
    if feature_metadata:
        return list(feature_metadata)
    if feature_type not in DEFAULT_FEATURE_METADATA_BY_TYPE:
        raise ValueError(f"No default feature metadata paths for feature type: {feature_type}")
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


def _build_manifest(args: argparse.Namespace) -> pd.DataFrame:
    from src.datasets.classification_dataset import build_active_passive_manifest

    manifests = []
    for rep, passive_path in zip(
        args.passive_reps,
        _passive_paths(args.passive_reps, args.passive_inputs),
    ):
        manifests.append(
            build_active_passive_manifest(
                args.active_input,
                passive_path,
                passive_rep=rep,
            )
        )
    return pd.concat(manifests, ignore_index=True)


def _feature_dimension(aligned: pd.DataFrame) -> int:
    return len([column for column in aligned.columns if column not in RESERVED_FEATURE_COLUMNS])


def _run_dry_run(args: argparse.Namespace) -> int:
    from src.datasets.classification_dataset import (
        align_manifest_to_features,
        read_feature_metadata,
    )
    from src.datasets.nested_splits import read_participant_folds

    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(f"Output root already exists: {args.output_root}")

    manifest = _build_manifest(args)
    participant_folds = read_participant_folds(args.participant_folds)
    feature_metadata = pd.concat(
        [
            read_feature_metadata(path)
            for path in _feature_metadata_paths(args.feature_type, args.feature_metadata)
        ],
        ignore_index=True,
    )
    aligned = align_manifest_to_features(manifest, feature_metadata)
    matched_ids = aligned["ID"].nunique()

    print("Dry run: no training executed")
    print(f"Task: {args.task}")
    print(f"Feature type: {args.feature_type}")
    print(f"Models: {', '.join(args.models)}")
    print(f"Passive reps: {', '.join(str(rep) for rep in args.passive_reps)}")
    print(f"Participants: {manifest['ID'].nunique()}")
    print(f"Events: {len(manifest)}")
    print(f"Matched feature rows: {len(aligned)}")
    print(f"Matched participants: {matched_ids}")
    print(f"Feature dimensions: {_feature_dimension(aligned)}")
    print("Label counts:")
    for label, count in manifest["y_true"].value_counts().sort_index().items():
        print(f"  {int(label)}: {int(count)}")
    print("Fold counts:")
    for fold, count in participant_folds["fold"].value_counts().sort_index().items():
        print(f"  {int(fold)}: {int(count)}")
    return 0


def _run_training(args: argparse.Namespace) -> int:
    from src.evaluation.classification_metrics import safe_prauc
    from src.models.mlp import (
        MLPTrainingConfig,
        extract_penultimate_activation,
        fit_mlp,
        predict_mlp_probability,
    )
    from src.datasets.classification_dataset import (
        align_manifest_to_features,
        read_feature_metadata,
    )
    from src.datasets.nested_splits import read_participant_folds
    from src.models.traditional_ml import (
        fit_lightgbm_optuna,
        fit_linear_svm,
        fit_logistic_regression,
        predict_positive_probability,
    )
    from src.preprocessing.feature_matrix import (
        FeatureMatrix,
        build_embedding_matrix,
        build_handcrafted_matrix,
        fit_train_scaler,
        scaler_metadata,
    )
    from src.training.classification_runner import (
        CandidateResult,
        RunConfig,
        TaskSpec,
        run_nested_classification,
    )

    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(f"Output root already exists: {args.output_root}")

    manifest = _build_manifest(args)
    feature_metadata = pd.concat(
        [
            read_feature_metadata(path)
            for path in _feature_metadata_paths(args.feature_type, args.feature_metadata)
        ],
        ignore_index=True,
    )
    aligned = align_manifest_to_features(manifest, feature_metadata)
    participant_folds = read_participant_folds(args.participant_folds)

    def build_feature_matrix(events: pd.DataFrame) -> FeatureMatrix:
        if args.feature_type == "handcrafted":
            return build_handcrafted_matrix(events)
        return build_embedding_matrix(events, project_root=PROJECT_ROOT)

    def scaled_matrices(
        train_matrix: FeatureMatrix,
        val_matrix: FeatureMatrix,
    ):
        scaler = fit_train_scaler(train_matrix.X, train_matrix.feature_names)
        return scaler, scaler.transform(train_matrix.X), scaler.transform(val_matrix.X)

    def traditional_runner(fit_fn):
        def runner(train_events: pd.DataFrame, val_events: pd.DataFrame, spec) -> CandidateResult:
            train_matrix = build_feature_matrix(train_events)
            val_matrix = build_feature_matrix(val_events)
            scaler, X_train, X_val = scaled_matrices(train_matrix, val_matrix)
            fitted = fit_fn(
                X_train,
                train_matrix.y,
                X_val,
                val_matrix.y,
                seed=76,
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

    def lightgbm_runner(train_events: pd.DataFrame, val_events: pd.DataFrame, spec) -> CandidateResult:
        train_matrix = build_feature_matrix(train_events)
        val_matrix = build_feature_matrix(val_events)
        fitted = fit_lightgbm_optuna(
            train_matrix.X,
            train_matrix.y,
            val_matrix.X,
            val_matrix.y,
            seed=76,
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

    def mlp_runner(train_events: pd.DataFrame, val_events: pd.DataFrame, spec) -> CandidateResult:
        train_matrix = build_feature_matrix(train_events)
        val_matrix = build_feature_matrix(val_events)
        scaler, X_train, X_val = scaled_matrices(train_matrix, val_matrix)
        fitted = fit_mlp(
            X_train,
            train_matrix.y,
            X_val,
            val_matrix.y,
            config=MLPTrainingConfig(seed=76),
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
        "logistic_regression": traditional_runner(
            fit_logistic_regression,
        ),
        "linear_svm": traditional_runner(fit_linear_svm),
        "lightgbm": lightgbm_runner,
        "mlp": mlp_runner,
    }
    model_names = tuple(_normalize_model_name(model_name) for model_name in args.models)
    model_runners = {
        model_name: model_runner_factories[model_name]
        for model_name in model_names
    }

    task_spec = TaskSpec(
        task_name=args.task,
        positive_label_name="active",
        negative_label_name="passive",
        passive_reps=tuple(args.passive_reps),
    )
    run_config = RunConfig(
        feature_type=args.feature_type,
        model_names=model_names,
        output_root=args.output_root,
        overwrite=args.overwrite,
        outer_folds=tuple(args.outer_folds) if args.outer_folds else None,
    )
    selected = run_nested_classification(
        aligned,
        participant_folds,
        task_spec,
        run_config,
        model_runners=model_runners,
    )
    print(f"Training complete: selected models={len(selected)}")
    print(f"Output root: {args.output_root}")
    return 0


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
