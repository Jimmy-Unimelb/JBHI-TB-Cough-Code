#!/usr/bin/env python
"""Run a one-off subject-level TB/non-TB baseline from cough counts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_T1_PATH = PROJECT_ROOT / "1.Baseline characteristics" / "T1.xlsx"
DEFAULT_PARTICIPANT_FOLDS = (
    PROJECT_ROOT / "2.Participant Splitting&Resample" / "T1_participant_folds.csv"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "cough_count"

TASK_NAME = "subject_longitudinal_cough_count_tb_non_tb"
FEATURE_TYPE = "longitudinal_cough_count"
SAMPLING_DESIGN = "subject_level_longitudinal_cough_count"
FEATURE_COLUMN = "longitudinal_cough_count"
LABEL_COLUMN = "tb_status"
SEED = 76


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a subject-level TB/non-TB baseline using only "
            "longitudinal_cough_count from T1.xlsx."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--t1-path", type=Path, default=DEFAULT_T1_PATH)
    parser.add_argument(
        "--participant-folds",
        type=Path,
        default=DEFAULT_PARTICIPANT_FOLDS,
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["lr", "linear_svm", "lightgbm", "mlp"],
        help="Models to run. Aliases: lr, logistic_regression, svm, linear_svm, lgbm, lightgbm, mlp.",
    )
    parser.add_argument("--outer-folds", nargs="*", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _require_columns(
    table: pd.DataFrame,
    required_columns: Sequence[str],
    *,
    table_name: str,
) -> None:
    missing = [column for column in required_columns if column not in table.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")


def _normalize_model_name(model_name: str) -> str:
    aliases = {
        "lr": "logistic_regression",
        "logistic_regression": "logistic_regression",
        "svm": "linear_svm",
        "linear_svm": "linear_svm",
        "lgbm": "lightgbm",
        "lightgbm": "lightgbm",
        "mlp": "mlp",
    }
    normalized = model_name.lower()
    if normalized not in aliases:
        raise ValueError(f"Unsupported model: {model_name}")
    return aliases[normalized]


def normalize_model_names(model_names: Sequence[str]) -> tuple[str, ...]:
    normalized = tuple(_normalize_model_name(model_name) for model_name in model_names)
    duplicates = sorted(
        {
            model_name
            for model_name in normalized
            if normalized.count(model_name) > 1
        }
    )
    if duplicates:
        raise ValueError(
            "Duplicate model aliases normalize to the same model: "
            f"{', '.join(duplicates)}"
        )
    return normalized


def build_subject_manifest(t1_path: Path) -> pd.DataFrame:
    input_path = Path(t1_path).expanduser()
    if not input_path.is_file():
        raise FileNotFoundError(f"T1 workbook not found: {input_path}")

    table = pd.read_excel(input_path, sheet_name="T1")
    _require_columns(
        table,
        ["ID", LABEL_COLUMN, FEATURE_COLUMN],
        table_name="T1 workbook",
    )
    if table["ID"].isna().any():
        raise ValueError("T1 workbook contains missing IDs")
    if table["ID"].duplicated().any():
        raise ValueError("T1 workbook contains duplicate IDs")

    labels = pd.to_numeric(table[LABEL_COLUMN], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(f"{LABEL_COLUMN} must contain only 0 and 1")

    counts = pd.to_numeric(table[FEATURE_COLUMN], errors="coerce")
    if counts.isna().any():
        raise ValueError(f"{FEATURE_COLUMN} contains missing or non-numeric values")
    if not np.isfinite(counts.to_numpy(dtype=float)).all():
        raise ValueError(f"{FEATURE_COLUMN} contains non-finite values")

    manifest = pd.DataFrame(
        {
            "ID": table["ID"].astype(str),
            "filename": table["ID"].astype(str) + "_subject_level",
            "event_stem": table["ID"].astype(str),
            "cough_mode": "subject_level",
            "tb_status": labels.astype(int),
            "sound_prediction_score": np.nan,
            "y_true": labels.astype(int),
            "passive_rep": 0,
            "sampling_design": SAMPLING_DESIGN,
            "longitudinal_rep": 0,
            FEATURE_COLUMN: counts.astype(float),
        }
    )
    return manifest


def build_count_feature_matrix(events: pd.DataFrame):
    from src.preprocessing.feature_matrix import FeatureMatrix

    _require_columns(
        events,
        ["y_true", FEATURE_COLUMN],
        table_name="Subject manifest",
    )
    X = events[[FEATURE_COLUMN]].to_numpy(dtype=float)
    y = events["y_true"].astype(int).to_numpy()
    if not np.isfinite(X).all():
        raise ValueError(f"{FEATURE_COLUMN} contains non-finite values")
    return FeatureMatrix(
        X=X,
        y=y,
        metadata=events.copy(),
        feature_names=[FEATURE_COLUMN],
    )


def _balanced_positive_weight(y: Sequence[int]) -> float:
    labels = pd.Series(y).astype(int)
    negatives = int(labels.eq(0).sum())
    positives = int(labels.eq(1).sum())
    if positives == 0 or negatives == 0:
        raise ValueError(
            "Balanced class weighting requires both classes in training data; "
            f"got non-TB={negatives}, TB={positives}"
        )
    return negatives / positives


def _make_model_runners(model_names: Sequence[str]):
    from src.evaluation.classification_metrics import safe_prauc
    from src.models.traditional_ml import (
        fit_lightgbm_optuna,
        fit_linear_svm,
        fit_logistic_regression,
        predict_positive_probability,
    )
    from src.preprocessing.feature_matrix import fit_train_scaler, scaler_metadata
    from src.training.classification_runner import CandidateResult

    def scaled_matrices(train_matrix, val_matrix):
        scaler = fit_train_scaler(train_matrix.X, train_matrix.feature_names)
        return scaler, scaler.transform(train_matrix.X), scaler.transform(val_matrix.X)

    def traditional_runner(fit_fn):
        def runner(train_events: pd.DataFrame, val_events: pd.DataFrame, spec):
            train_matrix = build_count_feature_matrix(train_events)
            val_matrix = build_count_feature_matrix(val_events)
            scaler, X_train, X_val = scaled_matrices(train_matrix, val_matrix)
            fitted = fit_fn(
                X_train,
                train_matrix.y,
                X_val,
                val_matrix.y,
                seed=SEED,
                class_weight="balanced",
            )
            val_p_hat = predict_positive_probability(fitted, X_val)

            def predict(events: pd.DataFrame):
                event_matrix = build_count_feature_matrix(events)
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

    def lightgbm_runner(train_events: pd.DataFrame, val_events: pd.DataFrame, spec):
        train_matrix = build_count_feature_matrix(train_events)
        val_matrix = build_count_feature_matrix(val_events)
        fitted = fit_lightgbm_optuna(
            train_matrix.X,
            train_matrix.y,
            val_matrix.X,
            val_matrix.y,
            seed=SEED,
            scale_pos_weight=_balanced_positive_weight(train_matrix.y),
        )
        val_p_hat = predict_positive_probability(fitted, val_matrix.X)

        def predict(events: pd.DataFrame):
            event_matrix = build_count_feature_matrix(events)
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

    def mlp_runner(train_events: pd.DataFrame, val_events: pd.DataFrame, spec):
        from src.models.mlp import (
            MLPTrainingConfig,
            extract_penultimate_activation,
            fit_mlp,
            predict_mlp_probability,
        )

        train_matrix = build_count_feature_matrix(train_events)
        val_matrix = build_count_feature_matrix(val_events)
        scaler, X_train, X_val = scaled_matrices(train_matrix, val_matrix)
        fitted = fit_mlp(
            X_train,
            train_matrix.y,
            X_val,
            val_matrix.y,
            config=MLPTrainingConfig(
                seed=SEED,
                pos_weight=_balanced_positive_weight(train_matrix.y),
            ),
        )
        val_p_hat = predict_mlp_probability(fitted.model, X_val)

        def predict(events: pd.DataFrame):
            event_matrix = build_count_feature_matrix(events)
            return predict_mlp_probability(
                fitted.model,
                scaler.transform(event_matrix.X),
            )

        def activation_predict(events: pd.DataFrame):
            event_matrix = build_count_feature_matrix(events)
            return extract_penultimate_activation(
                fitted.model,
                scaler.transform(event_matrix.X),
            )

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

    factories = {
        "logistic_regression": traditional_runner(fit_logistic_regression),
        "linear_svm": traditional_runner(fit_linear_svm),
        "lightgbm": lightgbm_runner,
        "mlp": mlp_runner,
    }
    return {model_name: factories[model_name] for model_name in model_names}


def _write_table(table: pd.DataFrame, path: Path, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)


def _write_json(payload: dict, path: Path, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    from src.datasets.nested_splits import read_participant_folds
    from src.training.classification_runner import RunConfig, TaskSpec, run_nested_classification

    model_names = normalize_model_names(args.models)
    manifest = build_subject_manifest(args.t1_path)
    participant_folds = read_participant_folds(args.participant_folds)

    print("Input checks:")
    print(f"  participants: {manifest['ID'].nunique()}")
    print(f"  rows: {len(manifest)}")
    print(f"  feature: {FEATURE_COLUMN}")
    print(f"  TB/non-TB: {manifest['y_true'].value_counts().sort_index().to_dict()}")
    print(
        "  feature range: "
        f"{manifest[FEATURE_COLUMN].min()} to {manifest[FEATURE_COLUMN].max()}"
    )
    print(f"  models: {', '.join(model_names)}")
    print(f"  output root: {args.output_root}")
    if args.dry_run:
        print("Dry run: no training executed")
        return 0

    selected = run_nested_classification(
        manifest,
        participant_folds,
        TaskSpec(
            task_name=TASK_NAME,
            positive_label_name="TB",
            negative_label_name="non-TB",
            passive_reps=(0,),
        ),
        RunConfig(
            feature_type=FEATURE_TYPE,
            model_names=model_names,
            output_root=args.output_root,
            overwrite=args.overwrite,
            seed=SEED,
            outer_folds=tuple(args.outer_folds) if args.outer_folds else None,
        ),
        model_runners=_make_model_runners(model_names),
    )
    task_root = args.output_root / TASK_NAME
    _write_table(manifest, task_root / "subject_manifest.csv", overwrite=args.overwrite)
    _write_table(selected, task_root / "selected_models.csv", overwrite=args.overwrite)
    _write_json(
        {
            "task_name": TASK_NAME,
            "feature_type": FEATURE_TYPE,
            "feature_column": FEATURE_COLUMN,
            "label_column": LABEL_COLUMN,
            "seed": SEED,
            "class_weighting": "balanced",
            "n_subjects": int(manifest["ID"].nunique()),
            "n_rows": int(len(manifest)),
            "label_counts": {
                str(key): int(value)
                for key, value in manifest["y_true"].value_counts().sort_index().items()
            },
            "models": list(model_names),
            "outer_folds": list(args.outer_folds) if args.outer_folds else list(range(5)),
        },
        task_root / "run_summary.json",
        overwrite=args.overwrite,
    )
    print(f"Training complete: selected models={len(selected)}")
    print(f"Task root: {task_root}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
