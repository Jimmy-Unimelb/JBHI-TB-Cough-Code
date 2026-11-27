"""Nested cross-validation orchestration for classification tasks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd

from src.datasets.nested_splits import (
    NestedSplitSpec,
    assign_nested_split,
    iter_nested_split_specs,
)
from src.evaluation.classification_export import (
    build_prediction_frame,
    experiment_output_dir,
    write_metadata_json,
    write_predictions,
    write_activation_outputs,
    write_scaler_artifact,
)
from src.evaluation.classification_metrics import build_metrics_rows, build_thresholds


@dataclass(frozen=True)
class TaskSpec:
    task_name: str
    positive_label_name: str
    negative_label_name: str
    passive_reps: tuple[int, ...]


@dataclass(frozen=True)
class RunConfig:
    feature_type: str
    model_names: tuple[str, ...]
    output_root: Path
    overwrite: bool = False
    seed: int = 76
    outer_folds: tuple[int, ...] | None = None


@dataclass
class CandidateResult:
    validation_auc: float
    validation_prauc: float
    val_p_hat: Sequence[float]
    predict: Callable[[pd.DataFrame], Sequence[float]]
    activation_predict: Callable[[pd.DataFrame], np.ndarray] | None = None
    train_activation_predict: Callable[[pd.DataFrame], np.ndarray] | None = None
    model_artifact: Any = None
    scaler_artifact: Any = None
    scaler_metadata: Mapping[str, Any] | None = None
    scaler_used: bool = False


ModelRunner = Callable[[pd.DataFrame, pd.DataFrame, NestedSplitSpec], CandidateResult]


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


def _inner_specs_for_outer(outer_test_fold: int) -> list[NestedSplitSpec]:
    return [
        spec
        for spec in iter_nested_split_specs()
        if spec.outer_test_fold == outer_test_fold
    ]


def _split_events(assigned: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_events = assigned.loc[assigned["split"].eq("train")].copy()
    val_events = assigned.loc[assigned["split"].eq("val")].copy()
    test_events = assigned.loc[assigned["split"].eq("test")].copy()
    return train_events, val_events, test_events


def _select_best_candidate(
    candidates: list[
        tuple[NestedSplitSpec, CandidateResult, pd.DataFrame, pd.DataFrame]
    ],
) -> tuple[NestedSplitSpec, CandidateResult, pd.DataFrame, pd.DataFrame]:
    if not candidates:
        raise ValueError("No nested split candidates were trained")
    return max(candidates, key=lambda item: item[1].validation_auc)


def _with_optional_event_metadata(
    predictions: pd.DataFrame,
    events: pd.DataFrame,
) -> pd.DataFrame:
    enriched = predictions.copy()
    for column in ["feature_source", "augmentation"]:
        if column in events.columns:
            enriched[column] = events[column].to_numpy()
    return enriched


def _write_candidate_activations(
    output_dir: Path,
    selected_candidate: CandidateResult,
    *,
    train_events: pd.DataFrame,
    val_events: pd.DataFrame,
    test_events: pd.DataFrame,
    val_predictions: pd.DataFrame,
    test_predictions: pd.DataFrame,
    val_thresholds: Mapping[str, float],
    test_thresholds: Mapping[str, float],
    task_name: str,
    feature_type: str,
    model_name: str,
    passive_rep: int,
    outer_test_fold: int,
    selected_inner_val_fold: int,
    overwrite: bool,
) -> None:
    if selected_candidate.activation_predict is None:
        return

    train_p_hat = selected_candidate.predict(train_events)
    train_thresholds = build_thresholds(
        train_events["y_true"].to_numpy(),
        train_p_hat,
    )
    train_predictions = build_prediction_frame(
        train_events,
        p_hat=train_p_hat,
        thresholds=train_thresholds,
        task_name=task_name,
        feature_type=feature_type,
        model_name=model_name,
        passive_rep=passive_rep,
        outer_test_fold=outer_test_fold,
        selected_inner_val_fold=selected_inner_val_fold,
    )
    train_predictions = _with_optional_event_metadata(
        train_predictions,
        train_events,
    )
    train_activation_predict = (
        selected_candidate.train_activation_predict
        or selected_candidate.activation_predict
    )
    split_inputs = {
        "train": (train_events, train_predictions, train_activation_predict),
        "val": (
            val_events,
            _with_optional_event_metadata(val_predictions, val_events),
            selected_candidate.activation_predict,
        ),
        "test": (
            test_events,
            _with_optional_event_metadata(test_predictions, test_events),
            selected_candidate.activation_predict,
        ),
    }
    for split, (events, predictions, activation_predict) in split_inputs.items():
        write_activation_outputs(
            output_dir,
            split,
            activation_predict(events),
            predictions,
            overwrite=overwrite,
        )


def run_nested_classification(
    manifest: pd.DataFrame,
    participant_folds: pd.DataFrame,
    task_spec: TaskSpec,
    run_config: RunConfig,
    *,
    model_runners: Mapping[str, ModelRunner],
    extra_train_manifest: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Run nested classification with model-specific training injected as callables."""
    required_manifest_columns = [
        "ID",
        "filename",
        "event_stem",
        "cough_mode",
        "tb_status",
        "sound_prediction_score",
        "y_true",
        "passive_rep",
    ]
    _require_columns(manifest, required_manifest_columns, table_name="Manifest")
    if extra_train_manifest is not None:
        _require_columns(
            extra_train_manifest,
            required_manifest_columns,
            table_name="Extra train manifest",
        )
    missing_runners = [
        model_name
        for model_name in run_config.model_names
        if model_name not in model_runners
    ]
    if missing_runners:
        raise ValueError(f"Missing model runners: {missing_runners}")

    selected_records = []
    for passive_rep in task_spec.passive_reps:
        rep_manifest = manifest.loc[manifest["passive_rep"].eq(passive_rep)].copy()
        if rep_manifest.empty:
            raise ValueError(f"No manifest rows found for passive_rep={passive_rep}")
        extra_rep_manifest = None
        if extra_train_manifest is not None:
            extra_rep_manifest = extra_train_manifest.loc[
                extra_train_manifest["passive_rep"].eq(passive_rep)
            ].copy()
            if extra_rep_manifest.empty:
                raise ValueError(
                    "No extra train manifest rows found for "
                    f"passive_rep={passive_rep}"
                )

        for model_name in run_config.model_names:
            model_runner = model_runners[model_name]
            outer_folds = run_config.outer_folds or tuple(range(5))
            for outer_test_fold in outer_folds:
                candidates: list[
                    tuple[
                        NestedSplitSpec,
                        CandidateResult,
                        pd.DataFrame,
                        pd.DataFrame,
                    ]
                ] = []
                test_events_for_outer: pd.DataFrame | None = None
                for spec in _inner_specs_for_outer(outer_test_fold):
                    assigned = assign_nested_split(rep_manifest, participant_folds, spec)
                    train_events, val_events, test_events = _split_events(assigned)
                    if extra_rep_manifest is not None:
                        extra_assigned = assign_nested_split(
                            extra_rep_manifest,
                            participant_folds,
                            spec,
                        )
                        extra_train_events, _, _ = _split_events(extra_assigned)
                        train_events = pd.concat(
                            [train_events, extra_train_events],
                            ignore_index=True,
                        )
                    test_events_for_outer = test_events
                    candidate = model_runner(train_events, val_events, spec)
                    candidates.append((spec, candidate, train_events, val_events))

                selected_spec, selected_candidate, selected_train_events, selected_val_events = (
                    _select_best_candidate(candidates)
                )
                if test_events_for_outer is None:
                    raise ValueError(f"No test events for outer fold {outer_test_fold}")

                val_thresholds = build_thresholds(
                    selected_val_events["y_true"].to_numpy(),
                    selected_candidate.val_p_hat,
                )
                output_dir = experiment_output_dir(
                    run_config.output_root,
                    task_name=task_spec.task_name,
                    feature_type=run_config.feature_type,
                    model_name=model_name,
                    passive_rep=passive_rep,
                    outer_test_fold=outer_test_fold,
                )
                val_predictions = build_prediction_frame(
                    selected_val_events,
                    p_hat=selected_candidate.val_p_hat,
                    thresholds=val_thresholds,
                    task_name=task_spec.task_name,
                    feature_type=run_config.feature_type,
                    model_name=model_name,
                    passive_rep=passive_rep,
                    outer_test_fold=outer_test_fold,
                    selected_inner_val_fold=selected_spec.inner_val_fold,
                )
                test_p_hat = selected_candidate.predict(test_events_for_outer)
                test_thresholds = build_thresholds(
                    test_events_for_outer["y_true"].to_numpy(),
                    test_p_hat,
                )
                test_predictions = build_prediction_frame(
                    test_events_for_outer,
                    p_hat=test_p_hat,
                    thresholds=test_thresholds,
                    task_name=task_spec.task_name,
                    feature_type=run_config.feature_type,
                    model_name=model_name,
                    passive_rep=passive_rep,
                    outer_test_fold=outer_test_fold,
                    selected_inner_val_fold=selected_spec.inner_val_fold,
                )
                write_predictions(
                    val_predictions,
                    output_dir / "val_predictions.csv",
                    overwrite=run_config.overwrite,
                )
                write_predictions(
                    test_predictions,
                    output_dir / "test_predictions.csv",
                    overwrite=run_config.overwrite,
                )
                _write_candidate_activations(
                    output_dir,
                    selected_candidate,
                    train_events=selected_train_events,
                    val_events=selected_val_events,
                    test_events=test_events_for_outer,
                    val_predictions=val_predictions,
                    test_predictions=test_predictions,
                    val_thresholds=val_thresholds,
                    test_thresholds=test_thresholds,
                    task_name=task_spec.task_name,
                    feature_type=run_config.feature_type,
                    model_name=model_name,
                    passive_rep=passive_rep,
                    outer_test_fold=outer_test_fold,
                    selected_inner_val_fold=selected_spec.inner_val_fold,
                    overwrite=run_config.overwrite,
                )
                metrics = pd.DataFrame(
                    build_metrics_rows(
                        {
                            "val": (
                                selected_val_events["y_true"].to_numpy(),
                                selected_candidate.val_p_hat,
                            ),
                            "test": (
                                test_events_for_outer["y_true"].to_numpy(),
                                test_p_hat,
                            ),
                        },
                        {"val": val_thresholds, "test": test_thresholds},
                    )
                )
                metrics.to_csv(output_dir / "metrics.csv", index=False)
                if selected_candidate.model_artifact is not None:
                    joblib.dump(selected_candidate.model_artifact, output_dir / "model.joblib")
                if selected_candidate.scaler_artifact is not None:
                    write_scaler_artifact(
                        selected_candidate.scaler_artifact,
                        output_dir / "scaler.joblib",
                        overwrite=run_config.overwrite,
                    )
                scaler_policy = {"scaler_used": selected_candidate.scaler_used}
                if selected_candidate.scaler_metadata is not None:
                    scaler_policy["scaler_metadata"] = dict(
                        selected_candidate.scaler_metadata
                    )
                write_metadata_json(
                    output_dir / "metadata.json",
                    task_name=task_spec.task_name,
                    feature_type=run_config.feature_type,
                    model_name=model_name,
                    passive_rep=passive_rep,
                    outer_test_fold=outer_test_fold,
                    selected_inner_val_fold=selected_spec.inner_val_fold,
                    train_folds=selected_spec.train_folds,
                    val_fold=selected_spec.val_fold,
                    test_fold=selected_spec.test_fold,
                    thresholds={"val": val_thresholds, "test": test_thresholds},
                    scaler_policy=scaler_policy,
                    seed=run_config.seed,
                    overwrite=run_config.overwrite,
                )
                selected_records.append(
                    {
                        "task_name": task_spec.task_name,
                        "feature_type": run_config.feature_type,
                        "model_name": model_name,
                        "passive_rep": passive_rep,
                        "outer_test_fold": outer_test_fold,
                        "selected_inner_val_fold": selected_spec.inner_val_fold,
                        "validation_auc": float(selected_candidate.validation_auc),
                        "validation_prauc": float(selected_candidate.validation_prauc),
                        "output_dir": str(output_dir),
                    }
                )

    return pd.DataFrame(selected_records)
