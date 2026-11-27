"""Aggregate classification predictions and metrics for manuscript summaries."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from src.evaluation.classification_metrics import compute_binary_metrics


GROUP_COLUMNS = ["feature_type", "model_name"]
REP_GROUP_COLUMNS = [*GROUP_COLUMNS, "passive_rep"]
TB_GROUP_COLUMNS = ["task_name", "sampling_design", "feature_type", "model_name"]
TB_REP_GROUP_COLUMNS = [*TB_GROUP_COLUMNS, "longitudinal_rep"]
THRESHOLD_STRATEGIES = {
    "default_0.5": "threshold_default_0_5",
    "spec70_split_threshold": "threshold_spec70_split_threshold",
}
METRIC_COLUMNS = [
    "auroc",
    "auprc",
    "accuracy",
    "f1",
    "sensitivity",
    "specificity",
    "tp",
    "fp",
    "tn",
    "fn",
]


def _threshold_summary(
    group: pd.DataFrame,
    threshold_column: str,
) -> dict[str, float | int]:
    fold_thresholds = (
        group[["outer_test_fold", threshold_column]]
        .drop_duplicates()
        [threshold_column]
        .to_numpy(dtype=float)
    )
    return {
        "threshold_mean": float(fold_thresholds.mean()),
        "threshold_sd": (
            float(fold_thresholds.std(ddof=1))
            if len(fold_thresholds) > 1
            else 0.0
        ),
        "threshold_min": float(fold_thresholds.min()),
        "threshold_max": float(fold_thresholds.max()),
        "threshold_n_unique": int(len(set(fold_thresholds))),
    }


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


def _test_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    if "split" not in predictions.columns:
        return predictions
    return predictions.loc[predictions["split"].eq("test")].copy()


def compute_rep_level_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    """Pool five outer folds within each passive replicate and compute metrics."""
    required_columns = [
        *REP_GROUP_COLUMNS,
        "outer_test_fold",
        "y_true",
        "p_hat",
        *THRESHOLD_STRATEGIES.values(),
    ]
    _require_columns(predictions, required_columns, table_name="Predictions")
    pooled = _test_predictions(predictions)

    rows = []
    for group_values, group in pooled.groupby(REP_GROUP_COLUMNS, sort=True):
        group_dict = dict(zip(REP_GROUP_COLUMNS, group_values))
        for threshold_strategy, threshold_column in THRESHOLD_STRATEGIES.items():
            thresholds = group[threshold_column].to_numpy(dtype=float)
            metrics = compute_binary_metrics(
                group["y_true"].to_numpy(),
                group["p_hat"].to_numpy(),
                thresholds,
            )
            rows.append(
                {
                    **group_dict,
                    "threshold_strategy": threshold_strategy,
                    **_threshold_summary(group, threshold_column),
                    "n_outer_folds": int(group["outer_test_fold"].nunique()),
                    "n_events": int(len(group)),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def _summary_mean_sd(
    table: pd.DataFrame,
    *,
    group_columns: Sequence[str],
    count_column: str,
) -> pd.DataFrame:
    rows = []
    for group_values, group in table.groupby(list(group_columns), sort=True):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        row = dict(zip(group_columns, group_values))
        row[count_column] = int(len(group))
        for metric in METRIC_COLUMNS:
            if metric in group.columns:
                row[f"{metric}_mean"] = float(group[metric].mean())
                sd = group[metric].std(ddof=1)
                row[f"{metric}_sd"] = float(0.0 if pd.isna(sd) else sd)
        rows.append(row)
    return pd.DataFrame(rows)


def compute_manuscript_summary(rep_summary: pd.DataFrame) -> pd.DataFrame:
    """Summarize rep-level metrics as mean and SD across passive replicates."""
    required_columns = [*GROUP_COLUMNS, "threshold_strategy", "passive_rep", *METRIC_COLUMNS]
    _require_columns(rep_summary, required_columns, table_name="Rep-level summary")
    return _summary_mean_sd(
        rep_summary,
        group_columns=[*GROUP_COLUMNS, "threshold_strategy"],
        count_column="n_reps",
    )


def compute_outer_fold_25_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """Summarize 25 outer-fold metric rows as a supplementary sensitivity result."""
    required_columns = [
        *GROUP_COLUMNS,
        "threshold_strategy",
        "passive_rep",
        "outer_test_fold",
    ]
    _require_columns(metrics, required_columns, table_name="Outer-fold metrics")
    metric_columns = [
        column
        for column in METRIC_COLUMNS
        if column in metrics.columns
    ]
    threshold_columns = [
        column
        for column in ["threshold"]
        if column in metrics.columns
    ]
    rows = []
    for group_values, group in metrics.groupby(
        [*GROUP_COLUMNS, "threshold_strategy"],
        sort=True,
    ):
        row = dict(zip([*GROUP_COLUMNS, "threshold_strategy"], group_values))
        row["n_outer_folds"] = int(len(group))
        row["n_passive_reps"] = int(group["passive_rep"].nunique())
        if threshold_columns:
            thresholds = group["threshold"].to_numpy(dtype=float)
            row["threshold_mean"] = float(thresholds.mean())
            row["threshold_sd"] = float(thresholds.std(ddof=1)) if len(thresholds) > 1 else 0.0
            row["threshold_min"] = float(thresholds.min())
            row["threshold_max"] = float(thresholds.max())
            row["threshold_n_unique"] = int(len(set(thresholds)))
        for metric in metric_columns:
            row[f"{metric}_mean"] = float(group[metric].mean())
            sd = group[metric].std(ddof=1)
            row[f"{metric}_sd"] = float(0.0 if pd.isna(sd) else sd)
        rows.append(row)
    return pd.DataFrame(rows)


def compute_tb_pooled_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    """Pool TB/non-TB outer-fold predictions and compute task-aware metrics."""
    required_columns = [
        *TB_GROUP_COLUMNS,
        "outer_test_fold",
        "y_true",
        "p_hat",
        *THRESHOLD_STRATEGIES.values(),
    ]
    _require_columns(predictions, required_columns, table_name="Predictions")
    pooled = _test_predictions(predictions)

    rows = []
    for group_values, group in pooled.groupby(TB_GROUP_COLUMNS, sort=True):
        group_dict = dict(zip(TB_GROUP_COLUMNS, group_values))
        for threshold_strategy, threshold_column in THRESHOLD_STRATEGIES.items():
            thresholds = group[threshold_column].to_numpy(dtype=float)
            metrics = compute_binary_metrics(
                group["y_true"].to_numpy(),
                group["p_hat"].to_numpy(),
                thresholds,
            )
            rows.append(
                {
                    **group_dict,
                    "threshold_strategy": threshold_strategy,
                    **_threshold_summary(group, threshold_column),
                    "n_outer_folds": int(group["outer_test_fold"].nunique()),
                    "n_events": int(len(group)),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def compute_tb_longitudinal_rep_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    """Pool TB/non-TB outer folds within each longitudinal replicate."""
    required_columns = [
        *TB_REP_GROUP_COLUMNS,
        "outer_test_fold",
        "y_true",
        "p_hat",
        *THRESHOLD_STRATEGIES.values(),
    ]
    _require_columns(predictions, required_columns, table_name="Predictions")
    pooled = _test_predictions(predictions)

    rows = []
    for group_values, group in pooled.groupby(TB_REP_GROUP_COLUMNS, sort=True):
        group_dict = dict(zip(TB_REP_GROUP_COLUMNS, group_values))
        for threshold_strategy, threshold_column in THRESHOLD_STRATEGIES.items():
            thresholds = group[threshold_column].to_numpy(dtype=float)
            metrics = compute_binary_metrics(
                group["y_true"].to_numpy(),
                group["p_hat"].to_numpy(),
                thresholds,
            )
            rows.append(
                {
                    **group_dict,
                    "threshold_strategy": threshold_strategy,
                    **_threshold_summary(group, threshold_column),
                    "n_outer_folds": int(group["outer_test_fold"].nunique()),
                    "n_events": int(len(group)),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def compute_tb_longitudinal_mean_sd(rep_summary: pd.DataFrame) -> pd.DataFrame:
    """Summarize TB/non-TB longitudinal replicate metrics as mean and SD."""
    required_columns = [
        *TB_REP_GROUP_COLUMNS,
        "threshold_strategy",
        *METRIC_COLUMNS,
    ]
    _require_columns(rep_summary, required_columns, table_name="Rep-level summary")
    return _summary_mean_sd(
        rep_summary,
        group_columns=[*TB_GROUP_COLUMNS, "threshold_strategy"],
        count_column="n_reps",
    )
