"""TB/non-TB classification figure helpers."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


THRESHOLD_STRATEGIES = {
    "default_0.5": "threshold_default_0_5",
    "spec70_split_threshold": "threshold_spec70_split_threshold",
}
TASK_LABELS = {
    "solicited_tb_non_tb_8": "Solicited 8",
    "longitudinal_tb_non_tb_8": "Longitudinal 8",
    "longitudinal_tb_non_tb_50": "Longitudinal 50",
    "longitudinal_tb_non_tb_100": "Longitudinal 100",
    "longitudinal_tb_non_tb_150": "Longitudinal 150",
    "longitudinal_tb_non_tb_200": "Longitudinal 200",
    "longitudinal_tb_non_tb_250": "Longitudinal 250",
    "longitudinal_tb_non_tb_272": "Longitudinal 272",
}
TASK_ORDER = list(TASK_LABELS)
FEATURE_LABELS = {
    "handcrafted": "Handcrafted",
    "whisper": "Whisper",
    "wav2vec": "wav2vec 2.0",
    "hubert": "HuBERT",
    "wav2vec_handcrafted": "wav2vec 2.0 + handcrafted",
    "hubert_handcrafted": "HuBERT + handcrafted",
    "whisper_handcrafted": "Whisper + handcrafted",
}
MODEL_LABELS = {
    "lightgbm": "LightGBM",
    "mlp": "MLP",
    "logistic_regression": "Logistic regression",
    "linear_svm": "Linear SVM",
}
FEATURE_COLORS = {
    "handcrafted": "#0F4D92",
    "whisper": "#B64342",
    "wav2vec": "#42949E",
    "hubert": "#9A4D8E",
    "wav2vec_handcrafted": "#2F6F73",
    "hubert_handcrafted": "#6F4B91",
    "whisper_handcrafted": "#8F4A3A",
}
TASK_COLORS = {
    "solicited_tb_non_tb_8": "#0F4D92",
    "longitudinal_tb_non_tb_8": "#B64342",
    "longitudinal_tb_non_tb_50": "#5A8F29",
    "longitudinal_tb_non_tb_100": "#B7791F",
    "longitudinal_tb_non_tb_150": "#7A5AA6",
    "longitudinal_tb_non_tb_200": "#8C5A2B",
    "longitudinal_tb_non_tb_250": "#6B7280",
    "longitudinal_tb_non_tb_272": "#42949E",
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


def _apply_style() -> None:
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


def _require_columns(
    table: pd.DataFrame,
    required_columns: Sequence[str],
    *,
    table_name: str,
) -> None:
    missing = [column for column in required_columns if column not in table.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")


def _task_sort_key(task_name: str) -> int:
    try:
        return TASK_ORDER.index(task_name)
    except ValueError:
        return len(TASK_ORDER)


def _label_feature(feature_type: str) -> str:
    return FEATURE_LABELS.get(feature_type, feature_type)


def _label_model(model_name: str) -> str:
    return MODEL_LABELS.get(model_name, model_name)


def _model_display(feature_type: str, model_name: str) -> str:
    return f"{_label_feature(feature_type)} + {_label_model(model_name)}"


def _task_display(task_name: str) -> str:
    return TASK_LABELS.get(task_name, task_name)


def _add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.13,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def _safe_auc(y_true: np.ndarray, p_hat: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, p_hat))


def _safe_auprc(y_true: np.ndarray, p_hat: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, p_hat))


def _binary_metrics(
    y_true: np.ndarray,
    p_hat: np.ndarray,
    threshold: np.ndarray,
) -> dict[str, float]:
    y_pred = (p_hat >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "auroc": _safe_auc(y_true, p_hat),
        "auprc": _safe_auprc(y_true, p_hat),
        "accuracy": float((y_true == y_pred).mean()),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
    }


def load_test_predictions(run_root: Path) -> pd.DataFrame:
    """Load all fold-level TB/non-TB test prediction files."""
    prediction_paths = sorted(Path(run_root).rglob("test_predictions.csv"))
    if not prediction_paths:
        raise FileNotFoundError(f"No test_predictions.csv files found under: {run_root}")
    return pd.concat((pd.read_csv(path) for path in prediction_paths), ignore_index=True)


def aggregate_participant_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate event-level predictions to one row per participant/model/fold."""
    required = [
        "task_name",
        "sampling_design",
        "feature_type",
        "model_name",
        "longitudinal_rep",
        "outer_test_fold",
        "ID",
        "y_true",
        "p_hat",
        *THRESHOLD_STRATEGIES.values(),
    ]
    _require_columns(predictions, required, table_name="Predictions")
    pooled = predictions
    if "split" in pooled.columns:
        pooled = pooled.loc[pooled["split"].eq("test")].copy()

    group_columns = [
        "task_name",
        "sampling_design",
        "feature_type",
        "model_name",
        "longitudinal_rep",
        "outer_test_fold",
        "ID",
    ]
    if "selected_inner_val_fold" in pooled.columns:
        group_columns.append("selected_inner_val_fold")

    rows = []
    for group_values, group in pooled.groupby(group_columns, sort=True):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        if group["y_true"].nunique() != 1:
            raise ValueError(f"Participant has conflicting y_true labels: {group_values}")
        row = dict(zip(group_columns, group_values))
        row["split"] = "test"
        row["cough_mode"] = str(group["cough_mode"].iloc[0]) if "cough_mode" in group else ""
        row["y_true"] = int(group["y_true"].iloc[0])
        row["p_hat"] = float(group["p_hat"].mean())
        row["n_events"] = int(len(group))
        for threshold_name, threshold_column in THRESHOLD_STRATEGIES.items():
            threshold = float(group[threshold_column].mean())
            row[threshold_column] = threshold
            suffix = threshold_column.removeprefix("threshold_")
            row[f"y_pred_{suffix}"] = int(row["p_hat"] >= threshold)
        rows.append(row)
    return pd.DataFrame(rows)


def _participant_rep_summary(participant_predictions: pd.DataFrame) -> pd.DataFrame:
    required = [
        "task_name",
        "sampling_design",
        "feature_type",
        "model_name",
        "longitudinal_rep",
        "outer_test_fold",
        "ID",
        "y_true",
        "p_hat",
        *THRESHOLD_STRATEGIES.values(),
    ]
    _require_columns(
        participant_predictions,
        required,
        table_name="Participant predictions",
    )
    rows = []
    group_columns = [
        "task_name",
        "sampling_design",
        "feature_type",
        "model_name",
        "longitudinal_rep",
    ]
    for group_values, group in participant_predictions.groupby(group_columns, sort=True):
        group_dict = dict(zip(group_columns, group_values))
        for threshold_strategy, threshold_column in THRESHOLD_STRATEGIES.items():
            metrics = _binary_metrics(
                group["y_true"].to_numpy(dtype=int),
                group["p_hat"].to_numpy(dtype=float),
                group[threshold_column].to_numpy(dtype=float),
            )
            rows.append(
                {
                    **group_dict,
                    "threshold_strategy": threshold_strategy,
                    "threshold_mean": float(group[threshold_column].mean()),
                    "n_outer_folds": int(group["outer_test_fold"].nunique()),
                    "n_units": int(len(group)),
                    "n_participants": int(group["ID"].nunique()),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def compute_participant_level_summary(
    participant_predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize participant-level TB/non-TB metrics across longitudinal reps."""
    rep_summary = _participant_rep_summary(participant_predictions)
    group_columns = [
        "task_name",
        "sampling_design",
        "feature_type",
        "model_name",
        "threshold_strategy",
    ]
    rows = []
    for group_values, group in rep_summary.groupby(group_columns, sort=True):
        row = dict(zip(group_columns, group_values))
        row["n_reps"] = int(group["longitudinal_rep"].nunique())
        row["n_outer_folds"] = int(group["n_outer_folds"].max())
        row["n_units"] = int(group["n_units"].sum())
        row["n_participants"] = int(group["n_participants"].sum())
        row["threshold_mean"] = float(group["threshold_mean"].mean())
        for metric in METRIC_COLUMNS:
            row[f"{metric}_mean"] = float(group[metric].mean())
            sd = group[metric].std(ddof=1)
            row[f"{metric}_sd"] = float(0.0 if pd.isna(sd) else sd)
        rows.append(row)
    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary["task_order"] = summary["task_name"].map(_task_sort_key)
        summary = summary.sort_values(
            ["task_order", "feature_type", "model_name", "threshold_strategy"]
        ).drop(columns=["task_order"])
    return summary.reset_index(drop=True)


def _event_rep_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    required = [
        "task_name",
        "sampling_design",
        "feature_type",
        "model_name",
        "longitudinal_rep",
        "outer_test_fold",
        "y_true",
        "p_hat",
        *THRESHOLD_STRATEGIES.values(),
    ]
    _require_columns(predictions, required, table_name="Predictions")
    pooled = predictions
    if "split" in pooled.columns:
        pooled = pooled.loc[pooled["split"].eq("test")].copy()

    rows = []
    group_columns = [
        "task_name",
        "sampling_design",
        "feature_type",
        "model_name",
        "longitudinal_rep",
    ]
    for group_values, group in pooled.groupby(group_columns, sort=True):
        group_dict = dict(zip(group_columns, group_values))
        for threshold_strategy, threshold_column in THRESHOLD_STRATEGIES.items():
            metrics = _binary_metrics(
                group["y_true"].to_numpy(dtype=int),
                group["p_hat"].to_numpy(dtype=float),
                group[threshold_column].to_numpy(dtype=float),
            )
            rows.append(
                {
                    **group_dict,
                    "threshold_strategy": threshold_strategy,
                    "threshold_mean": float(group[threshold_column].mean()),
                    "n_outer_folds": int(group["outer_test_fold"].nunique()),
                    "n_units": int(len(group)),
                    "n_participants": int(group["ID"].nunique()) if "ID" in group else 0,
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def compute_event_level_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize event-level TB/non-TB metrics across longitudinal reps."""
    rep_summary = _event_rep_summary(predictions)
    group_columns = [
        "task_name",
        "sampling_design",
        "feature_type",
        "model_name",
        "threshold_strategy",
    ]
    rows = []
    for group_values, group in rep_summary.groupby(group_columns, sort=True):
        row = dict(zip(group_columns, group_values))
        row["n_reps"] = int(group["longitudinal_rep"].nunique())
        row["n_outer_folds"] = int(group["n_outer_folds"].max())
        row["n_units"] = int(group["n_units"].sum())
        row["n_participants"] = int(group["n_participants"].sum())
        row["threshold_mean"] = float(group["threshold_mean"].mean())
        for metric in METRIC_COLUMNS:
            row[f"{metric}_mean"] = float(group[metric].mean())
            sd = group[metric].std(ddof=1)
            row[f"{metric}_sd"] = float(0.0 if pd.isna(sd) else sd)
        rows.append(row)
    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary["task_order"] = summary["task_name"].map(_task_sort_key)
        summary = summary.sort_values(
            ["task_order", "feature_type", "model_name", "threshold_strategy"]
        ).drop(columns=["task_order"])
    return summary.reset_index(drop=True)


def select_best_models_by_task(
    summary: pd.DataFrame,
    *,
    threshold_strategy: str = "default_0.5",
) -> pd.DataFrame:
    """Select the highest-AUROC model for each TB task."""
    required = [
        "task_name",
        "feature_type",
        "model_name",
        "threshold_strategy",
        "auroc_mean",
        "auprc_mean",
    ]
    _require_columns(summary, required, table_name="Summary")
    source = summary.loc[
        summary["threshold_strategy"].eq(threshold_strategy)
    ].copy()
    if source.empty:
        raise ValueError(f"No participant summary rows for {threshold_strategy}")
    source["task_order"] = source["task_name"].map(_task_sort_key)
    source = source.sort_values(
        ["task_order", "auroc_mean", "auprc_mean"],
        ascending=[True, False, False],
    )
    return source.groupby("task_name", sort=False).head(1).drop(columns=["task_order"])


def select_best_models_by_task_feature(
    summary: pd.DataFrame,
    *,
    threshold_strategy: str = "default_0.5",
) -> pd.DataFrame:
    """Select the best model within each task and feature type."""
    source = summary.loc[
        summary["threshold_strategy"].eq(threshold_strategy)
    ].copy()
    source["task_order"] = source["task_name"].map(_task_sort_key)
    source = source.sort_values(
        ["task_order", "feature_type", "auroc_mean", "auprc_mean"],
        ascending=[True, True, False, False],
    )
    return source.groupby(["task_name", "feature_type"], sort=False).head(1)


def _save_figure_formats(
    fig: plt.Figure,
    output_base: Path,
    formats: Iterable[str],
    *,
    dpi: int = 300,
) -> dict[str, Path]:
    paths = {}
    output_base.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        path = output_base.with_suffix(f".{fmt}")
        save_kwargs = {"bbox_inches": "tight"}
        if fmt in {"png", "tiff", "tif"}:
            save_kwargs["dpi"] = dpi
        fig.savefig(path, **save_kwargs)
        paths[fmt] = path
    plt.close(fig)
    return paths


def _panel_auc_ranking(
    ax: plt.Axes,
    summary: pd.DataFrame,
) -> pd.DataFrame:
    plot_df = select_best_models_by_task_feature(summary).copy()
    plot_df = plot_df.sort_values(["task_name", "auroc_mean"], ascending=[True, True])
    y = np.arange(len(plot_df))
    colors = [FEATURE_COLORS.get(value, "#767676") for value in plot_df["feature_type"]]
    ax.barh(
        y,
        plot_df["auroc_mean"],
        xerr=plot_df["auroc_sd"].to_numpy(dtype=float),
        color=colors,
        edgecolor="white",
        linewidth=0.5,
        error_kw={"elinewidth": 0.7, "ecolor": "#272727", "capsize": 2},
    )
    labels = [
        f"{_task_display(row.task_name)} | {_model_display(row.feature_type, row.model_name)}"
        for row in plot_df.itertuples(index=False)
    ]
    ax.set_yticks(y, labels)
    xmin = max(0.0, float(plot_df["auroc_mean"].min()) - 0.08)
    xmax = min(1.0, float((plot_df["auroc_mean"] + plot_df["auroc_sd"]).max()) + 0.08)
    if xmax - xmin < 0.12:
        xmin = max(0.0, xmin - 0.06)
        xmax = min(1.0, xmax + 0.06)
    ax.set_xlim(xmin, xmax)
    ax.set_xlabel("Event-level AUROC (mean ± s.d. for longitudinal 8 reps)")
    ax.set_title("Model discrimination")
    ax.grid(axis="x", color="#E5E5E5", linewidth=0.5)
    ax.set_axisbelow(True)
    for yi, row in zip(y, plot_df.itertuples(index=False)):
        label_x = min(row.auroc_mean + row.auroc_sd + 0.006, xmax - 0.002)
        ax.text(
            label_x,
            yi,
            f"AUC {row.auroc_mean:.3f}",
            va="center",
            ha="left",
            fontsize=6.2,
        )
    _add_panel_label(ax, "a")
    return plot_df.drop(columns=["task_order"], errors="ignore")


def _selected_prediction_groups(
    predictions: pd.DataFrame,
    selected_models: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    groups = {}
    for row in selected_models.itertuples(index=False):
        group = predictions.loc[
            predictions["task_name"].eq(row.task_name)
            & predictions["feature_type"].eq(row.feature_type)
            & predictions["model_name"].eq(row.model_name)
        ].copy()
        if group.empty:
            raise ValueError(
                "No event predictions for selected model: "
                f"{row.task_name}/{row.feature_type}/{row.model_name}"
            )
        groups[row.task_name] = group
    return groups


def _panel_roc(
    ax: plt.Axes,
    selected_groups: dict[str, pd.DataFrame],
    selected_models: pd.DataFrame,
) -> pd.DataFrame:
    curve_rows = []
    for row in selected_models.itertuples(index=False):
        group = selected_groups[row.task_name]
        y_true = group["y_true"].to_numpy(dtype=int)
        p_hat = group["p_hat"].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y_true, p_hat)
        auc_value = roc_auc_score(y_true, p_hat)
        color = TASK_COLORS.get(row.task_name, "#767676")
        label = (
            f"{_task_display(row.task_name)}: "
            f"{_model_display(row.feature_type, row.model_name)} "
            f"(AUC {auc_value:.3f})"
        )
        ax.plot(fpr, tpr, color=color, linewidth=1.7, label=label)
        curve_rows.extend(
            {
                "panel": "roc",
                "task_name": row.task_name,
                "feature_type": row.feature_type,
                "model_name": row.model_name,
                "x": x_value,
                "y": y_value,
                "pooled_auc": auc_value,
            }
            for x_value, y_value in zip(fpr, tpr)
        )
    ax.plot([0, 1], [0, 1], color="#B8B8B8", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Event-level ROC curves")
    ax.legend(loc="lower right", fontsize=5.2, handlelength=1.4)
    _add_panel_label(ax, "b")
    return pd.DataFrame(curve_rows)


def _panel_pr(
    ax: plt.Axes,
    selected_groups: dict[str, pd.DataFrame],
    selected_models: pd.DataFrame,
) -> pd.DataFrame:
    curve_rows = []
    for row in selected_models.itertuples(index=False):
        group = selected_groups[row.task_name]
        y_true = group["y_true"].to_numpy(dtype=int)
        p_hat = group["p_hat"].to_numpy(dtype=float)
        precision, recall, _ = precision_recall_curve(y_true, p_hat)
        auprc_value = average_precision_score(y_true, p_hat)
        color = TASK_COLORS.get(row.task_name, "#767676")
        label = (
            f"{_task_display(row.task_name)}: "
            f"{_model_display(row.feature_type, row.model_name)} "
            f"(AP {auprc_value:.3f})"
        )
        ax.plot(recall, precision, color=color, linewidth=1.7, label=label)
        curve_rows.extend(
            {
                "panel": "precision_recall",
                "task_name": row.task_name,
                "feature_type": row.feature_type,
                "model_name": row.model_name,
                "x": x_value,
                "y": y_value,
                "pooled_average_precision": auprc_value,
            }
            for x_value, y_value in zip(recall, precision)
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Event-level precision-recall curves")
    ax.legend(loc="lower left", fontsize=5.2, handlelength=1.4)
    _add_panel_label(ax, "c")
    return pd.DataFrame(curve_rows)


def _panel_confusion_matrix(
    ax: plt.Axes,
    selected_groups: dict[str, pd.DataFrame],
    selected_models: pd.DataFrame,
    *,
    threshold_strategy: str,
) -> pd.DataFrame:
    best = selected_models.sort_values(
        ["auroc_mean", "auprc_mean"],
        ascending=[False, False],
    ).iloc[0]
    group = selected_groups[best["task_name"]]
    threshold_column = THRESHOLD_STRATEGIES[threshold_strategy]
    y_true = group["y_true"].to_numpy(dtype=int)
    y_pred = (group["p_hat"].to_numpy(dtype=float) >= group[threshold_column].to_numpy(dtype=float)).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    row_pct = matrix / matrix.sum(axis=1, keepdims=True)
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], ["Pred. non-TB", "Pred. TB"])
    ax.set_yticks([0, 1], ["True non-TB", "True TB"])
    ax.set_title("Best model confusion matrix")
    for row_index in range(2):
        for column_index in range(2):
            value = matrix[row_index, column_index]
            pct = row_pct[row_index, column_index] * 100
            ax.text(
                column_index,
                row_index,
                f"{value:,}\n{pct:.1f}%",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if matrix[row_index, column_index] > matrix.max() * 0.55 else "#272727",
            )
    cbar = plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=6)
    ax.tick_params(axis="x", labelrotation=15)
    ax.set_xlabel(
        f"{_task_display(best['task_name'])}: "
        f"{_model_display(best['feature_type'], best['model_name'])}"
    )
    _add_panel_label(ax, "d")
    return pd.DataFrame(
        [
            {
                "task_name": best["task_name"],
                "feature_type": best["feature_type"],
                "model_name": best["model_name"],
                "threshold_strategy": threshold_strategy,
                "true_label": true_label,
                "true_label_name": "non-TB" if true_label == 0 else "TB",
                "predicted_label": predicted_label,
                "predicted_label_name": "non-TB" if predicted_label == 0 else "TB",
                "count": int(matrix[true_label, predicted_label]),
                "row_percent": float(row_pct[true_label, predicted_label]),
            }
            for true_label in [0, 1]
            for predicted_label in [0, 1]
        ]
    )


def create_main_figure(
    predictions: pd.DataFrame,
    event_summary: pd.DataFrame,
    output_dir: Path,
    *,
    formats: Sequence[str],
    threshold_strategy: str = "default_0.5",
) -> dict[str, Path]:
    """Create the event-level TB/non-TB classification main figure and source CSVs."""
    _apply_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_models = select_best_models_by_task(
        event_summary,
        threshold_strategy=threshold_strategy,
    )
    selected_groups = _selected_prediction_groups(predictions, selected_models)

    fig = plt.figure(figsize=(8.2, 7.2), constrained_layout=True)
    grid = fig.add_gridspec(
        3,
        2,
        width_ratios=[1.25, 1.0],
        height_ratios=[1.0, 1.0, 0.92],
    )
    ax_auc = fig.add_subplot(grid[:, 0])
    ax_roc = fig.add_subplot(grid[0, 1])
    ax_pr = fig.add_subplot(grid[1, 1])
    ax_cm = fig.add_subplot(grid[2, 1])

    auc_source = _panel_auc_ranking(ax_auc, event_summary)
    roc_source = _panel_roc(ax_roc, selected_groups, selected_models)
    pr_source = _panel_pr(ax_pr, selected_groups, selected_models)
    cm_source = _panel_confusion_matrix(
        ax_cm,
        selected_groups,
        selected_models,
        threshold_strategy=threshold_strategy,
    )
    fig.suptitle(
        "TB versus non-TB cough classification",
        fontsize=9,
        fontweight="bold",
        x=0.02,
        ha="left",
    )

    source_paths = {
        "event_auc_source": output_dir / "main_figure_panel_a_event_auc_summary.csv",
        "roc_source": output_dir / "main_figure_panel_b_roc_curve_source.csv",
        "pr_source": output_dir / "main_figure_panel_c_pr_curve_source.csv",
        "cm_source": output_dir / "main_figure_panel_d_confusion_matrix_source.csv",
        "selected_models": output_dir / "selected_best_models_by_task.csv",
    }
    auc_source.to_csv(source_paths["event_auc_source"], index=False)
    roc_source.to_csv(source_paths["roc_source"], index=False)
    pr_source.to_csv(source_paths["pr_source"], index=False)
    cm_source.to_csv(source_paths["cm_source"], index=False)
    selected_models.to_csv(source_paths["selected_models"], index=False)

    figure_paths = _save_figure_formats(
        fig,
        output_dir / "main_figure_tb_non_tb_classification",
        formats,
        dpi=300,
    )
    return {**figure_paths, **source_paths}


def write_summary_tables(
    predictions: pd.DataFrame,
    event_summary: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Path]:
    """Write reusable TB/non-TB source tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "all_test_predictions": output_dir / "all_test_predictions.csv",
        "event_level_summary": output_dir / "event_level_summary.csv",
    }
    sanitized_predictions = predictions.drop(columns=["passive_rep"], errors="ignore")
    sanitized_predictions.to_csv(paths["all_test_predictions"], index=False)
    event_summary.to_csv(paths["event_level_summary"], index=False)
    return paths


def _plot_single_roc(group: pd.DataFrame, path: Path, title: str) -> Path:
    fpr, tpr, _ = roc_curve(group["y_true"].to_numpy(), group["p_hat"].to_numpy())
    auc_value = roc_auc_score(group["y_true"].to_numpy(), group["p_hat"].to_numpy())
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot(fpr, tpr, color="black", linewidth=1.5)
    ax.plot([0, 1], [0, 1], color="#B8B8B8", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"{title}\nAUC {auc_value:.3f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_single_pr(group: pd.DataFrame, path: Path, title: str) -> Path:
    precision, recall, _ = precision_recall_curve(
        group["y_true"].to_numpy(),
        group["p_hat"].to_numpy(),
    )
    ap_value = average_precision_score(
        group["y_true"].to_numpy(),
        group["p_hat"].to_numpy(),
    )
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot(recall, precision, color="black", linewidth=1.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{title}\nAP {ap_value:.3f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_single_confusion_matrix(
    group: pd.DataFrame,
    path: Path,
    title: str,
    *,
    threshold_strategy: str,
) -> Path:
    threshold_column = THRESHOLD_STRATEGIES[threshold_strategy]
    y_pred = (
        group["p_hat"].to_numpy(dtype=float)
        >= group[threshold_column].to_numpy(dtype=float)
    ).astype(int)
    matrix = confusion_matrix(group["y_true"].to_numpy(dtype=int), y_pred, labels=[0, 1])
    row_pct = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], ["Pred. non-TB", "Pred. TB"])
    ax.set_yticks([0, 1], ["True non-TB", "True TB"])
    ax.set_title(title)
    for row in range(2):
        for column in range(2):
            ax.text(
                column,
                row,
                f"{matrix[row, column]:,}\n{row_pct[row, column] * 100:.1f}%",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if matrix[row, column] > matrix.max() * 0.55 else "#272727",
            )
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.tick_params(axis="x", labelrotation=15)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def create_diagnostic_figures(
    predictions: pd.DataFrame,
    event_summary: pd.DataFrame,
    output_root: Path,
    *,
    formats: Sequence[str],
    threshold_strategy: str = "default_0.5",
) -> list[Path]:
    """Create event-level diagnostic curves and comparison plots."""
    _apply_style()
    output_paths = []
    group_columns = ["task_name", "feature_type", "model_name"]
    for group_values, group in predictions.groupby(group_columns, sort=True):
        task_name, feature_type, model_name = group_values
        stem = f"{task_name}__{feature_type}__{model_name}"
        title = f"{_task_display(task_name)} | {_model_display(feature_type, model_name)}"
        for fmt in formats:
            output_paths.append(
                _plot_single_roc(
                    group,
                    output_root / "pooled_curves" / f"{stem}__event_roc.{fmt}",
                    title,
                )
            )
            output_paths.append(
                _plot_single_pr(
                    group,
                    output_root / "pooled_curves" / f"{stem}__event_pr.{fmt}",
                    title,
                )
            )
            output_paths.append(
                _plot_single_confusion_matrix(
                    group,
                    output_root
                    / "confusion_matrices"
                    / f"{stem}__event_confusion_matrix__{threshold_strategy}.{fmt}",
                    title,
                    threshold_strategy=threshold_strategy,
                )
            )

    metric_dir = output_root / "model_comparison"
    for metric in ["auroc", "auprc", "accuracy", "f1", "sensitivity", "specificity"]:
        metric_column = f"{metric}_mean"
        plot_df = event_summary.loc[
            event_summary["threshold_strategy"].eq(threshold_strategy)
        ].copy()
        plot_df = plot_df.sort_values(["task_name", metric_column], ascending=[True, False])
        labels = [
            f"{_task_display(row.task_name)}\n{_model_display(row.feature_type, row.model_name)}"
            for row in plot_df.itertuples(index=False)
        ]
        x = np.arange(len(plot_df))
        fig, ax = plt.subplots(figsize=(max(5.0, len(plot_df) * 0.42), 4.0))
        ax.bar(
            x,
            plot_df[metric_column],
            yerr=plot_df[f"{metric}_sd"],
            color=[FEATURE_COLORS.get(value, "#767676") for value in plot_df["feature_type"]],
            error_kw={"elinewidth": 0.7, "ecolor": "#272727", "capsize": 2},
        )
        ax.set_xticks(x, labels, rotation=45, ha="right")
        ax.set_ylabel(metric.upper() if metric in {"auroc", "auprc"} else metric)
        ax.set_title(f"Event-level {metric} comparison")
        ax.set_ylim(0, 1)
        metric_dir.mkdir(parents=True, exist_ok=True)
        for fmt in formats:
            path = metric_dir / f"event_model_comparison__{metric}.{fmt}"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            output_paths.append(path)
        plt.close(fig)
    return output_paths


def create_tb_classification_figures(
    run_root: Path,
    *,
    formats: Sequence[str] = ("png", "pdf"),
    threshold_strategy: str = "default_0.5",
) -> dict[str, object]:
    """Create event-level TB/non-TB main and diagnostic figures from a completed run root."""
    predictions = load_test_predictions(run_root)
    event_summary = compute_event_level_summary(predictions)
    figures_root = Path(run_root) / "figures"
    if figures_root.exists():
        shutil.rmtree(figures_root)
    table_paths = write_summary_tables(
        predictions,
        event_summary,
        figures_root,
    )
    main_paths = create_main_figure(
        predictions,
        event_summary,
        figures_root / "main_figure",
        formats=formats,
        threshold_strategy=threshold_strategy,
    )
    diagnostic_paths = create_diagnostic_figures(
        predictions,
        event_summary,
        figures_root,
        formats=formats,
        threshold_strategy=threshold_strategy,
    )
    return {
        "figures_root": figures_root,
        "tables": table_paths,
        "main_figure": main_paths,
        "diagnostics": diagnostic_paths,
    }
