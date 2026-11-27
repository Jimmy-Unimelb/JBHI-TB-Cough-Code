"""Create a publication-style main figure for active/passive cough classification."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42


FEATURE_COLORS = {
    "handcrafted": "#0F4D92",
    "whisper": "#B64342",
    "wav2vec": "#42949E",
    "hubert": "#9A4D8E",
}
AUC_HEATMAP_CMAP = "RdBu_r"
FIGURE_SIZE_INCHES = (7.4, 5.8)
_MAIN_AXIS_WIDTH = 0.265
_MAIN_AXIS_HEIGHT = _MAIN_AXIS_WIDTH * FIGURE_SIZE_INCHES[0] / FIGURE_SIZE_INCHES[1]
MAIN_PANEL_AXES = {
    "a": (0.185, 0.565, _MAIN_AXIS_WIDTH, _MAIN_AXIS_HEIGHT),
    "b": (0.665, 0.565, _MAIN_AXIS_WIDTH, _MAIN_AXIS_HEIGHT),
    "c": (0.185, 0.105, _MAIN_AXIS_WIDTH, _MAIN_AXIS_HEIGHT),
    "d": (0.665, 0.105, _MAIN_AXIS_WIDTH, _MAIN_AXIS_HEIGHT),
}
MAIN_PANEL_COLORBARS = {
    "a": (
        MAIN_PANEL_AXES["a"][0] + MAIN_PANEL_AXES["a"][2] + 0.018,
        MAIN_PANEL_AXES["a"][1],
        0.012,
        MAIN_PANEL_AXES["a"][3],
    ),
    "d": (
        MAIN_PANEL_AXES["d"][0] + MAIN_PANEL_AXES["d"][2] + 0.018,
        MAIN_PANEL_AXES["d"][1],
        0.012,
        MAIN_PANEL_AXES["d"][3],
    ),
}
FEATURE_LABELS = {
    "handcrafted": "Handcrafted",
    "whisper": "Whisper",
    "wav2vec": "wav2vec 2.0",
    "hubert": "HuBERT",
}
MODEL_LABELS = {
    "lightgbm": "LightGBM",
    "mlp": "MLP",
    "logistic_regression": "Logistic regression",
    "linear_svm": "Linear SVM",
}
SELECTED_MODELS = [
    ("handcrafted", "lightgbm"),
    ("whisper", "mlp"),
    ("wav2vec", "mlp"),
    ("hubert", "mlp"),
]
DEFAULT_THRESHOLD_STRATEGY = "default_0.5"
THRESHOLD_COLUMNS = {
    "default_0.5": "threshold_default_0_5",
    "spec70_split_threshold": "threshold_spec70_split_threshold",
}


def _label_feature(feature_type: str) -> str:
    return FEATURE_LABELS.get(feature_type, feature_type)


def _label_model(model_name: str) -> str:
    return MODEL_LABELS.get(model_name, model_name)


def _model_display(feature_type: str, model_name: str) -> str:
    return f"{_label_feature(feature_type)} + {_label_model(model_name)}"


def _add_panel_label(fig: plt.Figure, panel: str) -> None:
    x, y, _, height = MAIN_PANEL_AXES[panel]
    fig.text(
        x - 0.055,
        y + height + 0.025,
        panel,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "legend.frameon": False,
        }
    )


def _load_inputs(run_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_path = run_root / "manuscript_summary.csv"
    predictions_path = run_root / "all_test_predictions.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing manuscript summary: {summary_path}")
    if not predictions_path.exists():
        raise FileNotFoundError(f"Missing pooled test predictions: {predictions_path}")
    return pd.read_csv(summary_path), pd.read_csv(predictions_path)


def _panel_auc_ranking(
    ax: plt.Axes,
    summary: pd.DataFrame,
    *,
    cbar_ax: plt.Axes | None = None,
) -> pd.DataFrame:
    plot_df = summary.loc[
        summary["threshold_strategy"].eq(DEFAULT_THRESHOLD_STRATEGY)
    ].copy()
    if plot_df.empty:
        raise ValueError(
            f"No rows found for threshold strategy: {DEFAULT_THRESHOLD_STRATEGY}"
        )
    feature_order = [
        feature for feature in FEATURE_LABELS if feature in set(plot_df["feature_type"])
    ]
    feature_order.extend(
        feature
        for feature in plot_df["feature_type"].drop_duplicates()
        if feature not in feature_order
    )
    model_order = [model for model in MODEL_LABELS if model in set(plot_df["model_name"])]
    model_order.extend(
        model
        for model in plot_df["model_name"].drop_duplicates()
        if model not in model_order
    )
    feature_positions = {feature: index for index, feature in enumerate(feature_order)}
    model_positions = {model: index for index, model in enumerate(model_order)}
    matrix = np.full((len(model_order), len(feature_order)), np.nan)

    source_rows = []
    for row in plot_df.itertuples(index=False):
        heatmap_row = model_positions[row.model_name]
        heatmap_column = feature_positions[row.feature_type]
        matrix[heatmap_row, heatmap_column] = row.auroc_mean
        source_rows.append(
            {
                **row._asdict(),
                "feature_label": _label_feature(row.feature_type),
                "model_label": _label_model(row.model_name),
                "heatmap_row": heatmap_row,
                "heatmap_column": heatmap_column,
            }
        )

    vmin = max(0.5, float(np.nanmin(matrix)) - 0.01)
    vmax = min(1.0, float(np.nanmax(matrix)) + 0.01)
    if np.isclose(vmin, vmax):
        vmin = max(0.5, vmin - 0.01)
        vmax = min(1.0, vmax + 0.01)

    image = ax.imshow(
        matrix,
        cmap=AUC_HEATMAP_CMAP,
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
    )
    ax.set_box_aspect(1)
    ax.set_xticks(
        [feature_positions[feature] for feature in feature_order],
        [_label_feature(feature) for feature in feature_order],
    )
    ax.set_yticks(
        [model_positions[model] for model in model_order],
        [_label_model(model) for model in model_order],
    )
    ax.set_xticks(np.arange(-0.5, len(feature_order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(model_order), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.7)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xlabel("Feature family")
    ax.set_ylabel("Classifier")
    ax.set_title("AUROC heatmap")
    for heatmap_row in range(matrix.shape[0]):
        for heatmap_column in range(matrix.shape[1]):
            value = matrix[heatmap_row, heatmap_column]
            if np.isnan(value):
                continue
            normalized = (value - vmin) / (vmax - vmin)
            ax.text(
                heatmap_column,
                heatmap_row,
                f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=6.4,
                color="white" if normalized < 0.52 else "#111111",
            )
    cbar = ax.figure.colorbar(
        image,
        ax=ax if cbar_ax is None else None,
        cax=cbar_ax,
        fraction=0.046,
        pad=0.04,
    )
    cbar.set_label("Mean AUROC across longitudinal replicates")
    cbar.ax.tick_params(labelsize=6)
    return pd.DataFrame(source_rows)


def _selected_predictions(predictions: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    selected = {}
    for key in SELECTED_MODELS:
        feature_type, model_name = key
        group = predictions.loc[
            predictions["feature_type"].eq(feature_type)
            & predictions["model_name"].eq(model_name)
        ].copy()
        if group.empty:
            raise ValueError(f"No predictions for selected model: {key}")
        selected[key] = group
    return selected


def _panel_roc(
    ax: plt.Axes,
    selected: dict[tuple[str, str], pd.DataFrame],
) -> pd.DataFrame:
    curve_rows = []
    for feature_type, model_name in SELECTED_MODELS:
        group = selected[(feature_type, model_name)]
        y_true = group["y_true"].to_numpy()
        p_hat = group["p_hat"].to_numpy()
        fpr, tpr, _ = roc_curve(y_true, p_hat)
        auc_value = roc_auc_score(y_true, p_hat)
        color = FEATURE_COLORS.get(feature_type, "#767676")
        ax.plot(
            fpr,
            tpr,
            color=color,
            linewidth=1.7,
            label=f"{_model_display(feature_type, model_name)} (AUC {auc_value:.3f})",
        )
        curve_rows.extend(
            {
                "panel": "roc",
                "feature_type": feature_type,
                "model_name": model_name,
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
    ax.set_title("ROC curves")
    ax.legend(loc="lower right", fontsize=5.6, handlelength=1.5)
    return pd.DataFrame(curve_rows)


def _panel_pr(
    ax: plt.Axes,
    selected: dict[tuple[str, str], pd.DataFrame],
) -> pd.DataFrame:
    curve_rows = []
    for feature_type, model_name in SELECTED_MODELS:
        group = selected[(feature_type, model_name)]
        y_true = group["y_true"].to_numpy()
        p_hat = group["p_hat"].to_numpy()
        precision, recall, _ = precision_recall_curve(y_true, p_hat)
        auprc_value = average_precision_score(y_true, p_hat)
        color = FEATURE_COLORS.get(feature_type, "#767676")
        ax.plot(
            recall,
            precision,
            color=color,
            linewidth=1.7,
            label=f"{_model_display(feature_type, model_name)} (AP {auprc_value:.3f})",
        )
        curve_rows.extend(
            {
                "panel": "precision_recall",
                "feature_type": feature_type,
                "model_name": model_name,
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
    ax.set_title("Precision-recall curves")
    ax.legend(loc="lower left", fontsize=5.6, handlelength=1.5)
    return pd.DataFrame(curve_rows)


def _panel_confusion_matrix(
    ax: plt.Axes,
    predictions: pd.DataFrame,
    *,
    threshold_strategy: str,
    cbar_ax: plt.Axes | None = None,
) -> pd.DataFrame:
    best_feature, best_model = "whisper", "mlp"
    if threshold_strategy not in THRESHOLD_COLUMNS:
        raise ValueError(f"Unknown threshold strategy: {threshold_strategy}")
    group = predictions.loc[
        predictions["feature_type"].eq(best_feature)
        & predictions["model_name"].eq(best_model)
    ].copy()
    y_true = group["y_true"].to_numpy()
    threshold_column = THRESHOLD_COLUMNS[threshold_strategy]
    y_pred = (
        group["p_hat"].to_numpy(dtype=float)
        >= group[threshold_column].to_numpy(dtype=float)
    ).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    row_pct = matrix / matrix.sum(axis=1, keepdims=True)
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], ["longitudinal", "solicited"])
    ax.set_yticks([0, 1], ["True longitudinal", "True solicited"])
    ax.set_title("Confusion matrix")
    for row in range(2):
        for column in range(2):
            value = matrix[row, column]
            pct = row_pct[row, column] * 100
            ax.text(
                column,
                row,
                f"{value:,}\n{pct:.1f}%",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if matrix[row, column] > matrix.max() * 0.55 else "#272727",
            )
    cbar = ax.figure.colorbar(
        image,
        ax=ax if cbar_ax is None else None,
        cax=cbar_ax,
        fraction=0.046,
        pad=0.04,
    )
    cbar.ax.tick_params(labelsize=6)
    ax.tick_params(axis="x", labelrotation=0)
    ax.set_xlabel(f"Predicted class\n{_model_display(best_feature, best_model)}")
    return pd.DataFrame(
        [
            {
                "feature_type": best_feature,
                "model_name": best_model,
                "threshold_strategy": threshold_strategy,
                "true_label": true_label,
                "predicted_label": predicted_label,
                "count": int(matrix[true_label, predicted_label]),
                "row_percent": float(row_pct[true_label, predicted_label]),
            }
            for true_label in [0, 1]
            for predicted_label in [0, 1]
        ]
    )


def create_main_figure(
    run_root: Path,
    *,
    threshold_strategy: str = DEFAULT_THRESHOLD_STRATEGY,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    _apply_style()
    summary, predictions = _load_inputs(run_root)
    if output_dir is None:
        output_dir = run_root / "figures" / "main_figure"
    output_dir.mkdir(parents=True, exist_ok=True)

    selected = _selected_predictions(predictions)
    fig = plt.figure(figsize=FIGURE_SIZE_INCHES)
    ax_auc = fig.add_axes(MAIN_PANEL_AXES["a"])
    ax_roc = fig.add_axes(MAIN_PANEL_AXES["b"])
    ax_pr = fig.add_axes(MAIN_PANEL_AXES["c"])
    ax_cm = fig.add_axes(MAIN_PANEL_AXES["d"])
    ax_auc_cbar = fig.add_axes(MAIN_PANEL_COLORBARS["a"])
    ax_cm_cbar = fig.add_axes(MAIN_PANEL_COLORBARS["d"])

    auc_source = _panel_auc_ranking(ax_auc, summary, cbar_ax=ax_auc_cbar)
    roc_source = _panel_roc(ax_roc, selected)
    pr_source = _panel_pr(ax_pr, selected)
    cm_source = _panel_confusion_matrix(
        ax_cm,
        predictions,
        threshold_strategy=threshold_strategy,
        cbar_ax=ax_cm_cbar,
    )
    for panel in MAIN_PANEL_AXES:
        _add_panel_label(fig, panel)

    fig.suptitle(
        "Solicited versus longitudinal cough classification",
        fontsize=9,
        fontweight="bold",
        x=0.02,
        ha="left",
    )

    source_paths = {
        "auc_source": output_dir / "main_figure_panel_a_auc_summary.csv",
        "roc_source": output_dir / "main_figure_panel_b_roc_curve_source.csv",
        "pr_source": output_dir / "main_figure_panel_c_pr_curve_source.csv",
        "cm_source": output_dir / "main_figure_panel_d_confusion_matrix_source.csv",
    }
    auc_source.to_csv(source_paths["auc_source"], index=False)
    roc_source.to_csv(source_paths["roc_source"], index=False)
    pr_source.to_csv(source_paths["pr_source"], index=False)
    cm_source.to_csv(source_paths["cm_source"], index=False)

    figure_base = output_dir / "main_figure_active_passive_classification"
    output_paths = {
        "svg": figure_base.with_suffix(".svg"),
        "pdf": figure_base.with_suffix(".pdf"),
        "tiff": figure_base.with_suffix(".tiff"),
        "png": figure_base.with_suffix(".png"),
        **source_paths,
    }
    fig.savefig(output_paths["svg"], bbox_inches="tight")
    fig.savefig(output_paths["pdf"], bbox_inches="tight")
    fig.savefig(output_paths["tiff"], dpi=600, bbox_inches="tight")
    fig.savefig(output_paths["png"], dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create the active/passive classification main figure from a completed "
            "classification run directory."
        )
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="Completed classification run directory.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--threshold-strategy",
        choices=sorted(THRESHOLD_COLUMNS),
        default=DEFAULT_THRESHOLD_STRATEGY,
        help="Threshold strategy for the confusion-matrix panel.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_paths = create_main_figure(
        args.run_root,
        threshold_strategy=args.threshold_strategy,
        output_dir=args.output_dir,
    )
    for name, path in output_paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
