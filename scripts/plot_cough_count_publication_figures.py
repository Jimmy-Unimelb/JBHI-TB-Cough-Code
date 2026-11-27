#!/usr/bin/env python
"""Create publication panels for subject-level cough count TB classification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, ScalarFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


SUBJECT_RUN_DIR = "subject_longitudinal_cough_count_tb_non_tb"
STAT_DIR = "cough_count_tb_non_tb_statistical_comparison"

COUNT_COLUMN = "longitudinal_cough_count"
GROUP_COLUMN = "tb_status"
LABEL_COLUMN = "y_true"
PREDICTION_COLUMN = "p_hat"
SEED = 76

MODEL_ORDER = ("logistic_regression", "linear_svm", "lightgbm", "mlp")
MODEL_DISPLAY = {
    "logistic_regression": "Logistic regression",
    "linear_svm": "Linear SVM",
    "lightgbm": "LightGBM",
    "mlp": "MLP",
}
MODEL_COLORS = {
    "logistic_regression": "#1F77B4",
    "linear_svm": "#D55E00",
    "lightgbm": "#009E73",
    "mlp": "#7F3C8D",
}

GROUP_ORDER = ("TB", "non-TB")
GROUP_COLORS = {"TB": "#1F9BCF", "non-TB": "#E69F00"}


def _apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "legend.frameon": False,
        }
    )


def _require_columns(df: pd.DataFrame, columns: tuple[str, ...], table_name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")


def _load_subject_manifest(run_root: Path) -> pd.DataFrame:
    path = run_root / SUBJECT_RUN_DIR / "subject_manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Subject manifest not found: {path}")
    df = pd.read_csv(path)
    _require_columns(df, ("ID", GROUP_COLUMN, LABEL_COLUMN, COUNT_COLUMN), path.name)

    out = df[["ID", GROUP_COLUMN, LABEL_COLUMN, COUNT_COLUMN]].copy()
    out["ID"] = out["ID"].astype(str)
    out[GROUP_COLUMN] = pd.to_numeric(out[GROUP_COLUMN], errors="coerce")
    out[LABEL_COLUMN] = pd.to_numeric(out[LABEL_COLUMN], errors="coerce")
    out[COUNT_COLUMN] = pd.to_numeric(out[COUNT_COLUMN], errors="coerce")
    if out[["ID", GROUP_COLUMN, LABEL_COLUMN, COUNT_COLUMN]].isna().any().any():
        raise ValueError("Subject manifest contains missing or non-numeric required values")
    if out["ID"].duplicated().any():
        examples = out.loc[out["ID"].duplicated(), "ID"].head(5).tolist()
        raise ValueError(f"Subject manifest contains duplicate IDs, examples: {examples}")
    if not out[GROUP_COLUMN].isin([0, 1]).all():
        raise ValueError(f"{GROUP_COLUMN} must contain only 0 for non-TB and 1 for TB")
    if not out[LABEL_COLUMN].isin([0, 1]).all():
        raise ValueError(f"{LABEL_COLUMN} must contain only 0 for non-TB and 1 for TB")
    if not out[GROUP_COLUMN].astype(int).equals(out[LABEL_COLUMN].astype(int)):
        raise ValueError(f"{GROUP_COLUMN} and {LABEL_COLUMN} disagree")
    if not np.isfinite(out[COUNT_COLUMN].to_numpy(dtype=float)).all():
        raise ValueError(f"{COUNT_COLUMN} contains non-finite values")
    if (out[COUNT_COLUMN] <= 0).any():
        raise ValueError(f"{COUNT_COLUMN} must be positive for the log y-axis panel")

    out[GROUP_COLUMN] = out[GROUP_COLUMN].astype(int)
    out[LABEL_COLUMN] = out[LABEL_COLUMN].astype(int)
    out["group"] = np.where(out[GROUP_COLUMN].eq(1), "TB", "non-TB")
    out["log10_cough_count"] = np.log10(out[COUNT_COLUMN].to_numpy(dtype=float))
    return out


def _load_statistical_tests(run_root: Path) -> pd.DataFrame:
    path = run_root / STAT_DIR / "statistical_tests.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Statistical tests file not found: {path}")
    df = pd.read_csv(path)
    _require_columns(df, ("test", "role", "p_value"), path.name)
    return df


def _load_predictions(run_root: Path) -> pd.DataFrame:
    path = run_root / SUBJECT_RUN_DIR / "all_test_predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Test predictions not found: {path}")
    df = pd.read_csv(path)
    _require_columns(df, ("model_name", LABEL_COLUMN, PREDICTION_COLUMN), path.name)

    out = df.copy()
    out[LABEL_COLUMN] = pd.to_numeric(out[LABEL_COLUMN], errors="coerce")
    out[PREDICTION_COLUMN] = pd.to_numeric(out[PREDICTION_COLUMN], errors="coerce")
    if out[[LABEL_COLUMN, PREDICTION_COLUMN]].isna().any().any():
        raise ValueError("Test predictions contain missing or non-numeric y_true/p_hat")
    if not out[LABEL_COLUMN].isin([0, 1]).all():
        raise ValueError(f"{LABEL_COLUMN} must contain only 0 and 1")
    if not np.isfinite(out[PREDICTION_COLUMN].to_numpy(dtype=float)).all():
        raise ValueError(f"{PREDICTION_COLUMN} contains non-finite values")
    if ((out[PREDICTION_COLUMN] < 0) | (out[PREDICTION_COLUMN] > 1)).any():
        raise ValueError(f"{PREDICTION_COLUMN} must be in [0, 1]")
    return out


def _p_value_text(p_value: float) -> str:
    if p_value < 0.001:
        return f"p = {p_value:.2e}"
    return f"p = {p_value:.3f}"


def _save_figure(fig: plt.Figure, base_path: Path) -> dict[str, Path]:
    paths = {
        "svg": base_path.with_suffix(".svg"),
        "pdf": base_path.with_suffix(".pdf"),
        "tiff": base_path.with_suffix(".tiff"),
        "png": base_path.with_suffix(".png"),
    }
    fig.savefig(paths["svg"], bbox_inches="tight")
    fig.savefig(paths["pdf"], bbox_inches="tight")
    fig.savefig(paths["tiff"], dpi=600, bbox_inches="tight")
    fig.savefig(paths["png"], dpi=300, bbox_inches="tight")
    return paths


def _plot_panel_a(
    subjects: pd.DataFrame,
    tests: pd.DataFrame,
    output_dir: Path,
) -> tuple[dict[str, Path], pd.DataFrame, Mapping[str, object]]:
    primary = tests.loc[tests["role"].eq("primary")]
    p_value = float(primary.iloc[0]["p_value"]) if not primary.empty else np.nan

    plot_data = [
        subjects.loc[subjects["group"].eq(group), COUNT_COLUMN].to_numpy(dtype=float)
        for group in GROUP_ORDER
    ]

    fig, ax = plt.subplots(figsize=(3.15, 3.2))
    box = ax.boxplot(
        plot_data,
        positions=np.arange(1, len(GROUP_ORDER) + 1),
        widths=0.46,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "white", "edgecolor": "#3F3F46", "linewidth": 0.9},
        medianprops={"color": "#3F3F46", "linewidth": 1.2},
        whiskerprops={"color": "#3F3F46", "linewidth": 0.9},
        capprops={"color": "#3F3F46", "linewidth": 0.9},
    )
    for patch in box["boxes"]:
        patch.set_alpha(0.95)

    for index, (group, values) in enumerate(zip(GROUP_ORDER, plot_data), start=1):
        jitter = np.linspace(-0.08, 0.08, values.size)
        ax.scatter(
            np.full(values.size, index) + jitter,
            values,
            s=13,
            color=GROUP_COLORS[group],
            alpha=0.68,
            linewidths=0,
            zorder=3,
        )
        label_y = np.nanquantile(values, 0.95) * 1.12
        ax.text(
            index,
            label_y,
            rf"$N = {values.size}$",
            ha="center",
            va="bottom",
            fontsize=7,
            fontstyle="italic",
        )

    y_min = min(values.min() for values in plot_data)
    y_max = max(values.max() for values in plot_data)
    ax.set_yscale("log", base=10)
    ax.set_ylim(y_min * 0.65, y_max * 1.85)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_xticks(np.arange(1, len(GROUP_ORDER) + 1), GROUP_ORDER)
    ax.set_ylabel("Cough count/subject (log10 scale)")
    ax.set_xlabel("")
    ax.grid(axis="y", which="major", color="#D4D4D8", linewidth=0.7)
    ax.grid(axis="y", which="minor", color="#E4E4E7", linewidth=0.35, alpha=0.45)
    ax.text(
        0.02,
        0.98,
        "a",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        fontweight="bold",
    )
    if np.isfinite(p_value):
        ax.text(
            0.98,
            0.98,
            _p_value_text(p_value),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7,
        )
    fig.tight_layout(pad=0.6)

    figure_paths = _save_figure(fig, output_dir / "panel_a_cough_count_tb_vs_non_tb")
    plt.close(fig)

    source = subjects[["ID", "group", GROUP_COLUMN, COUNT_COLUMN, "log10_cough_count"]].copy()
    source_path = output_dir / "panel_a_cough_count_tb_vs_non_tb_source.csv"
    source.to_csv(source_path, index=False)

    summary = {
        group: {
            "n": int(values.size),
            "median": float(np.median(values)),
            "q1": float(np.quantile(values, 0.25)),
            "q3": float(np.quantile(values, 0.75)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
        for group, values in zip(GROUP_ORDER, plot_data)
    }
    summary["mann_whitney_p_value"] = p_value
    return figure_paths, source, summary


def _roc_source(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name in MODEL_ORDER:
        group = predictions.loc[predictions["model_name"].eq(model_name)].copy()
        if group.empty:
            raise ValueError(f"No test predictions for model: {model_name}")
        y_true = group[LABEL_COLUMN].to_numpy(dtype=int)
        p_hat = group[PREDICTION_COLUMN].to_numpy(dtype=float)
        if np.unique(y_true).size != 2:
            raise ValueError(f"ROC requires both classes for model: {model_name}")
        fpr, tpr, _ = roc_curve(y_true, p_hat)
        auc_value = roc_auc_score(y_true, p_hat)
        rows.extend(
            {
                "panel": "roc",
                "feature_type": "longitudinal_cough_count",
                "model_name": model_name,
                "model_display": MODEL_DISPLAY[model_name],
                "x": float(x_value),
                "y": float(y_value),
                "pooled_auc": float(auc_value),
                "n_predictions": int(group.shape[0]),
                "n_subjects": int(group["ID"].nunique()) if "ID" in group.columns else np.nan,
            }
            for x_value, y_value in zip(fpr, tpr)
        )
    return pd.DataFrame(rows)


def _plot_panel_b(
    predictions: pd.DataFrame,
    output_dir: Path,
) -> tuple[dict[str, Path], pd.DataFrame, Mapping[str, object]]:
    source = _roc_source(predictions)

    fig, ax = plt.subplots(figsize=(3.45, 3.25))
    for model_name in MODEL_ORDER:
        curve = source.loc[source["model_name"].eq(model_name)]
        auc_value = float(curve["pooled_auc"].iloc[0])
        ax.plot(
            curve["x"],
            curve["y"],
            color=MODEL_COLORS[model_name],
            linewidth=1.7,
            label=f"{MODEL_DISPLAY[model_name]} (AUC {auc_value:.3f})",
        )

    ax.plot([0, 1], [0, 1], color="#B8B8B8", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves")
    ax.legend(loc="lower right", fontsize=5.7, handlelength=1.5)
    ax.text(
        0.02,
        0.98,
        "b",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        fontweight="bold",
    )
    fig.tight_layout(pad=0.6)

    figure_paths = _save_figure(fig, output_dir / "panel_b_cough_count_classifier_roc")
    plt.close(fig)

    source_path = output_dir / "panel_b_cough_count_classifier_roc_source.csv"
    source.to_csv(source_path, index=False)
    summary = {
        model_name: {
            "pooled_auc": float(source.loc[source["model_name"].eq(model_name), "pooled_auc"].iloc[0]),
            "n_predictions": int(source.loc[source["model_name"].eq(model_name), "n_predictions"].iloc[0]),
            "n_subjects": int(source.loc[source["model_name"].eq(model_name), "n_subjects"].iloc[0]),
        }
        for model_name in MODEL_ORDER
    }
    return figure_paths, source, summary


def _write_qa_notes(
    output_path: Path,
    *,
    run_root: Path,
    panel_a_summary: Mapping[str, object],
    panel_b_summary: Mapping[str, object],
) -> None:
    lines = [
        "# Cough count publication figure QA notes",
        "",
        "## Figure contract",
        "",
        "- Core conclusion: TB subjects have higher subject-level cough counts than non-TB subjects, and cough count alone provides modest TB/non-TB discrimination.",
        "- Archetype: quantitative grid delivered as two separate single-panel figures.",
        "- Backend: Python/matplotlib only.",
        "- Unit for panel a: one row per subject.",
        "- Unit for panel b: pooled subject-level test predictions, one row per subject per classifier.",
        "- Log axis guard: all cough counts must be positive before plotting on the log10 y axis.",
        "- Source-data files: panel-specific CSV files saved in this folder.",
        "",
        "## Input files",
        "",
        f"- Subject manifest: `{run_root / SUBJECT_RUN_DIR / 'subject_manifest.csv'}`",
        f"- Statistical tests: `{run_root / STAT_DIR / 'statistical_tests.csv'}`",
        f"- Test predictions: `{run_root / SUBJECT_RUN_DIR / 'all_test_predictions.csv'}`",
        "",
        "## Panel a summary",
        "",
        f"```json\n{json.dumps(panel_a_summary, indent=2)}\n```",
        "",
        "## Panel b summary",
        "",
        f"```json\n{json.dumps(panel_b_summary, indent=2)}\n```",
        "",
    ]
    output_path.write_text("\n".join(lines))


def create_figures(
    *,
    run_root: Path,
    output_dir: Path,
) -> dict[str, Path]:
    run_root = Path(run_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _apply_style()

    subjects = _load_subject_manifest(run_root)
    tests = _load_statistical_tests(run_root)
    predictions = _load_predictions(run_root)

    panel_a_paths, _, panel_a_summary = _plot_panel_a(subjects, tests, output_dir)
    panel_b_paths, _, panel_b_summary = _plot_panel_b(predictions, output_dir)

    summary_path = output_dir / "cough_count_publication_figure_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "seed": SEED,
                "panel_a": panel_a_summary,
                "panel_b": panel_b_summary,
            },
            indent=2,
        )
    )
    qa_notes = output_dir / "cough_count_publication_figure_qa_notes.md"
    _write_qa_notes(
        qa_notes,
        run_root=run_root,
        panel_a_summary=panel_a_summary,
        panel_b_summary=panel_b_summary,
    )

    return {
        "panel_a_svg": panel_a_paths["svg"],
        "panel_a_pdf": panel_a_paths["pdf"],
        "panel_a_tiff": panel_a_paths["tiff"],
        "panel_a_png": panel_a_paths["png"],
        "panel_a_source": output_dir / "panel_a_cough_count_tb_vs_non_tb_source.csv",
        "panel_b_svg": panel_b_paths["svg"],
        "panel_b_pdf": panel_b_paths["pdf"],
        "panel_b_tiff": panel_b_paths["tiff"],
        "panel_b_png": panel_b_paths["png"],
        "panel_b_source": output_dir / "panel_b_cough_count_classifier_roc_source.csv",
        "summary_json": summary_path,
        "qa_notes": qa_notes,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create subject-level cough-count TB/non-TB publication panels."
    )
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_paths = create_figures(run_root=args.run_root, output_dir=args.output_dir)
    for name, path in output_paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
