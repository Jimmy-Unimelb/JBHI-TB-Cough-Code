#!/usr/bin/env python3
"""Plot T1/T3 paired Wilcoxon AUROC comparisons for cough-type tasks."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd



PAIRED_AUC_OUTPUT_STEM = "t1_t3_wilcoxon_paired_auc_composite"
OUTPUT_FORMATS = ("png", "pdf", "svg")

PANEL_ORDER = ("A", "B", "C", "D")
PANEL_TITLES = {
    "A": "Matched cough-type performance",
    "B": "Training cough-type effects on fixed test sets",
    "C": "Cross-cough transfer within cohorts",
    "D": "Performance shift from T1 to T3",
}

PLOT_COMPARISONS = [
    {
        "panel": "A",
        "comparison_id": "T1_within_01",
        "paired_label": "T1\nSo→So vs Lo→Lo",
        "x_order": 1,
    },
    {
        "panel": "A",
        "comparison_id": "T3_within_01",
        "paired_label": "T3\nSo→So vs Lo→Lo",
        "x_order": 2,
    },
    {
        "panel": "B",
        "comparison_id": "T1_within_05",
        "paired_label": "T1\nSo→So vs Lo→So",
        "x_order": 1,
    },
    {
        "panel": "B",
        "comparison_id": "T1_within_06",
        "paired_label": "T1\nLo→Lo vs So→Lo",
        "x_order": 2,
    },
    {
        "panel": "B",
        "comparison_id": "T3_within_05",
        "paired_label": "T3\nSo→So vs Lo→So",
        "x_order": 3,
    },
    {
        "panel": "B",
        "comparison_id": "T3_within_06",
        "paired_label": "T3\nLo→Lo vs So→Lo",
        "x_order": 4,
    },
    {
        "panel": "C",
        "comparison_id": "T1_within_02",
        "paired_label": "T1\nSo→So vs So→Lo",
        "x_order": 1,
    },
    {
        "panel": "C",
        "comparison_id": "T1_within_03",
        "paired_label": "T1\nLo→Lo vs Lo→So",
        "x_order": 2,
    },
    {
        "panel": "C",
        "comparison_id": "T1_within_04",
        "paired_label": "T1\nSo→Lo vs Lo→So",
        "x_order": 3,
    },
    {
        "panel": "C",
        "comparison_id": "T3_within_02",
        "paired_label": "T3\nSo→So vs So→Lo",
        "x_order": 4,
    },
    {
        "panel": "C",
        "comparison_id": "T3_within_03",
        "paired_label": "T3\nLo→Lo vs Lo→So",
        "x_order": 5,
    },
    {
        "panel": "C",
        "comparison_id": "T3_within_04",
        "paired_label": "T3\nSo→Lo vs Lo→So",
        "x_order": 6,
    },
    {
        "panel": "D",
        "comparison_id": "T1_reference_02",
        "paired_label": "So→So\nT1 vs T3",
        "x_order": 1,
    },
    {
        "panel": "D",
        "comparison_id": "T1_reference_04",
        "paired_label": "So→Lo\nT1 vs T3",
        "x_order": 2,
    },
    {
        "panel": "D",
        "comparison_id": "T1_reference_06",
        "paired_label": "Lo→Lo\nT1 vs T3",
        "x_order": 3,
    },
    {
        "panel": "D",
        "comparison_id": "T1_reference_08",
        "paired_label": "Lo→So\nT1 vs T3",
        "x_order": 4,
    },
]

PANEL_COLORS = {
    "A": "#234F7D",
    "B": "#008C8C",
    "C": "#D55E00",
    "D": "#6B5B95",
}


def apply_publication_style() -> None:
    """Apply compact Matplotlib settings with editable vector text."""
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


def format_q_value(value: float) -> str:
    if pd.isna(value):
        return "q=NA"
    if value < 0.001:
        return "q<0.001"
    return f"q={value:.3f}"


def significance_label(value: float) -> str:
    if pd.isna(value):
        return ""
    if value < 0.001:
        return "***"
    if value < 0.01:
        return "**"
    if value < 0.05:
        return "*"
    return "ns"


def load_plot_data(workbook_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load selected Wilcoxon summary rows and paired deltas."""
    if not workbook_path.is_file():
        raise FileNotFoundError(f"Required workbook not found: {workbook_path}")

    summary = pd.read_excel(workbook_path, sheet_name="Wilcoxon_summary")
    paired = pd.read_excel(workbook_path, sheet_name="Paired_values")
    required_summary = {
        "comparison_id",
        "left_condition",
        "right_condition",
        "median_delta_AUROC",
        "delta_Q1_AUROC",
        "delta_Q3_AUROC",
        "BH_FDR_q_value",
    }
    required_paired = {
        "comparison_id",
        "feature",
        "model",
        "left_AUROC",
        "right_AUROC",
        "delta_AUROC",
    }
    missing_summary = required_summary.difference(summary.columns)
    missing_paired = required_paired.difference(paired.columns)
    if missing_summary:
        raise ValueError(f"Wilcoxon_summary missing columns: {sorted(missing_summary)}")
    if missing_paired:
        raise ValueError(f"Paired_values missing columns: {sorted(missing_paired)}")

    config = pd.DataFrame(PLOT_COMPARISONS)
    selected_ids = set(config["comparison_id"])
    missing_ids = selected_ids.difference(set(summary["comparison_id"]))
    if missing_ids:
        raise ValueError(f"Missing selected comparison IDs: {sorted(missing_ids)}")

    summary = config.merge(summary, on="comparison_id", how="left", validate="one_to_one")
    paired = config.merge(paired, on="comparison_id", how="left", validate="one_to_many")

    counts = paired.groupby("comparison_id")["delta_AUROC"].count()
    bad_counts = counts[counts != 16]
    if not bad_counts.empty:
        raise ValueError(f"Expected 16 paired rows per comparison, got: {bad_counts.to_dict()}")

    return summary.sort_values(["panel", "x_order"]), paired.sort_values(
        ["panel", "x_order", "feature", "model"]
    )


def draw_paired_auc_panel(
    ax: plt.Axes,
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    panel: str,
    *,
    show_ylabel: bool,
) -> None:
    panel_summary = summary.loc[summary["panel"] == panel].sort_values("x_order")
    panel_paired = paired.loc[paired["panel"] == panel].sort_values(["x_order", "feature", "model"])
    y_low = max(0.0, float(paired[["left_AUROC", "right_AUROC"]].min().min()) - 0.05)
    y_high = min(1.08, float(paired[["left_AUROC", "right_AUROC"]].max().max()) + 0.12)
    color = PANEL_COLORS[panel]
    half_width = 0.15
    x_positions = np.arange(1, len(panel_summary) + 1, dtype=float)
    if len(panel_summary) == 2:
        x_positions = np.array([1.25, 1.75], dtype=float)

    for x_index, row in zip(x_positions, panel_summary.itertuples(index=False)):
        comparison_values = panel_paired.loc[panel_paired["comparison_id"] == row.comparison_id]
        x_left = x_index - half_width
        x_right = x_index + half_width
        left_values = comparison_values["left_AUROC"].to_numpy(dtype=float)
        right_values = comparison_values["right_AUROC"].to_numpy(dtype=float)

        for _, value_row in comparison_values.iterrows():
            ax.plot(
                [x_left, x_right],
                [value_row["left_AUROC"], value_row["right_AUROC"]],
                color="#BDBDBD",
                linewidth=0.8,
                alpha=0.65,
                zorder=1,
            )

        left_q1, left_median, left_q3 = np.percentile(left_values, [25, 50, 75])
        right_q1, right_median, right_q3 = np.percentile(right_values, [25, 50, 75])
        ax.fill_between(
            [x_left, x_right],
            [left_q1, right_q1],
            [left_q3, right_q3],
            color=color,
            alpha=0.18,
            linewidth=0,
            zorder=2,
        )
        ax.vlines([x_left, x_right], [left_q1, right_q1], [left_q3, right_q3], color=color, linewidth=1.3, alpha=0.85, zorder=3)
        ax.plot(
            [x_left, x_right],
            [left_median, right_median],
            color=color,
            linewidth=2.4,
            marker="o",
            markersize=4.8,
            solid_capstyle="round",
            zorder=4,
        )
        ax.scatter(
            np.repeat([x_left, x_right], len(comparison_values)),
            np.r_[left_values, right_values],
            s=9,
            color="#BDBDBD",
            alpha=0.45,
            linewidths=0,
            zorder=2.5,
        )
        ax.text(
            x_index,
            y_high - 0.025,
            f"{format_q_value(row.BH_FDR_q_value)}\n{significance_label(row.BH_FDR_q_value)}",
            ha="center",
            va="top",
            fontsize=6.1,
            color="#262626",
            linespacing=1.15,
        )

    ax.set_title(PANEL_TITLES[panel], loc="left", fontsize=9, fontweight="bold", pad=8)
    ax.set_xticks(x_positions)
    label_size = 5.0 if len(panel_summary) > 4 else 6.0
    labels = panel_summary["paired_label"].tolist()
    if len(panel_summary) > 4:
        labels = [label.replace(" vs ", "\nvs ") for label in labels]
    ax.set_xticklabels(labels, fontsize=label_size)
    if len(panel_summary) == 2:
        ax.set_xlim(0.75, 2.25)
    ax.set_ylim(y_low, y_high)
    ax.set_yticks(np.arange(np.ceil(y_low * 10) / 10, min(1.0, y_high) + 0.001, 0.1))
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.7)
    data_max = float(paired[["left_AUROC", "right_AUROC"]].max().max())
    for tick, gridline in zip(ax.get_yticks(), ax.get_ygridlines()):
        gridline.set_visible(tick <= data_max + 0.015)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", pad=2)
    if show_ylabel:
        ax.set_ylabel("AUROC")
    else:
        ax.set_ylabel("")


def plot_paired_auc_composite(summary: pd.DataFrame, paired: pd.DataFrame, output_dir: Path) -> None:
    apply_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.7), constrained_layout=False)
    axes_flat = axes.ravel()
    for index, panel in enumerate(PANEL_ORDER):
        draw_paired_auc_panel(
            axes_flat[index],
            summary,
            paired,
            panel,
            show_ylabel=index % 2 == 0,
        )
        axes_flat[index].text(
            -0.10,
            1.10,
            panel.lower(),
            transform=axes_flat[index].transAxes,
            fontsize=10,
            fontweight="bold",
            ha="left",
            va="top",
        )

    fig.subplots_adjust(left=0.07, right=0.985, top=0.93, bottom=0.14, hspace=0.42, wspace=0.20)

    for output_format in OUTPUT_FORMATS:
        path = output_dir / f"{PAIRED_AUC_OUTPUT_STEM}.{output_format}"
        fig.savefig(path, dpi=600 if output_format == "png" else None)
        logging.info("Saved %s", path)
    plt.close(fig)


def write_source_data(summary: pd.DataFrame, paired: pd.DataFrame, output_dir: Path) -> None:
    summary_columns = [
        "panel",
        "paired_label",
        "comparison_id",
        "left_condition",
        "right_condition",
        "n_paired_comparisons",
        "mean_delta_AUROC",
        "median_delta_AUROC",
        "delta_Q1_AUROC",
        "delta_Q3_AUROC",
        "IQR_delta_AUROC",
        "p_value_two_sided",
        "BH_FDR_q_value",
        "direction",
        "brief_interpretation",
    ]
    paired_columns = [
        "panel",
        "paired_label",
        "comparison_id",
        "left_condition",
        "right_condition",
        "feature",
        "model",
        "left_AUROC",
        "right_AUROC",
        "delta_AUROC",
    ]
    summary.loc[:, summary_columns].to_csv(
        output_dir / f"{PAIRED_AUC_OUTPUT_STEM}_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    paired.loc[:, paired_columns].to_csv(
        output_dir / f"{PAIRED_AUC_OUTPUT_STEM}_paired_values.csv",
        index=False,
        encoding="utf-8-sig",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=args.output_dir / f"{PAIRED_AUC_OUTPUT_STEM}.log",
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger().addHandler(logging.StreamHandler())

    summary, paired = load_plot_data(args.workbook)
    write_source_data(summary, paired, args.output_dir)
    plot_paired_auc_composite(summary, paired, args.output_dir)
    logging.info("Selected comparisons: %d", len(summary))
    logging.info("Paired rows: %d", len(paired))


if __name__ == "__main__":
    main()
