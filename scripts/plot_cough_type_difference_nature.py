#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RANK_BISERIAL_COLUMN = "Rank-biserial effect size (Solicited - Longitudinal)"
COHENS_DZ_COLUMN = "Cohen's dz"
EFFECT_SIZE_COLUMN = "effect_size"

CATEGORY_ORDER = [
    "MFCC",
    "Delta MFCC",
    "Delta-delta MFCC",
    "Spectral",
    "Zero-crossing rate",
]

CATEGORY_PALETTE = {
    "MFCC": "#4C78A8",
    "Delta MFCC": "#72B7B2",
    "Delta-delta MFCC": "#8E6BBE",
    "Spectral": "#ECA14A",
    "Zero-crossing rate": "#C44E52",
}

CATEGORY_DISPLAY_LABELS = {
    "MFCC": "MFCC",
    "Delta MFCC": "Δ MFCC",
    "Delta-delta MFCC": "ΔΔ MFCC",
    "Spectral": "Spectral",
    "Zero-crossing rate": "Zero-crossing rate",
}

NEUTRAL = "#7F7F7F"
TEXT = "#202020"
GRID = "#D8D8D8"
VOLCANO_NONSIGNIFICANT_COLOR = "#CFCFCF"
COMPOSITE_LEGEND_ANCHOR = (0.54, 0.900)
COMPOSITE_SUBPLOTS_TOP = 0.80
COMPOSITE_SUMMARY_TEXT = None
VOLCANO_FIGURE_LEGEND_ANCHOR = (0.84, 0.42)
VOLCANO_LEGEND_NCOL = 1
VOLCANO_SUBPLOTS_BOTTOM = 0.16
VOLCANO_SUBPLOTS_RIGHT = 0.78
VOLCANO_LABEL_BBOX = None
VOLCANO_LABEL_POSITIONS = {
    "mfcc_1_std": (1.20, 68.0, "left"),
    "delta2_mfcc_1_std": (1.20, 64.5, "left"),
    "zcr_std": (1.08, 59.5, "left"),
    "delta_mfcc_1_std": (1.24, 57.0, "left"),
    "rolloff95_mean": (1.20, 52.0, "left"),
    "mfcc_2_mean": (-0.67, 55.0, "left"),
    "mfcc_4_mean": (-0.52, 20.0, "right"),
    "delta2_mfcc_1_mean": (-0.52, 16.6, "right"),
    "delta2_mfcc_3_mean": (-0.52, 13.2, "right"),
    "mfcc_3_std": (-0.52, 9.8, "right"),
    "delta_mfcc_5_mean": (-0.38, 4.5, "right"),
}


def set_nature_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "axes.edgecolor": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "legend.frameon": False,
        }
    )


def build_output_paths(base_dir: Path) -> dict[str, Path]:
    return {
        "forest_png": base_dir / "solicited_vs_longitudinal_forest_plot_top_features.png",
        "forest_pdf": base_dir / "solicited_vs_longitudinal_forest_plot_top_features.pdf",
        "forest_svg": base_dir / "solicited_vs_longitudinal_forest_plot_top_features.svg",
        "forest_tiff": base_dir / "solicited_vs_longitudinal_forest_plot_top_features.tiff",
        "volcano_png": base_dir / "solicited_vs_longitudinal_volcano_plot.png",
        "volcano_pdf": base_dir / "solicited_vs_longitudinal_volcano_plot.pdf",
        "volcano_svg": base_dir / "solicited_vs_longitudinal_volcano_plot.svg",
        "volcano_tiff": base_dir / "solicited_vs_longitudinal_volcano_plot.tiff",
        "composite_png": base_dir / "cough_type_difference_nature_composite.png",
        "composite_pdf": base_dir / "cough_type_difference_nature_composite.pdf",
        "composite_svg": base_dir / "cough_type_difference_nature_composite.svg",
        "composite_tiff": base_dir / "cough_type_difference_nature_composite.tiff",
        "source_data": base_dir / "cough_type_difference_nature_source_data.csv",
    }


def feature_label(feature: str) -> str:
    label = feature.replace("delta2_", "ΔΔ ")
    label = label.replace("delta_", "Δ ")
    label = label.replace("mfcc", "MFCC")
    label = label.replace("zcr", "ZCR")
    label = label.replace("spec_entropy", "Spectral entropy")
    label = label.replace("rolloff", "Rolloff ")
    label = label.replace("_", " ")
    label = label.replace(" std", " SD")
    return " ".join(label.split())


def normalize_feature_name(feature: object) -> str:
    return str(feature).replace("Δ2_", "delta2_").replace("Δ_", "delta_")


def normalize_feature_category(category: object) -> str:
    return (
        str(category)
        .replace("Δ-Δ MFCC", "Delta-delta MFCC")
        .replace("ΔΔ MFCC", "Delta-delta MFCC")
        .replace("Δ MFCC", "Delta MFCC")
    )


def prepare_plot_fields(table: pd.DataFrame) -> pd.DataFrame:
    required = {
        "Feature",
        "Feature category",
        "n pairs",
        "FDR q value",
    }
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if RANK_BISERIAL_COLUMN in table.columns:
        effect_size_source = RANK_BISERIAL_COLUMN
        effect_size_label = "rank_biserial"
    elif COHENS_DZ_COLUMN in table.columns:
        effect_size_source = COHENS_DZ_COLUMN
        effect_size_label = "cohens_dz"
    else:
        raise ValueError(
            f"Missing required effect-size column: {RANK_BISERIAL_COLUMN} "
            f"or {COHENS_DZ_COLUMN}"
        )

    result = table.copy()
    result["Feature"] = result["Feature"].map(normalize_feature_name)
    result["Feature category"] = result["Feature category"].map(normalize_feature_category)
    result[EFFECT_SIZE_COLUMN] = pd.to_numeric(
        result[effect_size_source],
        errors="coerce",
    )
    result["effect_size_source"] = effect_size_label
    result["FDR q value"] = pd.to_numeric(result["FDR q value"], errors="coerce")
    result["n pairs"] = pd.to_numeric(result["n pairs"], errors="coerce")
    result["is_fdr_significant"] = result["FDR q value"] < 0.05
    q_values = result["FDR q value"].clip(lower=np.nextafter(0, 1))
    result["neg_log10_fdr_q"] = -np.log10(q_values)
    result["abs_effect_size"] = result[EFFECT_SIZE_COLUMN].abs()
    result["effect_direction"] = np.where(
        result[EFFECT_SIZE_COLUMN] >= 0,
        "Solicited higher",
        "Longitudinal higher",
    )
    result["feature_label"] = result["Feature"].map(feature_label)
    result["category_order"] = result["Feature category"].map(
        {name: index for index, name in enumerate(CATEGORY_ORDER)}
    )
    return result.sort_values(["category_order", "Feature"]).reset_index(drop=True)


def load_source_data(input_path: Path) -> pd.DataFrame:
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing paired-test CSV: {input_path}")
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return prepare_plot_fields(pd.read_csv(input_path, encoding=encoding))
        except UnicodeDecodeError:
            continue
    return prepare_plot_fields(pd.read_csv(input_path))


def select_top_effects(table: pd.DataFrame, per_direction: int = 8) -> pd.DataFrame:
    negative = (
        table[table[EFFECT_SIZE_COLUMN] < 0]
        .sort_values(EFFECT_SIZE_COLUMN)
        .head(per_direction)
    )
    positive = (
        table[table[EFFECT_SIZE_COLUMN] > 0]
        .sort_values(EFFECT_SIZE_COLUMN, ascending=False)
        .head(per_direction)
    )
    return (
        pd.concat([negative, positive], ignore_index=True)
        .sort_values(EFFECT_SIZE_COLUMN)
        .reset_index(drop=True)
    )


def effect_size_axis_label(table: pd.DataFrame) -> str:
    source = table["effect_size_source"].dropna()
    if not source.empty and source.iloc[0] == "rank_biserial":
        return "Rank-biserial effect size (solicited - longitudinal)"
    return "Paired Cohen's dz (solicited - longitudinal)"


def save_pub_figure(fig: mpl.figure.Figure, paths: list[Path]) -> None:
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() in {".png", ".tiff", ".tif"}:
            fig.savefig(path, dpi=600, bbox_inches="tight")
        else:
            fig.savefig(path, bbox_inches="tight")


def add_panel_label(ax: mpl.axes.Axes, label: str) -> None:
    ax.text(
        -0.11,
        1.05,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        fontweight="bold",
    )


def plot_category_overview(ax: mpl.axes.Axes, table: pd.DataFrame) -> None:
    rng = np.random.default_rng(76)
    category_positions = {category: index for index, category in enumerate(CATEGORY_ORDER)}
    for category in CATEGORY_ORDER:
        subset = table[table["Feature category"] == category]
        y = np.full(len(subset), category_positions[category], dtype=float)
        y += rng.normal(0, 0.055, len(subset))
        ax.scatter(
            subset[EFFECT_SIZE_COLUMN],
            y,
            s=np.where(subset["is_fdr_significant"], 18, 12),
            color=CATEGORY_PALETTE[category],
            edgecolor="white",
            linewidth=0.35,
            alpha=np.where(subset["is_fdr_significant"], 0.92, 0.35),
            label=category,
            zorder=3,
        )
    ax.axvline(0, color="#333333", linewidth=0.8, linestyle="--", zorder=1)
    ax.axvline(-0.5, color=GRID, linewidth=0.6, linestyle=":", zorder=1)
    ax.axvline(0.5, color=GRID, linewidth=0.6, linestyle=":", zorder=1)
    ax.set_yticks(range(len(CATEGORY_ORDER)))
    ax.set_yticklabels(CATEGORY_ORDER)
    ax.set_xlabel(effect_size_axis_label(table))
    ax.set_title("All handcrafted features", loc="left", fontsize=8, pad=6)
    ax.grid(axis="x", color=GRID, linewidth=0.5, alpha=0.8)
    ax.set_axisbelow(True)


def plot_standardized_effects(ax: mpl.axes.Axes, selected: pd.DataFrame) -> None:
    y = np.arange(len(selected))
    colors = selected["Feature category"].map(CATEGORY_PALETTE).fillna(NEUTRAL)
    ax.hlines(y, 0, selected[EFFECT_SIZE_COLUMN], color=colors, linewidth=1.2, alpha=0.85)
    ax.scatter(
        selected[EFFECT_SIZE_COLUMN],
        y,
        s=28,
        color=colors,
        edgecolor="white",
        linewidth=0.45,
        zorder=3,
    )
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(selected["feature_label"], fontsize=6.5)
    ax.set_xlabel(effect_size_axis_label(selected))
    ax.set_title("Largest standardized paired effects", loc="left", fontsize=8, pad=6)
    ax.grid(axis="x", color=GRID, linewidth=0.5, alpha=0.8)
    ax.set_axisbelow(True)


def _volcano_labels(table: pd.DataFrame, per_direction: int = 5) -> pd.DataFrame:
    significant = table[table["is_fdr_significant"]].copy()
    top_negative = significant[significant[EFFECT_SIZE_COLUMN] < 0].nlargest(
        per_direction,
        "abs_effect_size",
    )
    top_positive = significant[significant[EFFECT_SIZE_COLUMN] > 0].nlargest(
        per_direction,
        "abs_effect_size",
    )
    selected = pd.concat([top_negative, top_positive]).drop_duplicates("Feature")
    return selected.sort_values([EFFECT_SIZE_COLUMN], ascending=True).reset_index(drop=True)


def volcano_point_color(row: pd.Series) -> str:
    if bool(row["is_fdr_significant"]):
        return CATEGORY_PALETTE.get(row["Feature category"], NEUTRAL)
    return VOLCANO_NONSIGNIFICANT_COLOR


def plot_volcano(ax: mpl.axes.Axes, table: pd.DataFrame, annotate: bool = True) -> None:
    nonsignificant = table[~table["is_fdr_significant"]]
    ax.scatter(
        nonsignificant[EFFECT_SIZE_COLUMN],
        nonsignificant["neg_log10_fdr_q"],
        s=13,
        color=VOLCANO_NONSIGNIFICANT_COLOR,
        edgecolor="white",
        linewidth=0.35,
        alpha=0.55,
        zorder=2,
    )
    for category in CATEGORY_ORDER:
        subset = table[
            (table["Feature category"] == category) & table["is_fdr_significant"]
        ]
        ax.scatter(
            subset[EFFECT_SIZE_COLUMN],
            subset["neg_log10_fdr_q"],
            s=20,
            color=CATEGORY_PALETTE[category],
            edgecolor="white",
            linewidth=0.35,
            alpha=0.9,
            zorder=3,
        )
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.axvline(-0.5, color=GRID, linewidth=0.6, linestyle=":")
    ax.axvline(0.5, color=GRID, linewidth=0.6, linestyle=":")
    ax.axhline(-np.log10(0.05), color="#333333", linewidth=0.8, linestyle="--")
    if annotate:
        label_table = _volcano_labels(table)
        for index, (_, row) in enumerate(label_table.iterrows()):
            x = row[EFFECT_SIZE_COLUMN]
            y = row["neg_log10_fdr_q"]
            if row["Feature"] in VOLCANO_LABEL_POSITIONS:
                text_x, text_y, align = VOLCANO_LABEL_POSITIONS[row["Feature"]]
            else:
                text_x = x + (0.065 if x >= 0 else -0.065)
                text_y = y + ((index % 3) - 1) * 2.5
                align = "left" if x >= 0 else "right"
            ax.annotate(
                row["feature_label"],
                xy=(x, y),
                xytext=(text_x, text_y),
                ha=align,
                va="center",
                fontsize=6.2,
                bbox=VOLCANO_LABEL_BBOX,
                arrowprops={
                    "arrowstyle": "-",
                    "linewidth": 0.45,
                    "color": "#666666",
                    "alpha": 0.72,
                    "shrinkA": 4,
                    "shrinkB": 2,
                },
            )
    ax.set_xlabel(effect_size_axis_label(table))
    ax.set_ylabel("-log10(BH-FDR q value)")
    ax.set_title(
        "Acquisition-mode differences in handcrafted acoustic features",
        loc="left",
        fontsize=8,
        fontweight="bold",
        pad=6,
    )
    ax.set_xlim(-0.92, 1.65)
    ax.set_ylim(-4, max(86, table["neg_log10_fdr_q"].max() + 6))
    ax.grid(color=GRID, linewidth=0.5, alpha=0.65)
    ax.set_axisbelow(True)


def add_category_legend(
    fig: mpl.figure.Figure,
    anchor: tuple[float, float],
    loc: str = "upper center",
    ncol: int = 5,
) -> None:
    handles = [
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=4.5,
            markerfacecolor=CATEGORY_PALETTE[category],
            markeredgecolor="white",
            label=CATEGORY_DISPLAY_LABELS[category],
        )
        for category in CATEGORY_ORDER
    ]
    fig.legend(
        handles=handles,
        loc=loc,
        bbox_to_anchor=anchor,
        ncol=ncol,
        fontsize=6.7,
        handletextpad=0.35,
        columnspacing=0.9,
    )


def create_forest_figure(table: pd.DataFrame) -> mpl.figure.Figure:
    selected = select_top_effects(table)
    fig, ax = plt.subplots(figsize=(3.7, 4.2))
    plot_standardized_effects(ax, selected)
    add_panel_label(ax, "a")
    fig.subplots_adjust(left=0.33, right=0.98, top=0.92, bottom=0.12)
    return fig


def create_volcano_figure(table: pd.DataFrame) -> mpl.figure.Figure:
    fig, ax = plt.subplots(figsize=(5.7, 3.6))
    plot_volcano(ax, table, annotate=True)
    add_panel_label(ax, "a")
    if VOLCANO_FIGURE_LEGEND_ANCHOR is not None:
        add_category_legend(
            fig,
            VOLCANO_FIGURE_LEGEND_ANCHOR,
            loc="center left",
            ncol=VOLCANO_LEGEND_NCOL,
        )
    fig.subplots_adjust(
        left=0.12,
        right=VOLCANO_SUBPLOTS_RIGHT,
        top=0.88,
        bottom=VOLCANO_SUBPLOTS_BOTTOM,
    )
    return fig


def create_composite_figure(table: pd.DataFrame) -> mpl.figure.Figure:
    selected = select_top_effects(table)
    fig = plt.figure(figsize=(7.2, 5.0))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.0, 1.08],
        height_ratios=[1.0, 1.0],
        wspace=0.45,
        hspace=0.58,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[1, 0])
    ax_c = fig.add_subplot(grid[:, 1])

    plot_category_overview(ax_a, table)
    plot_standardized_effects(ax_b, selected)
    plot_volcano(ax_c, table, annotate=True)
    add_panel_label(ax_a, "a")
    add_panel_label(ax_b, "b")
    add_panel_label(ax_c, "c")

    fig.suptitle(
        "Solicited and longitudinal coughs show broad paired differences in handcrafted acoustic features",
        x=0.02,
        y=0.985,
        ha="left",
        fontsize=9,
        fontweight="bold",
    )
    if COMPOSITE_SUMMARY_TEXT is not None:
        fig.text(
            0.02,
            0.945,
            COMPOSITE_SUMMARY_TEXT,
            ha="left",
            va="top",
            fontsize=7,
            color="#3A3A3A",
        )
    add_category_legend(fig, COMPOSITE_LEGEND_ANCHOR)
    fig.subplots_adjust(left=0.11, right=0.98, top=COMPOSITE_SUBPLOTS_TOP, bottom=0.09)
    return fig


def render_figures(input_path: Path, base_dir: Path) -> dict[str, Path]:
    set_nature_style()
    table = load_source_data(input_path)
    base_dir.mkdir(parents=True, exist_ok=True)
    outputs = build_output_paths(base_dir)
    table.to_csv(outputs["source_data"], index=False)

    forest = create_forest_figure(table)
    save_pub_figure(
        forest,
        [
            outputs["forest_png"],
            outputs["forest_pdf"],
            outputs["forest_svg"],
            outputs["forest_tiff"],
        ],
    )
    plt.close(forest)

    volcano = create_volcano_figure(table)
    save_pub_figure(
        volcano,
        [
            outputs["volcano_png"],
            outputs["volcano_pdf"],
            outputs["volcano_svg"],
            outputs["volcano_tiff"],
        ],
    )
    plt.close(volcano)

    composite = create_composite_figure(table)
    save_pub_figure(
        composite,
        [
            outputs["composite_png"],
            outputs["composite_pdf"],
            outputs["composite_svg"],
            outputs["composite_tiff"],
        ],
    )
    plt.close(composite)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the paired acoustic-feature results.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    outputs = render_figures(input_path=args.input, base_dir=args.output_dir)
    print("Wrote Nature-style cough type difference figures:")
    for key, path in outputs.items():
        print(f"{key}: {path}")


if __name__ == "__main__":
    main()
