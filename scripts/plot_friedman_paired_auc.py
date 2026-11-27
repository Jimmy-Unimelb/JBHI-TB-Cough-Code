#!/usr/bin/env python3
"""Plot significant Friedman AUROC comparisons as paired treatment profiles."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import transforms
import numpy as np
import pandas as pd


OUTPUT_STEM = "friedman_paired_auc_composite"
OUTPUT_FORMATS = ("png", "pdf", "svg", "tiff")
Y_TICK_STEP = 0.05
Y_AXIS_PAD = 0.01

FEATURE_ORDER = ("Handcrafted", "HuBERT", "Wav2vec", "Whisper")
MODEL_ORDER = ("LightGBM", "SVM", "Logistic Regression", "MLP")

DISPLAY_LABELS = {
    "Logistic Regression": "LR",
}

LINE_COLORS = {
    "LightGBM": "#0F4D92",
    "SVM": "#42949E",
    "Logistic Regression": "#B64342",
    "MLP": "#767676",
    "Handcrafted": "#0F4D92",
    "HuBERT": "#42949E",
    "Wav2vec": "#B64342",
    "Whisper": "#767676",
}


def apply_publication_style() -> None:
    """Apply compact Nature-style Matplotlib settings with editable vector text."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "legend.frameon": False,
        }
    )


def format_p(value: float) -> str:
    if value < 0.001:
        return "p<0.001"
    return f"p={value:.3f}"


def rank_columns(names: tuple[str, ...]) -> list[str]:
    return [f"mean_rank_{name}" for name in names]


def load_plot_data(workbook_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not workbook_path.is_file():
        raise FileNotFoundError(f"Required workbook not found: {workbook_path}")

    summary = pd.read_excel(workbook_path, sheet_name="summary")
    long_values = pd.read_excel(workbook_path, sheet_name="long_values")

    required_summary = {
        "sheet",
        "comparison",
        "block_unit",
        "friedman_chi2",
        "p_value",
    }
    required_long = {"sheet", "model", "feature_family", "auc", "auc_ci_text"}
    missing_summary = required_summary.difference(summary.columns)
    missing_long = required_long.difference(long_values.columns)
    if missing_summary:
        raise ValueError(f"summary missing columns: {sorted(missing_summary)}")
    if missing_long:
        raise ValueError(f"long_values missing columns: {sorted(missing_long)}")

    significant = summary.loc[summary["p_value"] < 0.05].copy()
    if significant.empty:
        raise ValueError("No Friedman comparisons have raw p < 0.05")
    significant = significant.reset_index(drop=True)
    significant["panel_order"] = np.arange(len(significant))
    significant["panel"] = [chr(ord("a") + i) for i in range(len(significant))]
    titles = []
    for row in significant.itertuples(index=False):
        cohort, training, transfer = row.sheet.split("_")
        train_label = "So" if training == "so" else "Lo"
        test_label = train_label if transfer == "cis" else ("Lo" if training == "so" else "So")
        comparison_label = "features" if row.comparison == "feature_family" else "models"
        titles.append(f"{cohort} {train_label}→{test_label}: {comparison_label}")
    significant["panel_title"] = titles

    long_values = long_values.copy()
    long_values["model"] = pd.Categorical(long_values["model"], MODEL_ORDER, ordered=True)
    long_values["feature_family"] = pd.Categorical(
        long_values["feature_family"], FEATURE_ORDER, ordered=True
    )
    return significant, long_values


def panel_treatments_and_blocks(comparison: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if comparison == "feature_family":
        return FEATURE_ORDER, MODEL_ORDER
    if comparison == "model":
        return MODEL_ORDER, FEATURE_ORDER
    raise ValueError(f"Unsupported comparison: {comparison}")


def auc_for_row(panel_values: pd.DataFrame, comparison: str, block: str, treatment: str) -> float:
    if comparison == "feature_family":
        matched = panel_values.loc[
            (panel_values["model"] == block) & (panel_values["feature_family"] == treatment),
            "auc",
        ]
    else:
        matched = panel_values.loc[
            (panel_values["feature_family"] == block) & (panel_values["model"] == treatment),
            "auc",
        ]
    if len(matched) != 1:
        raise ValueError(
            f"Expected one AUROC for comparison={comparison}, block={block}, "
            f"treatment={treatment}; got {len(matched)}"
        )
    return float(matched.iloc[0])


def build_source_data(summary: pd.DataFrame, long_values: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for row in summary.itertuples(index=False):
        treatments, blocks = panel_treatments_and_blocks(row.comparison)
        panel_values = long_values.loc[long_values["sheet"] == row.sheet].copy()
        for block in blocks:
            for treatment in treatments:
                records.append(
                    {
                        "panel": row.panel,
                        "sheet": row.sheet,
                        "panel_title": row.panel_title,
                        "comparison": row.comparison,
                        "block_unit": row.block_unit,
                        "block": block,
                        "treatment": treatment,
                        "auc": auc_for_row(panel_values, row.comparison, block, treatment),
                        "friedman_chi2": row.friedman_chi2,
                        "p_value": row.p_value,
                    }
                )
    return pd.DataFrame.from_records(records)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.11,
        1.135,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def format_rank(value: float) -> str:
    if np.isclose(value, round(value)):
        return f"#{int(round(value))}"
    return f"#{value:.2f}"


def display_label(value: str) -> str:
    return DISPLAY_LABELS.get(value, value)


def adjusted_label_positions(endpoints: list[tuple[str, float]], y_low: float, y_high: float) -> dict[str, float]:
    min_gap = min(max((y_high - y_low) * 0.06, 0.012), 0.025)
    ordered = sorted(endpoints, key=lambda item: item[1])
    adjusted: list[list[object]] = []
    for label, y_value in ordered:
        y_pos = float(y_value)
        if adjusted and y_pos - float(adjusted[-1][1]) < min_gap:
            y_pos = float(adjusted[-1][1]) + min_gap
        adjusted.append([label, y_pos])

    overflow = float(adjusted[-1][1]) - y_high if adjusted else 0.0
    if overflow > 0:
        adjusted = [[label, float(y_pos) - overflow] for label, y_pos in adjusted]
    for index in range(len(adjusted) - 2, -1, -1):
        if float(adjusted[index + 1][1]) - float(adjusted[index][1]) < min_gap:
            adjusted[index][1] = float(adjusted[index + 1][1]) - min_gap
    underflow = y_low - float(adjusted[0][1]) if adjusted else 0.0
    if underflow > 0:
        adjusted = [[label, float(y_pos) + underflow] for label, y_pos in adjusted]
    return {str(label): float(y_pos) for label, y_pos in adjusted}


def rounded_axis_limits(values: pd.Series) -> tuple[float, float]:
    y_min = float(values.min())
    y_max = float(values.max())
    y_low = np.floor((y_min - Y_AXIS_PAD) / Y_TICK_STEP) * Y_TICK_STEP
    y_high = np.ceil((y_max + 0.04) / Y_TICK_STEP) * Y_TICK_STEP
    if y_high - y_low < Y_TICK_STEP * 3:
        center = (y_low + y_high) / 2
        y_low = np.floor((center - Y_TICK_STEP * 1.5) / Y_TICK_STEP) * Y_TICK_STEP
        y_high = y_low + Y_TICK_STEP * 3
    return max(0.0, float(y_low)), min(1.0, float(y_high))


def compute_axis_limits(summary: pd.DataFrame, source_data: pd.DataFrame) -> dict[str, tuple[float, float]]:
    axis_limits: dict[str, tuple[float, float]] = {}
    for sheet in summary["sheet"].drop_duplicates():
        sheet_panels = summary.loc[summary["sheet"] == sheet, "panel"]
        values = source_data.loc[source_data["panel"].isin(sheet_panels), "auc"]
        axis_limits[str(sheet)] = rounded_axis_limits(values)
    return axis_limits


def axis_ticks(y_low: float, y_high: float) -> np.ndarray:
    return np.arange(y_low, y_high + Y_TICK_STEP / 2, Y_TICK_STEP)


def draw_panel(
    ax: plt.Axes,
    row: pd.Series,
    source_data: pd.DataFrame,
    axis_limits: dict[str, tuple[float, float]],
) -> None:
    treatments, blocks = panel_treatments_and_blocks(str(row["comparison"]))
    panel_data = source_data.loc[source_data["panel"] == row["panel"]].copy()
    x = np.arange(len(treatments), dtype=float)
    endpoint_labels: list[tuple[str, float]] = []

    for block in blocks:
        y = [
            panel_data.loc[
                (panel_data["block"] == block) & (panel_data["treatment"] == treatment), "auc"
            ].iloc[0]
            for treatment in treatments
        ]
        ax.plot(
            x,
            y,
            color=LINE_COLORS[block],
            marker="o",
            markersize=3.6,
            linewidth=1.4,
            label=block,
            alpha=0.95,
        )
        endpoint_labels.append((block, float(y[-1])))

    mean_rank_cols = rank_columns(treatments)
    ranks = [float(row[col]) for col in mean_rank_cols]
    y_low, y_high = axis_limits[str(row["sheet"])]

    ax.set_xticks(x)
    ax.set_xticklabels([display_label(treatment) for treatment in treatments], rotation=18, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.35, len(treatments) - 0.35 + 1.0)
    ax.set_ylim(y_low, y_high)
    ax.set_yticks(axis_ticks(y_low, y_high))
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))
    ax.set_ylabel("AUROC")
    ax.hlines(axis_ticks(y_low, y_high), -0.35, x[-1] + 0.03, color="#E6E6E6", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)

    label_y = adjusted_label_positions(endpoint_labels, y_low, y_high)
    label_x = x[-1] + 0.20
    line_x = x[-1] + 0.04
    for block, endpoint_y in endpoint_labels:
        ax.plot(
            [line_x, label_x - 0.03],
            [endpoint_y, label_y[block]],
            color=LINE_COLORS[block],
            linewidth=0.65,
            alpha=0.55,
            solid_capstyle="round",
        )
        ax.text(
            label_x,
            label_y[block],
            display_label(block),
            color=LINE_COLORS[block],
            fontsize=6.5,
            ha="left",
            va="center",
        )

    rank_transform = transforms.blended_transform_factory(ax.transData, ax.transAxes)
    for xi, rank in zip(x, ranks):
        ax.text(
            xi,
            0.965,
            format_rank(rank),
            transform=rank_transform,
            ha="center",
            va="top",
            fontsize=6.8,
            color="#4D4D4D",
        )

    add_panel_label(ax, str(row["panel"]))
    ax.text(
        0.0,
        1.13,
        row["panel_title"],
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    ax.text(
        0.0,
        1.035,
        f"Friedman χ²={row['friedman_chi2']:.1f}, {format_p(float(row['p_value']))}",
        transform=ax.transAxes,
        fontsize=7,
        ha="left",
        va="bottom",
    )


def make_figure(summary: pd.DataFrame, source_data: pd.DataFrame) -> plt.Figure:
    apply_publication_style()
    nrows = (len(summary) + 1) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(7.2, 2.95 * nrows), squeeze=False, constrained_layout=False)
    axis_limits = compute_axis_limits(summary, source_data)
    for ax, (_, row) in zip(axes.flat, summary.iterrows()):
        draw_panel(ax, row, source_data, axis_limits)
    for ax in list(axes.flat)[len(summary):]:
        fig.delaxes(ax)

    fig.subplots_adjust(left=0.08, right=0.94, top=0.90, bottom=0.12, wspace=0.34, hspace=0.72)
    return fig


def save_outputs(fig: plt.Figure, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    for fmt in OUTPUT_FORMATS:
        path = output_dir / f"{OUTPUT_STEM}.{fmt}"
        kwargs = {"bbox_inches": "tight"}
        if fmt in {"png", "tiff"}:
            kwargs["dpi"] = 600
        fig.savefig(path, **kwargs)
        outputs[fmt] = path
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_path = args.output_dir / f"{OUTPUT_STEM}.log"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=log_path,
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    summary, long_values = load_plot_data(args.workbook)
    source_data = build_source_data(summary, long_values)
    fig = make_figure(summary, source_data)
    outputs = save_outputs(fig, args.output_dir)
    plt.close(fig)

    summary_out = args.output_dir / "friedman_paired_auc_significant_summary.csv"
    source_out = args.output_dir / "friedman_paired_auc_source_data.csv"
    summary.to_csv(summary_out, index=False)
    source_data.to_csv(source_out, index=False)

    logging.info("Workbook: %s", args.workbook)
    logging.info("Significant rows: %d", len(summary))
    logging.info("Source rows: %d", len(source_data))
    logging.info("Figure outputs: %s", {key: str(value) for key, value in outputs.items()})
    logging.info("Summary output: %s", summary_out)
    logging.info("Source output: %s", source_out)

    print(f"Wrote {len(summary)} significant Friedman panels")
    print(f"Wrote {len(source_data)} plotted AUROC rows")
    for fmt, path in outputs.items():
        print(f"{fmt}: {path}")
    print(f"summary_csv: {summary_out}")
    print(f"source_csv: {source_out}")
    print(f"log: {log_path}")


if __name__ == "__main__":
    main()
