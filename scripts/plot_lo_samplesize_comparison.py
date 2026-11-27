#!/usr/bin/env python3
"""Plot longitudinal cough sample-size effects on TB/non-TB AUC."""

from __future__ import annotations

import argparse
import csv
import logging
import re
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from openpyxl import load_workbook



PANEL_ORDER = ("T1_WC", "T1_CC", "T3_WC", "T3_CC")
PANEL_TITLES = {
    "T1_WC": "T1 Within Cough Type",
    "T1_CC": "T1 Cross Cough Type",
    "T3_WC": "T3 Within Cough Type",
    "T3_CC": "T3 Cross Cough Type",
}
PANEL_FILE_STEMS = {
    "T1_WC": "figure_a_t1_within_cough_type",
    "T1_CC": "figure_b_t1_cross_cough_type",
    "T3_WC": "figure_c_t3_within_cough_type",
    "T3_CC": "figure_d_t3_cross_cough_type",
}
SUMMARY_TREND_PANEL_FILE_STEMS = {
    "T1_WC": "lo_samplesize_summary_trend_figure_a_t1_within_cough_type",
    "T1_CC": "lo_samplesize_summary_trend_figure_b_t1_cross_cough_type",
    "T3_WC": "lo_samplesize_summary_trend_figure_c_t3_within_cough_type",
    "T3_CC": "lo_samplesize_summary_trend_figure_d_t3_cross_cough_type",
}
SAMPLE_SIZE_ORDER = ("lo_8", "lo_50", "lo_100", "lo_150", "lo_200", "lo_250", "lo_272")
FEATURE_BOUNDARIES = (4.5, 8.5, 12.5)
SAMPLE_SIZE_COLORS = {
    "lo_8": "#4C2C92",
    "lo_50": "#2F5AA6",
    "lo_100": "#D62728",
    "lo_150": "#008C8C",
    "lo_200": "#2CA25F",
    "lo_250": "#E69F00",
    "lo_272": "#6B6B6B",
}
LINE_HALO = [pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()]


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


def parse_auc(value: object) -> float:
    """Return the leading AUC point estimate from a workbook cell."""
    match = re.match(r"\s*([0-9]+(?:\.[0-9]+)?)", str(value))
    if not match:
        raise ValueError(f"Could not parse AUC from value: {value!r}")
    return float(match.group(1))


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")


def load_auc_tables(friedman_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load panel AUC values and the S1-S16 setting map."""
    _require_file(friedman_path)
    panel_frames = []
    setting_map = None

    for panel in PANEL_ORDER:
        table = pd.read_excel(friedman_path, sheet_name=panel)
        required = ["Feature", "Model", *SAMPLE_SIZE_ORDER]
        missing = [column for column in required if column not in table.columns]
        if missing:
            raise ValueError(f"{friedman_path.name}:{panel} missing columns: {missing}")
        if len(table) != 16:
            raise ValueError(f"{friedman_path.name}:{panel} expected 16 settings, found {len(table)}")

        table = table.loc[:, required].copy()
        table["setting_order"] = np.arange(1, len(table) + 1)
        table["setting_id"] = [f"S{i}" for i in table["setting_order"]]
        table["setting_label"] = table["Feature"].astype(str) + " + " + table["Model"].astype(str)

        if setting_map is None:
            setting_map = table.loc[:, ["setting_id", "Feature", "Model", "setting_label"]].copy()
        else:
            current_map = table.loc[:, ["setting_id", "Feature", "Model", "setting_label"]].reset_index(drop=True)
            if not current_map.equals(setting_map.reset_index(drop=True)):
                raise ValueError(f"{friedman_path.name}:{panel} setting order differs from the first panel")

        long_table = table.melt(
            id_vars=["setting_order", "setting_id", "Feature", "Model", "setting_label"],
            value_vars=list(SAMPLE_SIZE_ORDER),
            var_name="sample_size",
            value_name="auc_raw",
        )
        long_table["panel"] = panel
        long_table["panel_label"] = PANEL_TITLES[panel]
        long_table["sample_size_n"] = long_table["sample_size"].str.removeprefix("lo_").astype(int)
        long_table["auc"] = long_table["auc_raw"].map(parse_auc)
        panel_frames.append(long_table.drop(columns=["auc_raw"]))

    if setting_map is None:
        raise ValueError("No AUC panels were loaded")
    return pd.concat(panel_frames, ignore_index=True), setting_map.reset_index(drop=True)


def _extract_p_label(friedman_text: object) -> str:
    match = re.search(r"(p\s*(?:<|=)\s*[0-9.]+)", str(friedman_text))
    if not match:
        raise ValueError(f"Could not parse Friedman p-value from: {friedman_text!r}")
    return match.group(1)


def load_friedman_summary(report_path: Path) -> pd.DataFrame:
    """Load sample-size ranks and overall Friedman labels."""
    _require_file(report_path)
    workbook = load_workbook(report_path, read_only=True, data_only=True)
    records = []

    try:
        for panel in PANEL_ORDER:
            if panel not in workbook.sheetnames:
                raise ValueError(f"{report_path.name} missing sheet: {panel}")
            sheet = workbook[panel]

            rank_rows = []
            friedman_label = None
            kendalls_w_label = None
            for row in sheet.iter_rows(values_only=True):
                first = row[0]
                second = row[1] if len(row) > 1 else None
                if isinstance(first, (int, float)) and isinstance(second, str) and second.startswith("lo_"):
                    rank_rows.append(row)
                elif first == "Permutation p":
                    friedman_label = "p<0.001" if float(second) < 0.001 else f"p={float(second):.3f}"
                elif first == "Kendall's W":
                    kendalls_w_label = str(second)

            if len(rank_rows) != len(SAMPLE_SIZE_ORDER):
                raise ValueError(f"{report_path.name}:{panel} expected 7 rank rows, found {len(rank_rows)}")
            if friedman_label is None or kendalls_w_label is None:
                raise ValueError(f"{report_path.name}:{panel} missing Friedman or Kendall's W summary")

            p_label = _extract_p_label(friedman_label)
            for row in rank_rows:
                records.append(
                    {
                        "panel": panel,
                        "sample_size": row[1],
                        "rank": int(row[0]),
                        "mean_auc": float(row[2]),
                        "median_auc": float(row[3]),
                        "mean_rank": float(row[4]),
                        "friedman_label": friedman_label,
                        "p_label": p_label,
                        "kendalls_w_label": kendalls_w_label,
                    }
                )
    finally:
        workbook.close()

    summary = pd.DataFrame.from_records(records)
    present = set(summary["sample_size"].unique())
    expected = set(SAMPLE_SIZE_ORDER)
    if present != expected:
        raise ValueError(f"Unexpected sample sizes in Friedman summary: {sorted(present ^ expected)}")
    return summary


def sample_size_styles() -> dict[str, dict[str, object]]:
    """Return fixed visual encodings for longitudinal sample sizes."""
    return {
        sample_size: {
            "color": mpl.colors.to_rgba(SAMPLE_SIZE_COLORS[sample_size]),
        }
        for sample_size in SAMPLE_SIZE_ORDER
    }


def composite_panel_options(index: int) -> dict[str, bool]:
    """Return axis-label and legend options for one composite panel."""
    if index < 0 or index >= len(PANEL_ORDER):
        raise ValueError(f"Composite panel index out of range: {index}")
    return {
        "show_ylabel": index % 2 == 0,
        "show_xlabel": index >= 2,
        "add_legend": index == 1,
    }


def _rank_label_positions(panel_data: pd.DataFrame, min_gap: float = 0.028) -> dict[str, float]:
    endpoints = (
        panel_data.loc[panel_data["setting_order"] == 16, ["sample_size", "auc"]]
        .sort_values("auc")
        .reset_index(drop=True)
    )
    positions: dict[str, float] = {}
    last_y = -np.inf
    for _, row in endpoints.iterrows():
        y_value = float(row["auc"])
        y_value = max(y_value, last_y + min_gap)
        positions[str(row["sample_size"])] = y_value
        last_y = y_value
    return positions


def draw_panel(
    ax: plt.Axes,
    auc_long: pd.DataFrame,
    friedman_summary: pd.DataFrame,
    panel: str,
    *,
    show_ylabel: bool = True,
    show_xlabel: bool = True,
    add_legend: bool = True,
) -> None:
    panel_data = auc_long.loc[auc_long["panel"] == panel].copy()
    panel_stats = friedman_summary.loc[friedman_summary["panel"] == panel].copy()
    styles = sample_size_styles()
    rank_by_size = panel_stats.set_index("sample_size")["rank"].to_dict()

    for sample_size in SAMPLE_SIZE_ORDER:
        line_data = panel_data.loc[panel_data["sample_size"] == sample_size].sort_values("setting_order")
        style = styles[sample_size]
        ax.plot(
            line_data["setting_order"],
            line_data["auc"],
            color=style["color"],
            marker="o",
            markersize=3.0,
            linewidth=1.3,
            label=sample_size.replace("lo_", "n="),
        )

    for boundary in FEATURE_BOUNDARIES:
        ax.vlines(boundary, panel_data["auc"].min() - 0.035, panel_data["auc"].max(), color="#d9d9d9", linewidth=0.7, linestyle="--", zorder=0)

    rank_positions = _rank_label_positions(panel_data)
    for sample_size in SAMPLE_SIZE_ORDER:
        style = styles[sample_size]
        endpoint = panel_data.loc[
            (panel_data["sample_size"] == sample_size) & (panel_data["setting_order"] == 16), "auc"
        ].iloc[0]
        y_pos = rank_positions[sample_size]
        ax.text(
            16.58,
            y_pos,
            f"#{int(rank_by_size[sample_size])}",
            color=style["color"],
            va="center",
            ha="left",
            fontsize=6.5,
        )
        if abs(y_pos - float(endpoint)) > 0.003:
            ax.plot(
                [16.14, 16.48],
                [float(endpoint), y_pos],
                color=style["color"],
                linewidth=0.6,
                path_effects=LINE_HALO,
            )

    p_label = panel_stats["p_label"].iloc[0]
    ax.text(
        0.02,
        0.98,
        f"Friedman {p_label}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
    )
    ax.set_title(PANEL_TITLES[panel], loc="left", fontweight="bold", pad=4)
    ax.set_xlim(0.5, 17.25)
    y_min = max(0.0, panel_data["auc"].min() - 0.035)
    y_max = max(panel_data["auc"].max(), max(rank_positions.values())) + 0.065
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(range(1, 17))
    ax.set_xticklabels([f"S{i}" for i in range(1, 17)], rotation=0)
    ax.set_ylabel("AUC" if show_ylabel else "")
    ax.set_xlabel("Model setting" if show_xlabel else "")
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.3f"))
    ax.set_yticks([tick for tick in ax.get_yticks() if y_min <= tick <= min(1.0, y_max)])
    grid_ticks = [tick for tick in ax.get_yticks() if tick <= panel_data["auc"].max()]
    ax.hlines(grid_ticks, 0.5, 16.08, color="#e8e8e8", linewidth=0.6, zorder=0)
    ax.tick_params(axis="both", labelsize=6.5)
    if add_legend:
        ax.legend(
            title="Sample size",
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0,
            fontsize=6.3,
            title_fontsize=6.5,
            ncol=1,
        )


def draw_summary_trend_panel(
    ax: plt.Axes,
    auc_long: pd.DataFrame,
    friedman_summary: pd.DataFrame,
    panel: str,
) -> None:
    panel_data = auc_long.loc[auc_long["panel"] == panel].copy()
    panel_stats = friedman_summary.loc[friedman_summary["panel"] == panel].copy()
    rank_by_size = panel_stats.set_index("sample_size")["rank"].to_dict()
    p_label = panel_stats["p_label"].iloc[0]

    x_positions = np.arange(len(SAMPLE_SIZE_ORDER))
    x_by_size = dict(zip(SAMPLE_SIZE_ORDER, x_positions, strict=True))

    for _, setting_data in panel_data.groupby("setting_id", sort=False):
        setting_data = setting_data.sort_values("sample_size_n")
        xs = [x_by_size[sample_size] for sample_size in setting_data["sample_size"]]
        ax.plot(xs, setting_data["auc"], color="#b7b7b7", linewidth=0.55, alpha=0.50, zorder=1)

    summary = (
        panel_data.groupby("sample_size", sort=False)["auc"]
        .agg(
            mean="mean",
            median="median",
            q25=lambda values: values.quantile(0.25),
            q75=lambda values: values.quantile(0.75),
            min="min",
            max="max",
        )
        .reindex(SAMPLE_SIZE_ORDER)
        .reset_index()
    )
    xs = np.arange(len(summary))
    ax.fill_between(xs, summary["q25"], summary["q75"], color="#2C7FB8", alpha=0.18, linewidth=0)
    ax.plot(xs, summary["median"], color="#1F4E79", linewidth=1.8, marker="o", markersize=4.2, zorder=3)
    ax.vlines(xs, summary["q25"], summary["q75"], color="#1F4E79", linewidth=0.8, alpha=0.65, zorder=2)

    y_min = max(0.0, panel_data["auc"].min() - 0.04)
    data_max = float(panel_data["auc"].max())
    data_span = data_max - y_min
    y_max = data_max + 0.25 * data_span + 0.08
    rank_y = data_max + 0.08 * data_span + 0.02
    for x_pos, sample_size in zip(xs, summary["sample_size"], strict=True):
        ax.text(
            x_pos,
            rank_y,
            f"#{int(rank_by_size[sample_size])}",
            color="#1F4E79",
            ha="center",
            va="center",
            fontsize=6.5,
        )

    ax.text(
        0.02,
        0.98,
        f"Friedman {p_label}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
    )
    ax.set_title(PANEL_TITLES[panel], loc="left", fontweight="bold", pad=4)
    ax.set_xticks(xs)
    ax.set_xticklabels([sample_size.replace("lo_", "n=") for sample_size in SAMPLE_SIZE_ORDER])
    ax.set_xlabel("Longitudinal cough sample size")
    ax.set_ylabel("AUC")
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.3f"))
    ax.tick_params(axis="both", labelsize=6.5)
    ax.set_ylim(y_min, y_max)
    ax.set_yticks([tick for tick in ax.get_yticks() if y_min <= tick <= min(1.0, y_max)])
    ax.grid(axis="y", color="#e8e8e8", linewidth=0.6)
    for tick, gridline in zip(ax.get_yticks(), ax.get_ygridlines()):
        gridline.set_visible(tick <= data_max + 0.005)


def save_figure_formats(fig: plt.Figure, output_base: Path) -> dict[str, Path]:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    svg_path = output_base.with_suffix(".svg")
    pdf_path = output_base.with_suffix(".pdf")
    png_path = output_base.with_suffix(".png")
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    return {"svg": svg_path, "pdf": pdf_path, "png": png_path}


def write_source_tables(
    output_dir: Path,
    auc_long: pd.DataFrame,
    setting_map: pd.DataFrame,
    friedman_summary: pd.DataFrame,
) -> dict[str, Path]:
    source_dir = output_dir / "source_data"
    source_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "auc_long": source_dir / "lo_samplesize_auc_long.csv",
        "setting_map": source_dir / "setting_mapping_s1_s16.csv",
        "friedman_summary": source_dir / "friedman_sample_size_summary.csv",
        "summary_trend": source_dir / "lo_samplesize_summary_trend_source.csv",
    }
    summary_trend = (
        auc_long.groupby(["panel", "panel_label", "sample_size", "sample_size_n"], sort=False)["auc"]
        .agg(
            mean_auc="mean",
            median_auc="median",
            q25_auc=lambda values: values.quantile(0.25),
            q75_auc=lambda values: values.quantile(0.75),
            min_auc="min",
            max_auc="max",
        )
        .reset_index()
        .merge(
            friedman_summary.loc[:, ["panel", "sample_size", "rank", "p_label", "kendalls_w_label"]],
            on=["panel", "sample_size"],
        )
    )
    auc_long.to_csv(paths["auc_long"], index=False)
    setting_map.to_csv(paths["setting_map"], index=False)
    friedman_summary.to_csv(paths["friedman_summary"], index=False)
    summary_trend.to_csv(paths["summary_trend"], index=False)
    return paths


def write_figure_annotations(output_dir: Path) -> Path:
    annotation_path = output_dir / "lo_samplesize_figure_annotations_nature_style.txt"
    annotation_text = """Fig. 1 | Longitudinal cough sample-size comparison across model settings
a-d, AUC profiles for seven longitudinal cough sample sizes across 16 feature-model settings. Panels show T1 within-cough-type evaluation (a), T1 cross-cough-type evaluation (b), T3 within-cough-type evaluation (c) and T3 cross-cough-type evaluation (d). Colours denote longitudinal cough sample size (n = 8, 50, 100, 150, 200, 250 and 272; n = 100 is shown in red). Model settings S1-S16 correspond to the feature-model combinations provided in the source data. Rank labels indicate the Friedman ranking of sample sizes within each panel; Friedman P values are shown in the upper-left corner. AUC, area under the receiver operating characteristic curve. Source data are provided as a Source Data file.

Fig. 2 | Median longitudinal sample-size trend across model settings
a-d, Median AUC across the 16 feature-model settings as a function of longitudinal cough sample size for T1 within-cough-type evaluation (a), T1 cross-cough-type evaluation (b), T3 within-cough-type evaluation (c) and T3 cross-cough-type evaluation (d). Grey lines show individual feature-model settings. The blue line and points show the median AUC across settings, and both the shaded band and vertical lines denote the interquartile range (25th-75th percentile). Rank labels indicate the Friedman ranking of sample sizes within each panel; Friedman P values are shown in the upper-left corner. AUC, area under the receiver operating characteristic curve. Source data are provided as a Source Data file.

Model-setting key:
S1, Handcrafted + LightGBM; S2, Handcrafted + SVM; S3, Handcrafted + Logistic Regression; S4, Handcrafted + MLP; S5, Wav2vec + LightGBM; S6, Wav2vec + SVM; S7, Wav2vec + Logistic Regression; S8, Wav2vec + MLP; S9, HuBERT + LightGBM; S10, HuBERT + SVM; S11, HuBERT + Logistic Regression; S12, HuBERT + MLP; S13, Whisper + LightGBM; S14, Whisper + SVM; S15, Whisper + Logistic Regression; S16, Whisper + MLP.
"""
    annotation_path.write_text(annotation_text, encoding="utf-8")
    return annotation_path


def make_figures(
    output_dir: Path,
    auc_long: pd.DataFrame,
    friedman_summary: pd.DataFrame,
) -> dict[str, Path]:
    apply_publication_style()
    figure_paths: dict[str, Path] = {}

    for panel in PANEL_ORDER:
        fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)
        draw_panel(ax, auc_long, friedman_summary, panel)
        paths = save_figure_formats(fig, output_dir / PANEL_FILE_STEMS[panel])
        figure_paths.update({f"{PANEL_FILE_STEMS[panel]}_{fmt}": path for fmt, path in paths.items()})

    for panel in PANEL_ORDER:
        fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)
        draw_summary_trend_panel(ax, auc_long, friedman_summary, panel)
        paths = save_figure_formats(fig, output_dir / SUMMARY_TREND_PANEL_FILE_STEMS[panel])
        figure_paths.update({f"{SUMMARY_TREND_PANEL_FILE_STEMS[panel]}_{fmt}": path for fmt, path in paths.items()})

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), constrained_layout=True)
    for index, (ax, panel) in enumerate(zip(axes.flat, PANEL_ORDER, strict=True)):
        panel_options = composite_panel_options(index)
        draw_panel(
            ax,
            auc_long,
            friedman_summary,
            panel,
            **panel_options,
        )
        ax.text(
            -0.10,
            1.08,
            chr(ord("a") + index),
            transform=ax.transAxes,
            fontweight="bold",
            fontsize=9,
            ha="left",
            va="top",
        )
    paths = save_figure_formats(fig, output_dir / "lo_samplesize_comparison_composite")
    figure_paths.update({f"lo_samplesize_comparison_composite_{fmt}": path for fmt, path in paths.items()})

    fig, axes = plt.subplots(2, 2, figsize=(8.9, 6.1), constrained_layout=True)
    for index, (ax, panel) in enumerate(zip(axes.flat, PANEL_ORDER, strict=True)):
        draw_summary_trend_panel(ax, auc_long, friedman_summary, panel)
        ax.text(
            -0.10,
            1.08,
            chr(ord("a") + index),
            transform=ax.transAxes,
            fontweight="bold",
            fontsize=9,
            ha="left",
            va="top",
        )
    paths = save_figure_formats(fig, output_dir / "lo_samplesize_summary_trend_composite")
    figure_paths.update({f"lo_samplesize_summary_trend_composite_{fmt}": path for fmt, path in paths.items()})
    return figure_paths


def write_manifest(output_dir: Path, paths: dict[str, Path]) -> Path:
    manifest_path = output_dir / "lo_samplesize_comparison_outputs_manifest.csv"
    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", "path", "bytes"])
        writer.writeheader()
        for name, path in sorted(paths.items()):
            writer.writerow({"name": name, "path": str(path), "bytes": path.stat().st_size})
    return manifest_path


def run_workflow(friedman_path: Path, report_path: Path, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "lo_samplesize_comparison.log"
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        force=True,
    )
    logging.info("Reading AUC workbook: %s", friedman_path)
    auc_long, setting_map = load_auc_tables(friedman_path)
    logging.info("Reading Friedman report: %s", report_path)
    friedman_summary = load_friedman_summary(report_path)
    source_paths = write_source_tables(output_dir, auc_long, setting_map, friedman_summary)
    figure_paths = make_figures(output_dir, auc_long, friedman_summary)
    annotation_path = write_figure_annotations(output_dir)
    all_paths = {**source_paths, **figure_paths, "annotations": annotation_path, "log": log_path}
    manifest_path = write_manifest(output_dir, all_paths)
    all_paths["manifest"] = manifest_path
    logging.info("Wrote %d outputs", len(all_paths))
    return all_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create longitudinal cough sample-size comparison figures."
    )
    parser.add_argument("--friedman", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = run_workflow(args.friedman, args.report, args.output_dir)
    print(f"Wrote {len(paths)} outputs to {args.output_dir}")
    print(f"Manifest: {paths['manifest']}")


if __name__ == "__main__":
    main()
