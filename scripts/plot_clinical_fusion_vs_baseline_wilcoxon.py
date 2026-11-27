#!/usr/bin/env python3
"""Plot clinical-fusion-vs-baseline paired Wilcoxon AUROC comparisons."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd



FUSION_VARIANTS = ("clinical_full", "clinical_external")
FUSION_LABELS = {
    "clinical_full": "Full fusion",
    "clinical_external": "External fusion",
}
OUTPUT_FORMATS = ("png", "pdf", "svg")
MODEL_GROUP_ORDER = ("solicited", "longitudinal")
MODEL_GROUP_TITLES = {
    "solicited": "Solicited model",
    "longitudinal": "Longitudinal model",
}
PANEL_ORDER = ("T1_WC", "T1_CC", "T3_WC", "T3_CC")
PANEL_TITLES = {
    "T1_WC": "C1 Mode-matched",
    "T1_CC": "C1 Cross-mode Transfer",
    "T3_WC": "C3 Mode-matched",
    "T3_CC": "C3 Cross-mode Transfer",
}
SHEET_TO_PANEL = {
    "Wil_so_T1_cis": ("solicited", "T1_WC"),
    "Wil_so_T1_trans": ("solicited", "T1_CC"),
    "Wil_so_T3_cis": ("solicited", "T3_WC"),
    "Wil_so_T3_trans": ("solicited", "T3_CC"),
    "Wil_lo_T1_cis": ("longitudinal", "T1_WC"),
    "Wil_lo_T1_tran": ("longitudinal", "T1_CC"),
    "Wil_lo_T3_cis": ("longitudinal", "T3_WC"),
    "Wil_lo_T3_trans": ("longitudinal", "T3_CC"),
}
MODEL_GROUP_STEMS = {
    "solicited": "solicited_model_clinical_fusion_vs_baseline_composite",
    "longitudinal": "longitudinal_model_clinical_fusion_vs_baseline_composite",
}
PANEL_COLORS = {
    "T1_WC": "#234F7D",
    "T1_CC": "#008C8C",
    "T3_WC": "#D55E00",
    "T3_CC": "#6B5B95",
}


def apply_publication_style() -> None:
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


def _format_q_value(value: float) -> str:
    if pd.isna(value):
        return "q=NA"
    if value < 0.001:
        return "q<0.001"
    return f"q={value:.3f}"


def _significance_label(value: float) -> str:
    if pd.isna(value):
        return ""
    if value < 0.001:
        return "***"
    if value < 0.01:
        return "**"
    if value < 0.05:
        return "*"
    return "ns"


def _read_variant_outputs(input_root: Path, fusion_variant: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    variant_dir = input_root / fusion_variant
    summary_path = variant_dir / f"{fusion_variant}_mapped_vs_baseline_wilcoxon_results_summary.csv"
    paired_path = variant_dir / f"{fusion_variant}_mapped_vs_baseline_wilcoxon_results_paired_values.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Required summary CSV not found: {summary_path}")
    if not paired_path.is_file():
        raise FileNotFoundError(f"Required paired-values CSV not found: {paired_path}")
    summary = pd.read_csv(summary_path, encoding="utf-8-sig")
    paired = pd.read_csv(paired_path, encoding="utf-8-sig")
    return summary, paired


def _sheet_name_from_condition(condition: object, fusion_variant: str) -> str:
    prefix = f"{fusion_variant}_"
    condition_text = str(condition)
    if not condition_text.startswith(prefix):
        raise ValueError(f"Unexpected left_condition for {fusion_variant}: {condition_text}")
    return condition_text.removeprefix(prefix)


def _validate_summary(summary: pd.DataFrame, fusion_variant: str) -> None:
    required_columns = {
        "comparison_id",
        "left_condition",
        "right_condition",
        "n_paired_comparisons",
        "mean_delta_AUROC",
        "median_delta_AUROC",
        "p_value_two_sided",
    }
    missing = required_columns.difference(summary.columns)
    if missing:
        raise ValueError(f"{fusion_variant} summary missing columns: {sorted(missing)}")
    expected_rows = 4 if fusion_variant == "clinical_full" else 8
    if len(summary) != expected_rows:
        raise ValueError(f"{fusion_variant} expected {expected_rows} comparisons, found {len(summary)}")
    bad_pairs = summary.loc[summary["n_paired_comparisons"] != 16, "comparison_id"].tolist()
    if bad_pairs:
        raise ValueError(f"{fusion_variant} comparisons do not have 16 pairs: {bad_pairs}")


def _validate_paired(paired: pd.DataFrame, fusion_variant: str) -> None:
    required_columns = {
        "comparison_id",
        "feature",
        "model",
        "left_AUROC",
        "right_AUROC",
        "delta_AUROC",
    }
    missing = required_columns.difference(paired.columns)
    if missing:
        raise ValueError(f"{fusion_variant} paired values missing columns: {sorted(missing)}")
    counts = paired.groupby("comparison_id")["delta_AUROC"].count()
    bad_counts = counts[counts != 16]
    if not bad_counts.empty:
        raise ValueError(f"{fusion_variant} expected 16 paired rows per comparison: {bad_counts.to_dict()}")


def load_clinical_fusion_wilcoxon_results(
    input_root: Path,
    fusion_variants: tuple[str, ...] = FUSION_VARIANTS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load clinical full/external mapped Wilcoxon outputs with figure-wide q values."""
    input_root = Path(input_root)
    summary_frames = []
    paired_frames = []

    for fusion_order, fusion_variant in enumerate(fusion_variants, start=1):
        summary, paired = _read_variant_outputs(input_root, fusion_variant)
        _validate_summary(summary, fusion_variant)
        _validate_paired(paired, fusion_variant)

        summary = summary.copy()
        paired = paired.copy()
        summary["fusion_variant"] = fusion_variant
        summary["fusion_label"] = FUSION_LABELS[fusion_variant]
        summary["fusion_order"] = fusion_order
        summary["sheet_name"] = [
            _sheet_name_from_condition(value, fusion_variant) for value in summary["left_condition"]
        ]
        unknown_sheets = sorted(set(summary["sheet_name"]).difference(SHEET_TO_PANEL))
        if unknown_sheets:
            raise ValueError(f"{fusion_variant} has unmapped sheets: {unknown_sheets}")
        if fusion_variant == "clinical_full":
            unexpected_full_sheets = [
                sheet_name for sheet_name in summary["sheet_name"] if "_T3_" in sheet_name
            ]
            if unexpected_full_sheets:
                raise ValueError(f"clinical_full should not contain T3 comparisons: {unexpected_full_sheets}")

        summary[["model_group", "panel"]] = summary["sheet_name"].map(SHEET_TO_PANEL).apply(pd.Series)
        summary["panel_label"] = summary["panel"].map(PANEL_TITLES)
        summary["model_group_label"] = summary["model_group"].map(MODEL_GROUP_TITLES)

        paired = paired.merge(
            summary.loc[
                :,
                [
                    "comparison_id",
                    "fusion_variant",
                    "fusion_label",
                    "fusion_order",
                    "sheet_name",
                    "model_group",
                    "model_group_label",
                    "panel",
                    "panel_label",
                ],
            ],
            on="comparison_id",
            how="left",
            validate="many_to_one",
        )
        summary_frames.append(summary)
        paired_frames.append(paired)

    combined_summary = pd.concat(summary_frames, ignore_index=True)
    combined_paired = pd.concat(paired_frames, ignore_index=True)
    combined_summary["plot_q_value"] = combined_summary["BH_FDR_q_value"].copy()
    combined_summary["plot_significant"] = combined_summary["plot_q_value"] < 0.05

    q_lookup = combined_summary.set_index("comparison_id")[
        ["plot_q_value", "plot_significant"]
    ]
    combined_paired = combined_paired.join(q_lookup, on="comparison_id")

    return (
        combined_summary.sort_values(["model_group", "panel", "fusion_order"]).reset_index(drop=True),
        combined_paired.sort_values(["model_group", "panel", "fusion_order", "feature", "model"]).reset_index(
            drop=True
        ),
    )


def draw_panel(ax: plt.Axes, summary: pd.DataFrame, paired: pd.DataFrame, model_group: str, panel: str) -> None:
    panel_summary = summary.loc[
        (summary["model_group"] == model_group) & (summary["panel"] == panel)
    ].sort_values("fusion_order")
    panel_paired = paired.loc[(paired["model_group"] == model_group) & (paired["panel"] == panel)].sort_values(
        ["fusion_order", "feature", "model"]
    )
    y_low = max(0.0, float(paired[["left_AUROC", "right_AUROC"]].min().min()) - 0.05)
    y_high = min(1.08, float(paired[["left_AUROC", "right_AUROC"]].max().max()) + 0.12)
    color = PANEL_COLORS[panel]
    half_width = 0.16
    x_positions = np.arange(1, len(panel_summary) + 1, dtype=float)
    if len(panel_summary) == 1:
        x_positions = np.array([1.5], dtype=float)

    for x_pos, row in zip(x_positions, panel_summary.itertuples(index=False), strict=True):
        comparison_values = panel_paired.loc[panel_paired["comparison_id"] == row.comparison_id]
        x_left = x_pos - half_width
        x_right = x_pos + half_width
        baseline_values = comparison_values["right_AUROC"].to_numpy(dtype=float)
        fusion_values = comparison_values["left_AUROC"].to_numpy(dtype=float)

        for _, value_row in comparison_values.iterrows():
            ax.plot(
                [x_left, x_right],
                [value_row["right_AUROC"], value_row["left_AUROC"]],
                color="#BDBDBD",
                linewidth=0.75,
                alpha=0.62,
                zorder=1,
            )

        baseline_q1, baseline_median, baseline_q3 = np.percentile(baseline_values, [25, 50, 75])
        fusion_q1, fusion_median, fusion_q3 = np.percentile(fusion_values, [25, 50, 75])
        ax.fill_between(
            [x_left, x_right],
            [baseline_q1, fusion_q1],
            [baseline_q3, fusion_q3],
            color=color,
            alpha=0.17,
            linewidth=0,
            zorder=2,
        )
        ax.vlines(
            [x_left, x_right],
            [baseline_q1, fusion_q1],
            [baseline_q3, fusion_q3],
            color=color,
            linewidth=1.15,
            alpha=0.85,
            zorder=3,
        )
        ax.plot(
            [x_left, x_right],
            [baseline_median, fusion_median],
            color=color,
            linewidth=2.0,
            marker="o",
            markersize=4.0,
            solid_capstyle="round",
            zorder=4,
        )
        ax.scatter(
            np.repeat([x_left, x_right], len(comparison_values)),
            np.r_[baseline_values, fusion_values],
            s=8,
            color="#BDBDBD",
            alpha=0.42,
            linewidths=0,
            zorder=2.5,
        )
        ax.text(
            x_pos,
            y_high - 0.025,
            f"{_format_q_value(row.plot_q_value)}\n{_significance_label(row.plot_q_value)}",
            ha="center",
            va="top",
            fontsize=5.9,
            color="#262626",
            linespacing=1.08,
        )

    ax.set_title(PANEL_TITLES[panel], loc="left", fontsize=8.5, fontweight="bold", pad=7)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(panel_summary["fusion_label"].tolist(), rotation=25, ha="right", rotation_mode="anchor")
    ax.set_xlim(0.55, max(2.45, len(panel_summary) + 0.45))
    ax.set_ylim(y_low, y_high)
    ax.set_yticks(np.arange(np.ceil(y_low * 10) / 10, min(1.0, y_high) + 0.001, 0.1))
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.7)
    data_max = float(paired[["left_AUROC", "right_AUROC"]].max().max())
    for tick, gridline in zip(ax.get_yticks(), ax.get_ygridlines()):
        gridline.set_visible(tick <= data_max + 0.015)
    ax.set_axisbelow(True)
    ax.set_ylabel("AUROC")
    ax.tick_params(axis="x", pad=2)


def plot_model_group_composite(
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    model_group: str,
    output_dir: Path,
) -> dict[str, Path]:
    apply_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.7), constrained_layout=False)
    for index, (ax, panel) in enumerate(zip(axes.ravel(), PANEL_ORDER, strict=True)):
        draw_panel(ax, summary, paired, model_group, panel)
        ax.text(
            -0.10,
            1.10,
            f"({chr(ord('a') + index)})",
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            ha="left",
            va="top",
        )
        if index % 2 == 1:
            ax.set_ylabel("")

    fig.suptitle(MODEL_GROUP_TITLES[model_group], x=0.055, y=0.985, ha="left", fontsize=10, fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.985, top=0.91, bottom=0.15, hspace=0.42, wspace=0.20)

    written: dict[str, Path] = {}
    output_base = output_dir / MODEL_GROUP_STEMS[model_group]
    for output_format in OUTPUT_FORMATS:
        path = output_base.with_suffix(f".{output_format}")
        fig.savefig(path, dpi=600 if output_format == "png" else None)
        written[output_format] = path
        logging.info("Saved %s", path)
    plt.close(fig)
    return written


def write_source_data(summary: pd.DataFrame, paired: pd.DataFrame, output_dir: Path) -> dict[str, Path]:
    source_dir = output_dir / "source_data"
    source_dir.mkdir(parents=True, exist_ok=True)
    summary_path = source_dir / "clinical_fusion_vs_baseline_wilcoxon_summary.csv"
    paired_path = source_dir / "clinical_fusion_vs_baseline_wilcoxon_paired_values.csv"
    workbook_path = output_dir / "clinical_fusion_vs_baseline_wilcoxon_summary.xlsx"

    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    paired.to_csv(paired_path, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Wilcoxon_summary_existing_q", index=False)
        paired.to_excel(writer, sheet_name="Paired_values", index=False)
    return {"summary_csv": summary_path, "paired_csv": paired_path, "workbook": workbook_path}


def run_workflow(input_root: Path, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "clinical_fusion_vs_baseline_wilcoxon.log"
    logging.basicConfig(
        filename=log_path,
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        force=True,
    )
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger().addHandler(logging.StreamHandler())

    summary, paired = load_clinical_fusion_wilcoxon_results(input_root)
    paths = write_source_data(summary, paired, output_dir)
    for model_group in MODEL_GROUP_ORDER:
        figure_paths = plot_model_group_composite(summary, paired, model_group, output_dir)
        paths.update({f"{model_group}_{fmt}": path for fmt, path in figure_paths.items()})
    paths["log"] = log_path
    logging.info("Summary rows: %d", len(summary))
    logging.info("Paired rows: %d", len(paired))
    logging.info("Upstream BH-FDR significant rows: %d", int(summary["plot_significant"].sum()))
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = run_workflow(args.input_root, args.output_dir)
    print(f"Wrote {len(paths)} outputs to {args.output_dir}")
    print(f"Summary workbook: {paths['workbook']}")


if __name__ == "__main__":
    main()
