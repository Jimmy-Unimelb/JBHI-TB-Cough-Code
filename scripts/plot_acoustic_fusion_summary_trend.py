#!/usr/bin/env python3
"""Plot acoustic feature-fusion AUROC trends across cough-type evaluations."""

from __future__ import annotations

import argparse
import csv
import logging
import re
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook



PANEL_ORDER = ("T1_WC", "T1_CC", "T3_WC", "T3_CC")
PANEL_TITLES = {
    "T1_WC": "C1 Mode-matched",
    "T1_CC": "C1 Cross-mode Transfer",
    "T3_WC": "C3 Mode-matched",
    "T3_CC": "C3 Cross-mode Transfer",
}
COUGH_MODE_SHEETS = {
    "solicited": {
        "label": "Solicited cough",
        "sheets": {
            "T1_WC": "Wil_so_T1_cis",
            "T1_CC": "Wil_so_T1_trans",
            "T3_WC": "Wil_so_T3_cis",
            "T3_CC": "Wil_so_T3_trans",
        },
    },
    "longitudinal": {
        "label": "Longitudinal cough",
        "sheets": {
            "T1_WC": "Wil_lo_T1_cis",
            "T1_CC": "Wil_lo_T1_tran",
            "T3_WC": "Wil_lo_T3_cis",
            "T3_CC": "Wil_lo_T3_trans",
        },
    },
}
FEATURE_ORDER = (
    "Handcrafted",
    "Wav2vec",
    "HuBERT",
    "Whisper",
    "Handcrafted+Wav2vec",
    "Handcrafted+HuBERT",
    "Handcrafted+Whisper",
)
FEATURE_LABELS = {
    "Handcrafted": "Handcrafted",
    "Wav2vec": "Wav2vec",
    "HuBERT": "HuBERT",
    "Whisper": "Whisper",
    "Handcrafted+Wav2vec": "Handcrafted+\nWav2vec",
    "Handcrafted+HuBERT": "Handcrafted+\nHuBERT",
    "Handcrafted+Whisper": "Handcrafted+\nWhisper",
}
MODEL_ORDER = ("LightGBM", "Logistic Regression", "MLP", "SVM")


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


def parse_auc(value: object) -> float:
    match = re.match(r"\s*([0-9]+(?:\.[0-9]+)?)", str(value))
    if not match:
        raise ValueError(f"Could not parse AUC from value: {value!r}")
    return float(match.group(1))


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")


def load_auc_long(friedman_path: Path) -> pd.DataFrame:
    _require_file(friedman_path)
    records: list[dict[str, object]] = []
    for cough_mode, mode_spec in COUGH_MODE_SHEETS.items():
        for panel, sheet_name in mode_spec["sheets"].items():
            table = pd.read_excel(friedman_path, sheet_name=sheet_name)
            required = ["Model", *FEATURE_ORDER]
            missing = [column for column in required if column not in table.columns]
            if missing:
                raise ValueError(f"{friedman_path.name}:{sheet_name} missing columns: {missing}")

            present_models = set(table["Model"].astype(str))
            if present_models != set(MODEL_ORDER):
                raise ValueError(
                    f"{friedman_path.name}:{sheet_name} expected models {MODEL_ORDER}, "
                    f"found {sorted(present_models)}"
                )

            for _, row in table.iterrows():
                model = str(row["Model"])
                for feature_order, feature in enumerate(FEATURE_ORDER, start=1):
                    records.append(
                        {
                            "cough_mode": cough_mode,
                            "cough_mode_label": mode_spec["label"],
                            "panel": panel,
                            "panel_label": PANEL_TITLES[panel],
                            "source_sheet": sheet_name,
                            "model": model,
                            "feature_order": feature_order,
                            "feature": feature,
                            "auc": parse_auc(row[feature]),
                        }
                    )

    auc_long = pd.DataFrame.from_records(records)
    expected_rows = len(COUGH_MODE_SHEETS) * len(PANEL_ORDER) * len(MODEL_ORDER) * len(FEATURE_ORDER)
    if len(auc_long) != expected_rows:
        raise ValueError(f"Expected {expected_rows} AUROC rows, found {len(auc_long)}")
    return auc_long


def _extract_p_label(friedman_text: object) -> str:
    match = re.search(r"(p\s*(?:<|=)\s*[0-9.]+)", str(friedman_text))
    if not match:
        raise ValueError(f"Could not parse Friedman p-value from: {friedman_text!r}")
    return match.group(1)


def load_feature_report(report_path: Path, auc_long: pd.DataFrame) -> pd.DataFrame:
    _require_file(report_path)
    workbook = load_workbook(report_path, read_only=True, data_only=True)
    records: list[dict[str, object]] = []

    try:
        for cough_mode, mode_spec in COUGH_MODE_SHEETS.items():
            for panel, sheet_name in mode_spec["sheets"].items():
                if sheet_name not in workbook.sheetnames:
                    raise ValueError(f"{report_path.name} missing sheet: {sheet_name}")
                sheet = workbook[sheet_name]
                rank_records = []
                friedman_label = None
                kendalls_w_label = None
                for row in sheet.iter_rows(values_only=True):
                    first = row[0]
                    second = row[1] if len(row) > 1 else None
                    if isinstance(first, (int, float)) and isinstance(second, str) and second in FEATURE_ORDER:
                        rank_records.append(
                            {
                                "cough_mode": cough_mode,
                                "panel": panel,
                                "feature": second,
                                "rank": int(first),
                                "mean_auc_report": float(row[2]),
                                "median_auc_report": float(row[3]),
                                "mean_rank": float(row[4]),
                            }
                        )
                    elif first == "Permutation p":
                        friedman_label = "p<0.001" if float(second) < 0.001 else f"p={float(second):.3f}"
                    elif first == "Kendall's W":
                        kendalls_w_label = str(second)

                if len(rank_records) != len(FEATURE_ORDER):
                    raise ValueError(
                        f"{report_path.name}:{sheet_name} expected {len(FEATURE_ORDER)} rank rows, "
                        f"found {len(rank_records)}"
                    )
                if friedman_label is None or kendalls_w_label is None:
                    raise ValueError(f"{report_path.name}:{sheet_name} missing Friedman or Kendall's W summary")

                p_label = _extract_p_label(friedman_label)
                for record in rank_records:
                    record["friedman_label"] = friedman_label
                    record["p_label"] = p_label
                    record["kendalls_w_label"] = kendalls_w_label
                    records.append(record)
    finally:
        workbook.close()

    report = pd.DataFrame.from_records(records)
    report["rank"] = (
        report.groupby(["cough_mode", "panel"], sort=False)["mean_rank"]
        .rank(method="min", ascending=True)
        .astype(int)
    )
    summary = (
        auc_long.groupby(["cough_mode", "panel", "feature"], sort=False)["auc"]
        .agg(mean_auc="mean", median_auc="median")
        .reset_index()
    )
    merged = report.merge(summary, on=["cough_mode", "panel", "feature"], how="left")
    if merged["mean_auc"].isna().any():
        raise ValueError("Feature report contains rows that do not match AUROC source data")
    return merged


def draw_summary_trend_panel(
    ax: plt.Axes,
    auc_long: pd.DataFrame,
    feature_report: pd.DataFrame,
    cough_mode: str,
    panel: str,
    *,
    show_ylabel: bool = True,
    show_xlabel: bool = True,
) -> None:
    panel_data = auc_long.loc[(auc_long["cough_mode"] == cough_mode) & (auc_long["panel"] == panel)].copy()
    panel_report = feature_report.loc[
        (feature_report["cough_mode"] == cough_mode) & (feature_report["panel"] == panel)
    ].copy()
    rank_by_feature = panel_report.set_index("feature")["rank"].to_dict()
    p_label = panel_report["p_label"].iloc[0]

    x_positions = np.arange(len(FEATURE_ORDER))
    x_by_feature = dict(zip(FEATURE_ORDER, x_positions, strict=True))

    for model in MODEL_ORDER:
        model_data = panel_data.loc[panel_data["model"] == model].sort_values("feature_order")
        xs = [x_by_feature[feature] for feature in model_data["feature"]]
        ax.plot(xs, model_data["auc"], color="#b7b7b7", linewidth=0.65, alpha=0.58, zorder=1)

    summary = (
        panel_data.groupby("feature", sort=False)["auc"]
        .agg(
            median="median",
            q25=lambda values: values.quantile(0.25),
            q75=lambda values: values.quantile(0.75),
        )
        .reindex(FEATURE_ORDER)
        .reset_index()
    )
    xs = np.arange(len(summary))
    ax.fill_between(xs, summary["q25"], summary["q75"], color="#2C7FB8", alpha=0.18, linewidth=0)
    ax.plot(xs, summary["median"], color="#1F4E79", linewidth=1.8, marker="o", markersize=4.2, zorder=3)
    ax.vlines(xs, summary["q25"], summary["q75"], color="#1F4E79", linewidth=0.8, alpha=0.65, zorder=2)

    y_min = max(0.0, panel_data["auc"].min() - 0.045)
    data_max = float(panel_data["auc"].max())
    data_span = data_max - y_min
    y_max = data_max + 0.25 * data_span + 0.08
    rank_y = data_max + 0.08 * data_span + 0.02
    for x_pos, feature in zip(xs, summary["feature"], strict=True):
        ax.text(
            x_pos,
            rank_y,
            f"#{int(rank_by_feature[feature])}",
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
    ax.set_xticklabels([FEATURE_LABELS[feature] for feature in FEATURE_ORDER], rotation=0)
    ax.set_xlabel("Feature model" if show_xlabel else "")
    ax.set_ylabel("AUC" if show_ylabel else "")
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.3f"))
    ax.tick_params(axis="both", labelsize=6.2)
    ax.set_ylim(y_min, y_max)
    ax.set_yticks([tick for tick in ax.get_yticks() if y_min <= tick <= min(1.0, y_max)])
    ax.grid(axis="y", color="#e8e8e8", linewidth=0.6)
    for tick, gridline in zip(ax.get_yticks(), ax.get_ygridlines()):
        gridline.set_visible(tick <= data_max + 0.005)


def save_figure_formats(fig: plt.Figure, output_base: Path) -> dict[str, Path]:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    written = {
        "png": output_base.with_suffix(".png"),
        "pdf": output_base.with_suffix(".pdf"),
        "svg": output_base.with_suffix(".svg"),
    }
    fig.savefig(written["png"], dpi=600, bbox_inches="tight")
    fig.savefig(written["pdf"], bbox_inches="tight")
    fig.savefig(written["svg"], bbox_inches="tight")
    plt.close(fig)
    return written


def make_composite_figures(
    output_dir: Path,
    auc_long: pd.DataFrame,
    feature_report: pd.DataFrame,
) -> dict[str, Path]:
    apply_publication_style()
    figure_paths: dict[str, Path] = {}
    legend_handles = [
        mlines.Line2D([], [], color="#b7b7b7", linewidth=0.8, label="Classifier"),
        mlines.Line2D([], [], color="#1F4E79", marker="o", linewidth=1.8, markersize=4.2, label="Median"),
        mpatches.Patch(facecolor="#2C7FB8", alpha=0.18, edgecolor="none", label="IQR"),
    ]

    for cough_mode, mode_spec in COUGH_MODE_SHEETS.items():
        fig, axes = plt.subplots(2, 2, figsize=(8.9, 6.1), constrained_layout=True)
        for index, (ax, panel) in enumerate(zip(axes.flat, PANEL_ORDER, strict=True)):
            draw_summary_trend_panel(
                ax,
                auc_long,
                feature_report,
                cough_mode,
                panel,
                show_ylabel=index % 2 == 0,
                show_xlabel=index >= 2,
            )
            ax.text(
                -0.10,
                1.08,
                f"({chr(ord('a') + index)})",
                transform=ax.transAxes,
                fontweight="bold",
                fontsize=9,
                ha="left",
                va="top",
            )

        fig.suptitle(mode_spec["label"], x=0.015, y=1.02, ha="left", fontsize=9, fontweight="bold")
        fig.legend(
            handles=legend_handles,
            loc="upper right",
            bbox_to_anchor=(0.995, 1.025),
            ncol=3,
            fontsize=6.5,
            handlelength=1.7,
            columnspacing=1.0,
        )
        paths = save_figure_formats(fig, output_dir / f"acoustic_fusion_{cough_mode}_summary_trend_composite")
        figure_paths.update(
            {f"acoustic_fusion_{cough_mode}_summary_trend_composite_{fmt}": path for fmt, path in paths.items()}
        )
    return figure_paths


def write_source_tables(
    output_dir: Path,
    auc_long: pd.DataFrame,
    feature_report: pd.DataFrame,
) -> dict[str, Path]:
    source_dir = output_dir / "source_data"
    source_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "auc_long": source_dir / "acoustic_fusion_auc_long.csv",
        "feature_summary": source_dir / "acoustic_fusion_feature_summary.csv",
        "feature_report": source_dir / "acoustic_fusion_feature_report.csv",
    }
    feature_summary = (
        auc_long.groupby(
            ["cough_mode", "cough_mode_label", "panel", "panel_label", "feature_order", "feature"],
            sort=False,
        )["auc"]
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
            feature_report.loc[
                :, ["cough_mode", "panel", "feature", "rank", "p_label", "kendalls_w_label"]
            ],
            on=["cough_mode", "panel", "feature"],
            how="left",
        )
    )
    auc_long.to_csv(paths["auc_long"], index=False, encoding="utf-8-sig")
    feature_summary.to_csv(paths["feature_summary"], index=False, encoding="utf-8-sig")
    feature_report.to_csv(paths["feature_report"], index=False, encoding="utf-8-sig")
    return paths


def write_figure_annotations(output_dir: Path) -> Path:
    annotation_path = output_dir / "acoustic_fusion_figure_annotations.txt"
    annotation_text = """Fig. | Acoustic feature-fusion performance across cough-type evaluations
Separate composite figures show solicited and longitudinal cough models. In each panel, the x-axis lists four original acoustic feature models and three handcrafted-plus-representation fusion models. Grey lines show the four classifiers (LightGBM, logistic regression, MLP and SVM). The blue line and points show the median AUROC across classifiers, and the shaded band and vertical lines denote the interquartile range. Rank labels indicate the Friedman ranking of feature conditions within each panel; Friedman P values are shown in the upper-left corner. AUROC, area under the receiver operating characteristic curve.
"""
    annotation_path.write_text(annotation_text, encoding="utf-8")
    return annotation_path


def write_manifest(output_dir: Path, paths: dict[str, Path]) -> Path:
    manifest_path = output_dir / "acoustic_fusion_outputs_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", "path", "bytes"])
        writer.writeheader()
        for name, path in sorted(paths.items()):
            writer.writerow({"name": name, "path": str(path), "bytes": path.stat().st_size})
    return manifest_path


def run_workflow(friedman_path: Path, report_path: Path, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "acoustic_fusion_summary_trend.log"
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        force=True,
    )
    logging.info("Reading AUC workbook: %s", friedman_path)
    auc_long = load_auc_long(friedman_path)
    logging.info("Loaded %d AUROC rows", len(auc_long))
    logging.info("Reading feature report: %s", report_path)
    feature_report = load_feature_report(report_path, auc_long)
    source_paths = write_source_tables(output_dir, auc_long, feature_report)
    figure_paths = make_composite_figures(output_dir, auc_long, feature_report)
    annotation_path = write_figure_annotations(output_dir)
    all_paths = {**source_paths, **figure_paths, "annotations": annotation_path, "log": log_path}
    manifest_path = write_manifest(output_dir, all_paths)
    all_paths["manifest"] = manifest_path
    logging.info("Wrote %d outputs", len(all_paths))
    return all_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create acoustic fusion summary-trend figures.")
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
