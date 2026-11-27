"""Participant-level paired difference analysis for handcrafted features."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


RESERVED_COLUMNS = {"ID", "filename", "path", "label"}
ALPHA = 0.05
FDR_SOURCE_COLUMNS = {
    "ttest": "p value",
    "wilcoxon": "Wilcoxon p value",
}
RANK_BISERIAL_COLUMN = "Rank-biserial effect size (Solicited - Longitudinal)"


class AnalysisOutputPaths(NamedTuple):
    all_results: Path
    main_results: Path
    summary: Path
    volcano_png: Path
    volcano_pdf: Path
    forest_png: Path
    forest_pdf: Path


def identify_feature_columns(
    table: pd.DataFrame,
    *,
    reserved_columns: Sequence[str] | None = None,
) -> list[str]:
    reserved = set(reserved_columns or RESERVED_COLUMNS)
    return [column for column in table.columns if column not in reserved]


def infer_feature_category(feature_name: str) -> str:
    if feature_name.startswith("delta2_mfcc_"):
        return "Delta-delta MFCC"
    if feature_name.startswith("delta_mfcc_"):
        return "Delta MFCC"
    if feature_name.startswith("mfcc_"):
        return "MFCC"
    if feature_name.startswith("zcr"):
        return "Zero-crossing rate"
    if feature_name.startswith(
        ("centroid", "bandwidth", "rolloff", "flatness", "spec_entropy", "ratio_")
    ):
        return "Spectral"
    return "Other"


def _require_column(table: pd.DataFrame, column: str, *, table_name: str) -> None:
    if column not in table.columns:
        raise ValueError(f"{table_name} is missing required column: {column}")


def validate_feature_inputs(
    solicited: pd.DataFrame,
    longitudinal: pd.DataFrame,
    *,
    participant_col: str,
    expected_feature_count: int = 92,
) -> list[str]:
    _require_column(solicited, participant_col, table_name="Solicited feature table")
    _require_column(
        longitudinal,
        participant_col,
        table_name="Longitudinal feature table",
    )

    reserved_columns = {*RESERVED_COLUMNS, participant_col}
    solicited_features = identify_feature_columns(
        solicited,
        reserved_columns=reserved_columns,
    )
    longitudinal_features = identify_feature_columns(
        longitudinal,
        reserved_columns=reserved_columns,
    )
    if solicited_features != longitudinal_features:
        raise ValueError(
            "Solicited and longitudinal tables must have the same feature columns"
        )
    if len(solicited_features) != expected_feature_count:
        raise ValueError(
            f"Expected {expected_feature_count} feature columns, "
            f"found {len(solicited_features)}"
        )

    for table_name, table in (
        ("Solicited feature table", solicited),
        ("Longitudinal feature table", longitudinal),
    ):
        numeric = table[solicited_features].apply(pd.to_numeric, errors="coerce")
        if numeric.isna().any().any():
            raise ValueError(
                f"{table_name} contains missing or non-numeric feature values"
            )
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError(f"{table_name} contains non-finite feature values")
    return solicited_features


def aggregate_to_participant_medians(
    table: pd.DataFrame,
    *,
    participant_col: str,
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    _require_column(table, participant_col, table_name="Feature table")
    numeric = table[[participant_col, *feature_columns]].copy()
    numeric[list(feature_columns)] = numeric[list(feature_columns)].apply(
        pd.to_numeric,
        errors="coerce",
    )
    return numeric.groupby(participant_col, sort=True)[list(feature_columns)].median()


def apply_bh_fdr(p_values: pd.Series) -> pd.Series:
    valid = p_values.dropna().astype(float)
    q_values = pd.Series(np.nan, index=p_values.index, dtype=float)
    if valid.empty:
        return q_values

    ordered = valid.sort_values()
    n_values = len(ordered)
    ranks = np.arange(1, n_values + 1)
    raw_adjusted = ordered.to_numpy() * n_values / ranks
    adjusted = np.minimum.accumulate(raw_adjusted[::-1])[::-1]
    q_values.loc[ordered.index] = np.clip(adjusted, 0.0, 1.0)
    return q_values


def _iqr(values: np.ndarray) -> float:
    return float(np.percentile(values, 75) - np.percentile(values, 25))


def _direction(mean_diff: float) -> str:
    if mean_diff > 0:
        return "Solicited > Longitudinal"
    if mean_diff < 0:
        return "Solicited < Longitudinal"
    return "No difference"


def matched_pairs_rank_biserial(diff: np.ndarray) -> float:
    nonzero = diff[diff != 0]
    if len(nonzero) == 0:
        return np.nan

    ranks = stats.rankdata(np.abs(nonzero), method="average")
    positive_rank_sum = float(ranks[nonzero > 0].sum())
    negative_rank_sum = float(ranks[nonzero < 0].sum())
    total_rank_sum = positive_rank_sum + negative_rank_sum
    if total_rank_sum == 0:
        return np.nan
    return (positive_rank_sum - negative_rank_sum) / total_rank_sum


def run_paired_tests(
    solicited_medians: pd.DataFrame,
    longitudinal_medians: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    min_pairs: int = 3,
    fdr_source: str = "ttest",
) -> pd.DataFrame:
    if fdr_source not in FDR_SOURCE_COLUMNS:
        raise ValueError(
            "fdr_source must be one of: " + ", ".join(sorted(FDR_SOURCE_COLUMNS))
        )
    rows = []
    shared_ids = solicited_medians.index.intersection(longitudinal_medians.index)
    for feature in feature_columns:
        paired = pd.DataFrame(
            {
                "solicited": solicited_medians.loc[shared_ids, feature],
                "longitudinal": longitudinal_medians.loc[shared_ids, feature],
            }
        ).dropna()
        n_pairs = len(paired)
        base = {
            "Feature": feature,
            "Feature category": infer_feature_category(feature),
            "n pairs": int(n_pairs),
        }
        if n_pairs < min_pairs:
            rows.append(
                {
                    **base,
                    "Solicited median": np.nan,
                    "Longitudinal median": np.nan,
                    "Solicited IQR": np.nan,
                    "Longitudinal IQR": np.nan,
                    "Mean paired difference (Solicited - Longitudinal)": np.nan,
                    "Median paired difference (Solicited - Longitudinal)": np.nan,
                    "95% CI lower": np.nan,
                    "95% CI upper": np.nan,
                    "Cohen's dz": np.nan,
                    RANK_BISERIAL_COLUMN: np.nan,
                    "t statistic": np.nan,
                    "p value": np.nan,
                    "Wilcoxon statistic": np.nan,
                    "Wilcoxon p value": np.nan,
                    "Direction": "Insufficient pairs",
                }
            )
            continue

        solicited = paired["solicited"].to_numpy(dtype=float)
        longitudinal = paired["longitudinal"].to_numpy(dtype=float)
        diff = solicited - longitudinal
        mean_diff = float(np.mean(diff))
        sd_diff = float(np.std(diff, ddof=1))
        se_diff = sd_diff / np.sqrt(n_pairs)
        ci_delta = float(stats.t.ppf(0.975, df=n_pairs - 1) * se_diff)
        t_stat, p_value = stats.ttest_rel(solicited, longitudinal)
        try:
            wilcoxon_stat, wilcoxon_p = stats.wilcoxon(solicited, longitudinal)
        except ValueError:
            wilcoxon_stat, wilcoxon_p = np.nan, np.nan

        rows.append(
            {
                **base,
                "Solicited median": float(np.median(solicited)),
                "Longitudinal median": float(np.median(longitudinal)),
                "Solicited IQR": _iqr(solicited),
                "Longitudinal IQR": _iqr(longitudinal),
                "Mean paired difference (Solicited - Longitudinal)": mean_diff,
                "Median paired difference (Solicited - Longitudinal)": float(
                    np.median(diff)
                ),
                "95% CI lower": mean_diff - ci_delta,
                "95% CI upper": mean_diff + ci_delta,
                "Cohen's dz": mean_diff / sd_diff if sd_diff else np.nan,
                RANK_BISERIAL_COLUMN: matched_pairs_rank_biserial(diff),
                "t statistic": float(t_stat),
                "p value": float(p_value),
                "Wilcoxon statistic": float(wilcoxon_stat),
                "Wilcoxon p value": float(wilcoxon_p),
                "Direction": _direction(mean_diff),
            }
        )

    result = pd.DataFrame(rows)
    result["FDR q value"] = apply_bh_fdr(result[FDR_SOURCE_COLUMNS[fdr_source]])
    return result


def output_paths(output_dir: Path) -> AnalysisOutputPaths:
    return AnalysisOutputPaths(
        all_results=(
            output_dir / "solicited_vs_longitudinal_paired_test_all_92_features.csv"
        ),
        main_results=(
            output_dir / "solicited_vs_longitudinal_paired_test_main_results.csv"
        ),
        summary=output_dir / "solicited_vs_longitudinal_analysis_summary.txt",
        volcano_png=output_dir / "solicited_vs_longitudinal_volcano_plot.png",
        volcano_pdf=output_dir / "solicited_vs_longitudinal_volcano_plot.pdf",
        forest_png=(
            output_dir / "solicited_vs_longitudinal_forest_plot_top_features.png"
        ),
        forest_pdf=(
            output_dir / "solicited_vs_longitudinal_forest_plot_top_features.pdf"
        ),
    )


def create_main_results_table(
    full_results: pd.DataFrame,
    *,
    alpha: float = ALPHA,
    top_n: int = 20,
    p_value_column: str = "p value",
) -> pd.DataFrame:
    sorted_results = full_results.sort_values(
        ["FDR q value", p_value_column],
        na_position="last",
    ).reset_index(drop=True)
    significant = sorted_results[sorted_results["FDR q value"] < alpha]
    if len(significant):
        return significant.reset_index(drop=True)
    return sorted_results.head(top_n).reset_index(drop=True)


def _set_nature_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
        }
    )


def _write_empty_plot(
    *,
    png_path: Path,
    pdf_path: Path,
    xlabel: str,
    ylabel: str | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.text(
        0.5,
        0.5,
        "No valid feature statistics to plot",
        ha="center",
        va="center",
        transform=ax.transAxes,
    )
    ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)


def plot_volcano(
    results: pd.DataFrame,
    *,
    png_path: Path,
    pdf_path: Path,
    top_n_labels: int = 10,
    alpha: float = ALPHA,
) -> None:
    _set_nature_style()
    plot_df = results.dropna(subset=["Cohen's dz", "FDR q value"]).copy()
    if plot_df.empty:
        _write_empty_plot(
            png_path=png_path,
            pdf_path=pdf_path,
            xlabel="Paired Cohen's dz (Solicited - Longitudinal)",
            ylabel="-log10(FDR q value)",
        )
        return

    plot_df["minus_log10_q"] = -np.log10(plot_df["FDR q value"].clip(lower=1e-300))
    plot_df["significant"] = plot_df["FDR q value"] < alpha

    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    colors = np.where(plot_df["significant"], "#B2182B", "#8C8C8C")
    ax.scatter(
        plot_df["Cohen's dz"],
        plot_df["minus_log10_q"],
        s=18,
        c=colors,
        alpha=0.85,
    )
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.axhline(-np.log10(alpha), color="#333333", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Paired Cohen's dz (Solicited - Longitudinal)")
    ax.set_ylabel("-log10(FDR q value)")

    x_min = float(plot_df["Cohen's dz"].min())
    x_max = float(plot_df["Cohen's dz"].max())
    y_min = 0.0
    y_max = float(plot_df["minus_log10_q"].max())
    x_range = x_max - x_min
    y_range = y_max - y_min
    ax.set_xlim(x_min - 0.08 * x_range, x_max + 0.15 * x_range)
    ax.set_ylim(y_min - 0.04 * y_range, y_max + 0.08 * y_range)

    label_df = plot_df.sort_values("FDR q value").head(top_n_labels)
    label_df = label_df.sort_values("minus_log10_q", ascending=False)
    min_label_gap = max(1.0, 0.045 * y_range)
    previous_label_y: float | None = None
    for _, row in label_df.iterrows():
        desired_y = float(row["minus_log10_q"])
        label_y = min(desired_y, y_max + 0.04 * y_range)
        if previous_label_y is not None and label_y > previous_label_y - min_label_gap:
            label_y = previous_label_y - min_label_gap
        previous_label_y = label_y

        point_x = float(row["Cohen's dz"])
        label_x = point_x + 0.025 * x_range
        ax.annotate(
            row["Feature"],
            xy=(point_x, desired_y),
            xytext=(label_x, label_y),
            textcoords="data",
            fontsize=6,
            ha="left",
            va="center",
            arrowprops={
                "arrowstyle": "-",
                "color": "#555555",
                "linewidth": 0.4,
                "shrinkA": 0,
                "shrinkB": 2,
            },
        )

    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)


def plot_forest(
    results: pd.DataFrame,
    *,
    png_path: Path,
    pdf_path: Path,
    top_n: int = 20,
    alpha: float = ALPHA,
) -> None:
    _set_nature_style()
    significant = results[results["FDR q value"] < alpha]
    source = significant if len(significant) >= 10 else results
    plot_df = source.sort_values(
        ["FDR q value", "p value"],
        na_position="last",
    ).head(top_n).dropna(
        subset=[
            "Mean paired difference (Solicited - Longitudinal)",
            "95% CI lower",
            "95% CI upper",
        ]
    )
    if plot_df.empty:
        _write_empty_plot(
            png_path=png_path,
            pdf_path=pdf_path,
            xlabel="Mean paired difference (Solicited - Longitudinal)",
        )
        return

    plot_df = plot_df.sort_values(
        "Mean paired difference (Solicited - Longitudinal)"
    )

    y_values = np.arange(len(plot_df))
    mean = plot_df[
        "Mean paired difference (Solicited - Longitudinal)"
    ].to_numpy(dtype=float)
    lower = plot_df["95% CI lower"].to_numpy(dtype=float)
    upper = plot_df["95% CI upper"].to_numpy(dtype=float)
    xerr = np.vstack([mean - lower, upper - mean])

    fig_height = max(3.2, 0.24 * len(plot_df) + 1.0)
    fig, ax = plt.subplots(figsize=(5.2, fig_height))
    ax.errorbar(
        mean,
        y_values,
        xerr=xerr,
        fmt="o",
        color="#2166AC",
        ecolor="#4D4D4D",
        markersize=3,
    )
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_yticks(y_values)
    ax.set_yticklabels(plot_df["Feature"])
    ax.set_xlabel("Mean paired difference (Solicited - Longitudinal)")

    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)


def run_solicited_longitudinal_analysis(
    *,
    solicited_input: Path,
    longitudinal_input: Path,
    output_dir: Path,
    participant_col: str = "ID",
    overwrite: bool = False,
    top_n_labels: int = 10,
    top_n_forest: int = 20,
    fdr_source: str = "ttest",
) -> dict[str, object]:
    if fdr_source not in FDR_SOURCE_COLUMNS:
        raise ValueError(
            "fdr_source must be one of: " + ", ".join(sorted(FDR_SOURCE_COLUMNS))
        )
    paths = output_paths(output_dir)
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Output files already exist: {existing}")

    solicited = pd.read_csv(solicited_input)
    longitudinal = pd.read_csv(longitudinal_input)
    feature_columns = validate_feature_inputs(
        solicited,
        longitudinal,
        participant_col=participant_col,
    )
    solicited_medians = aggregate_to_participant_medians(
        solicited,
        participant_col=participant_col,
        feature_columns=feature_columns,
    )
    longitudinal_medians = aggregate_to_participant_medians(
        longitudinal,
        participant_col=participant_col,
        feature_columns=feature_columns,
    )
    shared_ids = solicited_medians.index.intersection(longitudinal_medians.index)

    full_results = run_paired_tests(
        solicited_medians,
        longitudinal_medians,
        feature_columns=feature_columns,
        fdr_source=fdr_source,
    )
    fdr_p_value_column = FDR_SOURCE_COLUMNS[fdr_source]
    full_results = full_results.sort_values(
        ["FDR q value", fdr_p_value_column],
        na_position="last",
    )
    main_results = create_main_results_table(
        full_results,
        p_value_column=fdr_p_value_column,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    full_results.to_csv(paths.all_results, index=False)
    main_results.to_csv(paths.main_results, index=False)
    plot_volcano(
        full_results,
        png_path=paths.volcano_png,
        pdf_path=paths.volcano_pdf,
        top_n_labels=top_n_labels,
    )
    plot_forest(
        full_results,
        png_path=paths.forest_png,
        pdf_path=paths.forest_pdf,
        top_n=top_n_forest,
    )

    n_significant = int((full_results["FDR q value"] < ALPHA).sum())
    summary = (
        "Solicited vs longitudinal paired handcrafted feature analysis\n"
        f"Solicited input: {solicited_input}\n"
        f"Longitudinal input: {longitudinal_input}\n"
        f"Participants included: {len(shared_ids)}\n"
        f"Features tested: {len(feature_columns)}\n"
        f"FDR-significant features: {n_significant}\n"
        f"FDR p-value source: {fdr_source} ({fdr_p_value_column})\n"
        "Difference convention: Solicited - Longitudinal\n"
    )
    paths.summary.write_text(summary, encoding="utf-8")

    return {
        "participants_included": len(shared_ids),
        "features_tested": len(feature_columns),
        "fdr_significant_features": n_significant,
        "paths": paths,
    }
