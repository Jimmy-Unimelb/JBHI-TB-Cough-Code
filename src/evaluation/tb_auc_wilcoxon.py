"""Wilcoxon signed-rank tests for paired TB AUROC condition vectors."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy import stats


DEFAULT_ALPHA = 0.05
EXPECTED_PAIRS = 16
SHEET_NAMES = [
    "Wil_so vs lo_T1_cis",
    "Wil_so vs lo_T1_trans",
    "Wil_so vs lo_T2_cis",
    "Wil_so vs lo_T2_trans",
    "Wil_so vs lo_T3_cis",
    "Wil_so vs lo_T3_trans",
]
AUGMENTATION_COMPARISON_SHEET_NAMES = (
    "Wil_so_T1_cis",
    "Wil_lo_T1_cis",
    "Wil_so_T1_trans",
    "Wil_lo_T1_tran",
    "Wil_so_T3_cis",
    "Wil_lo_T3_cis",
    "Wil_so_T3_trans",
    "Wil_lo_T3_trans",
)


@dataclass(frozen=True)
class ComparisonSpec:
    comparison_id: str
    analysis_group: str
    comparison_label: str
    left_condition: str
    right_condition: str


class WilcoxonOutputPaths(NamedTuple):
    summary_csv: Path
    paired_values_csv: Path
    comparison_spec_csv: Path
    workbook: Path


def _default_specs() -> list[ComparisonSpec]:
    specs: list[ComparisonSpec] = []
    for cohort in ("T1", "T2", "T3"):
        pairs = [
            (f"so_{cohort}_cis", f"lo_{cohort}_cis", "cis cough-type difference"),
            (f"so_{cohort}_cis", f"so_{cohort}_trans", "solicited-trained transfer loss"),
            (f"lo_{cohort}_cis", f"lo_{cohort}_trans", "longitudinal-trained transfer loss"),
            (f"so_{cohort}_trans", f"lo_{cohort}_trans", "trans cough-type difference"),
            (f"so_{cohort}_cis", f"lo_{cohort}_trans", "solicited-test training-mode difference"),
            (f"lo_{cohort}_cis", f"so_{cohort}_trans", "longitudinal-test training-mode difference"),
        ]
        for index, (left, right, label) in enumerate(pairs, start=1):
            specs.append(
                ComparisonSpec(
                    comparison_id=f"{cohort}_within_{index:02d}",
                    analysis_group="within_cohort",
                    comparison_label=f"{cohort}: {label}",
                    left_condition=left,
                    right_condition=right,
                )
            )

    t1_reference_pairs = [
        ("so_T1_cis", "so_T2_cis"),
        ("so_T1_cis", "so_T3_cis"),
        ("so_T1_trans", "so_T2_trans"),
        ("so_T1_trans", "so_T3_trans"),
        ("lo_T1_cis", "lo_T2_cis"),
        ("lo_T1_cis", "lo_T3_cis"),
        ("lo_T1_trans", "lo_T2_trans"),
        ("lo_T1_trans", "lo_T3_trans"),
    ]
    for index, (left, right) in enumerate(t1_reference_pairs, start=1):
        specs.append(
            ComparisonSpec(
                comparison_id=f"T1_reference_{index:02d}",
                analysis_group="T1_reference",
                comparison_label=f"{left} vs {right}",
                left_condition=left,
                right_condition=right,
            )
        )
    return specs


DEFAULT_COMPARISON_SPECS = _default_specs()
COMPARISON_SPEC_REQUIRED_COLUMNS = {"left_condition", "right_condition"}


def parse_auc_value(value: object) -> float:
    """Parse the leading AUROC value from a metric cell."""
    if isinstance(value, (int, float, np.floating)) and not pd.isna(value):
        return float(value)
    match = re.match(r"\s*([0-9]+(?:\.[0-9]+)?)", str(value))
    if not match:
        raise ValueError(f"Cannot parse AUROC from value: {value!r}")
    return float(match.group(1))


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


def load_comparison_specs(spec_table: pd.DataFrame) -> list[ComparisonSpec]:
    """Load comparison specs from instruction columns."""
    missing_columns = COMPARISON_SPEC_REQUIRED_COLUMNS.difference(spec_table.columns)
    if missing_columns:
        raise ValueError(f"Comparison spec is missing columns: {sorted(missing_columns)}")

    specs: list[ComparisonSpec] = []
    for row_index, row in spec_table.reset_index(drop=True).iterrows():
        left_condition = str(row["left_condition"]).strip()
        right_condition = str(row["right_condition"]).strip()
        if not left_condition or left_condition == "nan":
            raise ValueError(f"Missing left_condition in comparison spec row {row_index + 1}")
        if not right_condition or right_condition == "nan":
            raise ValueError(f"Missing right_condition in comparison spec row {row_index + 1}")

        comparison_id = (
            str(row["comparison_id"]).strip()
            if "comparison_id" in spec_table.columns and not pd.isna(row["comparison_id"])
            else f"custom_{row_index + 1:02d}"
        )
        analysis_group = (
            str(row["analysis_group"]).strip()
            if "analysis_group" in spec_table.columns and not pd.isna(row["analysis_group"])
            else "custom"
        )
        comparison_label = (
            str(row["comparison_label"]).strip()
            if "comparison_label" in spec_table.columns and not pd.isna(row["comparison_label"])
            else f"{left_condition} vs {right_condition}"
        )
        specs.append(
            ComparisonSpec(
                comparison_id=comparison_id,
                analysis_group=analysis_group,
                comparison_label=comparison_label,
                left_condition=left_condition,
                right_condition=right_condition,
            )
        )
    if not specs:
        raise ValueError("Comparison spec contains no rows")
    return specs


def read_comparison_specs(path: Path) -> list[ComparisonSpec]:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        table = pd.read_excel(path)
    else:
        table = pd.read_csv(path)
    return load_comparison_specs(table)


def _condition_labels_from_sheet(sheet_name: str) -> tuple[str, str]:
    name_parts = sheet_name.split("_")
    if len(name_parts) != 4:
        raise ValueError(f"Unexpected Wilcoxon sheet name: {sheet_name!r}")
    _, _, cohort, mode = name_parts
    return f"so_{cohort}_{mode}", f"lo_{cohort}_{mode}"


def load_condition_vectors_from_workbook(
    workbook_path: Path,
    *,
    expected_pairs: int = EXPECTED_PAIRS,
) -> dict[str, pd.Series]:
    """Load condition vectors from a filled wilcoxon workbook."""
    workbook_path = Path(workbook_path)
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    missing_sheets = [name for name in SHEET_NAMES if name not in workbook.sheetnames]
    if missing_sheets:
        raise ValueError(f"Workbook is missing sheets: {missing_sheets}")

    condition_vectors: dict[str, pd.Series] = {}
    for sheet_name in SHEET_NAMES:
        worksheet = workbook[sheet_name]
        left_label, right_label = _condition_labels_from_sheet(sheet_name)
        left_rows = []
        right_rows = []
        for row in worksheet.iter_rows(min_row=3, values_only=True):
            if row[2] is None and row[13] is None:
                continue
            left_key = (row[2], row[3])
            right_key = (row[13], row[14])
            if left_key != right_key:
                raise ValueError(
                    f"Unmatched feature/model in {sheet_name}: "
                    f"left={left_key}, right={right_key}"
                )
            left_rows.append((*left_key, parse_auc_value(row[9])))
            right_rows.append((*right_key, parse_auc_value(row[20])))

        if len(left_rows) != expected_pairs:
            raise ValueError(
                f"Expected {expected_pairs} paired rows in {sheet_name}; "
                f"found {len(left_rows)}"
            )
        condition_vectors[left_label] = _rows_to_series(left_rows, left_label)
        condition_vectors[right_label] = _rows_to_series(right_rows, right_label)
    return condition_vectors


def load_augmented_condition_vectors_from_workbooks(
    baseline_workbook_path: Path,
    augmented_workbook_path: Path,
    *,
    baseline_label: str = "baseline",
    augmented_label: str = "augmentation",
    sheet_names: Sequence[str] = AUGMENTATION_COMPARISON_SHEET_NAMES,
    expected_pairs: int = EXPECTED_PAIRS,
) -> dict[str, pd.Series]:
    """Load matched Combined AUROC vectors from baseline and augmentation workbooks."""
    baseline_vectors = _load_single_augmented_workbook_vectors(
        baseline_workbook_path,
        condition_label=baseline_label,
        sheet_names=sheet_names,
        expected_pairs=expected_pairs,
    )
    augmented_vectors = _load_single_augmented_workbook_vectors(
        augmented_workbook_path,
        condition_label=augmented_label,
        sheet_names=sheet_names,
        expected_pairs=expected_pairs,
    )

    for sheet_name in sheet_names:
        baseline_index = baseline_vectors[f"{baseline_label}_{sheet_name}"].index
        augmented_index = augmented_vectors[f"{augmented_label}_{sheet_name}"].index
        if not baseline_index.equals(augmented_index):
            raise ValueError(
                f"Unmatched feature/model rows in {sheet_name}: "
                f"{baseline_label}={list(baseline_index)}, "
                f"{augmented_label}={list(augmented_index)}"
            )

    return {**baseline_vectors, **augmented_vectors}


def build_augmented_vs_baseline_comparison_specs(
    sheet_names: Sequence[str] = AUGMENTATION_COMPARISON_SHEET_NAMES,
    *,
    baseline_label: str = "baseline",
    augmented_label: str = "augmentation",
) -> list[ComparisonSpec]:
    """Build one paired comparison per Wilcoxon-ready sheet."""
    return [
        ComparisonSpec(
            comparison_id=f"{augmented_label}_vs_{baseline_label}_{index:02d}",
            analysis_group="augmentation_vs_baseline",
            comparison_label=f"{sheet_name}: {augmented_label} vs {baseline_label}",
            left_condition=f"{augmented_label}_{sheet_name}",
            right_condition=f"{baseline_label}_{sheet_name}",
        )
        for index, sheet_name in enumerate(sheet_names, start=1)
    ]


def _load_single_augmented_workbook_vectors(
    workbook_path: Path,
    *,
    condition_label: str,
    sheet_names: Sequence[str],
    expected_pairs: int,
) -> dict[str, pd.Series]:
    workbook_path = Path(workbook_path)
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    missing_sheets = [name for name in sheet_names if name not in workbook.sheetnames]
    if missing_sheets:
        raise ValueError(f"Workbook is missing sheets: {missing_sheets}")

    condition_vectors: dict[str, pd.Series] = {}
    for sheet_name in sheet_names:
        worksheet = workbook[sheet_name]
        combined_auc_column = _combined_auc_column(worksheet)
        rows = []
        seen_keys = set()
        for row in worksheet.iter_rows(min_row=3, values_only=True):
            feature = row[2] if len(row) > 2 else None
            model = row[3] if len(row) > 3 else None
            value = row[combined_auc_column - 1] if len(row) >= combined_auc_column else None
            if feature is None and model is None and value is None:
                continue
            key = (str(feature), str(model))
            if key in seen_keys:
                raise ValueError(f"Duplicate feature/model row in {sheet_name}: {key}")
            seen_keys.add(key)
            rows.append((feature, model, parse_auc_value(value)))

        if len(rows) != expected_pairs:
            raise ValueError(
                f"Expected {expected_pairs} paired rows in {sheet_name}; "
                f"found {len(rows)}"
            )
        condition_vectors[f"{condition_label}_{sheet_name}"] = _rows_to_series(
            rows,
            f"{condition_label}_{sheet_name}",
        )
    return condition_vectors


def _combined_auc_column(worksheet) -> int:
    for cell in worksheet[2]:
        if cell.value is not None and "Combined ROC-AUC" in str(cell.value):
            return int(cell.column)
    raise ValueError(f"Cannot find Combined ROC-AUC column in {worksheet.title}")


def _rows_to_series(rows: list[tuple[object, object, float]], name: str) -> pd.Series:
    index = pd.MultiIndex.from_tuples(
        [(str(feature), str(model)) for feature, model, _ in rows],
        names=["feature", "model"],
    )
    values = [float(auc) for _, _, auc in rows]
    return pd.Series(values, index=index, name=name, dtype=float)


def _specs_from_pairs(
    comparison_pairs: Sequence[tuple[str, str]],
) -> list[ComparisonSpec]:
    return [
        ComparisonSpec(
            comparison_id=f"comparison_{index:02d}",
            analysis_group="custom",
            comparison_label=f"{left} vs {right}",
            left_condition=left,
            right_condition=right,
        )
        for index, (left, right) in enumerate(comparison_pairs, start=1)
    ]


def _iqr(values: np.ndarray) -> float:
    return float(np.percentile(values, 75) - np.percentile(values, 25))


def _format_p_value(value: float) -> str:
    if pd.isna(value):
        return "NA"
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def _format_mean_sd(mean_value: float, sd_value: float) -> str:
    return f"{mean_value:.3f} \u00b1 {sd_value:.3f}"


def _interpretation(
    spec: ComparisonSpec,
    median_delta: float,
    q_value: float,
    alpha: float,
) -> str:
    if pd.isna(q_value):
        return "Wilcoxon test was not available for this comparison."
    if q_value >= alpha:
        return (
            f"No significant paired AUROC difference after BH-FDR correction "
            f"(median delta={median_delta:.3f}, q={_format_p_value(q_value)})."
        )
    if median_delta > 0:
        return (
            f"{spec.left_condition} was higher than {spec.right_condition} "
            f"across feature-model pairs (median delta={median_delta:.3f}, "
            f"q={_format_p_value(q_value)})."
        )
    if median_delta < 0:
        return (
            f"{spec.right_condition} was higher than {spec.left_condition} "
            f"across feature-model pairs (median delta={median_delta:.3f}, "
            f"q={_format_p_value(q_value)})."
        )
    return (
        f"Paired AUROC differences were significant but centered near zero "
        f"(median delta={median_delta:.3f}, q={_format_p_value(q_value)})."
    )


def analyze_auc_conditions(
    condition_vectors: dict[str, pd.Series],
    *,
    comparison_specs: Sequence[ComparisonSpec] | None = None,
    comparison_pairs: Sequence[tuple[str, str]] | None = None,
    alpha: float = DEFAULT_ALPHA,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run paired Wilcoxon tests across condition vectors."""
    if comparison_specs is not None and comparison_pairs is not None:
        raise ValueError("Pass either comparison_specs or comparison_pairs, not both")
    specs = list(
        comparison_specs
        if comparison_specs is not None
        else _specs_from_pairs(comparison_pairs)
        if comparison_pairs is not None
        else DEFAULT_COMPARISON_SPECS
    )

    summary_rows = []
    paired_rows = []
    for spec in specs:
        if spec.left_condition not in condition_vectors:
            raise ValueError(f"Missing condition vector: {spec.left_condition}")
        if spec.right_condition not in condition_vectors:
            raise ValueError(f"Missing condition vector: {spec.right_condition}")

        left = condition_vectors[spec.left_condition].astype(float)
        right = condition_vectors[spec.right_condition].astype(float)
        shared_index = left.index.intersection(right.index)
        paired = pd.DataFrame(
            {
                "left_AUROC": left.loc[shared_index],
                "right_AUROC": right.loc[shared_index],
            }
        ).dropna()
        if paired.empty:
            raise ValueError(f"No paired AUROC values for {spec.comparison_id}")

        diff = paired["left_AUROC"].to_numpy(dtype=float) - paired[
            "right_AUROC"
        ].to_numpy(dtype=float)
        left_values = paired["left_AUROC"].to_numpy(dtype=float)
        right_values = paired["right_AUROC"].to_numpy(dtype=float)
        left_mean = float(np.mean(left_values))
        right_mean = float(np.mean(right_values))
        left_sd = float(np.std(left_values, ddof=1)) if len(left_values) > 1 else np.nan
        right_sd = (
            float(np.std(right_values, ddof=1)) if len(right_values) > 1 else np.nan
        )
        try:
            wilcoxon_statistic, p_value = stats.wilcoxon(
                left_values,
                right_values,
                alternative="two-sided",
            )
        except ValueError:
            wilcoxon_statistic, p_value = np.nan, np.nan

        q1, q3 = np.percentile(diff, [25, 75])
        summary_rows.append(
            {
                "comparison_id": spec.comparison_id,
                "analysis_group": spec.analysis_group,
                "comparison_label": spec.comparison_label,
                "left_condition": spec.left_condition,
                "left_mean_AUROC": left_mean,
                "left_SD_AUROC": left_sd,
                "left_AUROC_mean_SD": _format_mean_sd(left_mean, left_sd),
                "right_condition": spec.right_condition,
                "right_mean_AUROC": right_mean,
                "right_SD_AUROC": right_sd,
                "right_AUROC_mean_SD": _format_mean_sd(right_mean, right_sd),
                "n_paired_comparisons": int(len(paired)),
                "mean_delta_AUROC": float(np.mean(diff)),
                "median_delta_AUROC": float(np.median(diff)),
                "IQR_delta_AUROC": float(q3 - q1),
                "delta_Q1_AUROC": float(q1),
                "delta_Q3_AUROC": float(q3),
                "wilcoxon_statistic": float(wilcoxon_statistic),
                "p_value_two_sided": float(p_value),
                "BH_FDR_q_value": np.nan,
                "alternative": "two-sided",
                "direction": "",
                "brief_interpretation": "",
            }
        )

        for (feature, model), values, delta in zip(
            paired.index,
            paired.itertuples(index=False),
            diff,
        ):
            paired_rows.append(
                {
                    "comparison_id": spec.comparison_id,
                    "analysis_group": spec.analysis_group,
                    "comparison_label": spec.comparison_label,
                    "left_condition": spec.left_condition,
                    "right_condition": spec.right_condition,
                    "feature": feature,
                    "model": model,
                    "left_AUROC": float(values.left_AUROC),
                    "right_AUROC": float(values.right_AUROC),
                    "delta_AUROC": float(delta),
                }
            )

    summary = pd.DataFrame(summary_rows)
    summary["BH_FDR_q_value"] = apply_bh_fdr(summary["p_value_two_sided"])
    summary["direction"] = np.select(
        [
            summary["median_delta_AUROC"].gt(0),
            summary["median_delta_AUROC"].lt(0),
        ],
        ["left_higher", "right_higher"],
        default="no_median_difference",
    )
    summary["brief_interpretation"] = [
        _interpretation(spec, median_delta, q_value, alpha)
        for spec, median_delta, q_value in zip(
            specs,
            summary["median_delta_AUROC"],
            summary["BH_FDR_q_value"],
        )
    ]

    paired_values = pd.DataFrame(paired_rows)
    comparison_spec = pd.DataFrame(
        [
            {
                "comparison_id": spec.comparison_id,
                "analysis_group": spec.analysis_group,
                "comparison_label": spec.comparison_label,
                "left_condition": spec.left_condition,
                "right_condition": spec.right_condition,
                "delta_definition": "left_condition - right_condition",
            }
            for spec in specs
        ]
    )
    return summary, paired_values, comparison_spec


def write_wilcoxon_outputs(
    summary: pd.DataFrame,
    paired_values: pd.DataFrame,
    comparison_spec: pd.DataFrame,
    output_prefix: Path,
    *,
    overwrite: bool = False,
) -> WilcoxonOutputPaths:
    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = WilcoxonOutputPaths(
        summary_csv=output_prefix.with_name(f"{output_prefix.name}_summary.csv"),
        paired_values_csv=output_prefix.with_name(
            f"{output_prefix.name}_paired_values.csv"
        ),
        comparison_spec_csv=output_prefix.with_name(
            f"{output_prefix.name}_comparison_spec.csv"
        ),
        workbook=output_prefix.with_suffix(".xlsx"),
    )
    for path in paths:
        if path.exists() and not overwrite:
            raise FileExistsError(f"Output already exists: {path}")

    summary.to_csv(paths.summary_csv, index=False, encoding="utf-8-sig")
    paired_values.to_csv(paths.paired_values_csv, index=False, encoding="utf-8-sig")
    comparison_spec.to_csv(paths.comparison_spec_csv, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(paths.workbook, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Wilcoxon_summary", index=False)
        paired_values.to_excel(writer, sheet_name="Paired_values", index=False)
        comparison_spec.to_excel(writer, sheet_name="Comparison_spec", index=False)
    return paths
