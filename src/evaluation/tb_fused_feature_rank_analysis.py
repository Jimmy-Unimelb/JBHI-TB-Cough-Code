"""Descriptive rank and Friedman analyses for fused TB feature workbooks."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from scipy import stats

from src.evaluation.tb_auc_wilcoxon import (
    AUGMENTATION_COMPARISON_SHEET_NAMES,
    apply_bh_fdr,
    parse_auc_value,
)


BASELINE_FEATURES = ("Handcrafted", "Wav2vec", "HuBERT", "Whisper")
FUSION_FEATURE_MAP = {
    "wav2vec_handcrafted": "Handcrafted+Wav2vec",
    "hubert_handcrafted": "Handcrafted+HuBERT",
    "whisper_handcrafted": "Handcrafted+Whisper",
}
FEATURE_CONDITIONS = (
    "Handcrafted",
    "Wav2vec",
    "HuBERT",
    "Whisper",
    "Handcrafted+Wav2vec",
    "Handcrafted+HuBERT",
    "Handcrafted+Whisper",
)
FUSION_DELTA_PAIRS = (
    (
        "fusion_vs_handcrafted",
        "Handcrafted+Wav2vec",
        "Handcrafted",
    ),
    (
        "fusion_vs_handcrafted",
        "Handcrafted+HuBERT",
        "Handcrafted",
    ),
    (
        "fusion_vs_handcrafted",
        "Handcrafted+Whisper",
        "Handcrafted",
    ),
    (
        "fusion_vs_embedding_only",
        "Handcrafted+Wav2vec",
        "Wav2vec",
    ),
    (
        "fusion_vs_embedding_only",
        "Handcrafted+HuBERT",
        "HuBERT",
    ),
    (
        "fusion_vs_embedding_only",
        "Handcrafted+Whisper",
        "Whisper",
    ),
)


def analyze_fused_feature_ranks(
    baseline_workbook: Path,
    fused_workbook: Path,
    *,
    sheet_names: Sequence[str] = AUGMENTATION_COMPARISON_SHEET_NAMES,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Analyze each sheet independently across baseline and fusion features."""
    baseline = _load_feature_auc_tables(
        baseline_workbook,
        sheet_names=sheet_names,
        feature_map={feature: feature for feature in BASELINE_FEATURES},
        allowed_features=set(BASELINE_FEATURES),
    )
    fused = _load_feature_auc_tables(
        fused_workbook,
        sheet_names=sheet_names,
        feature_map=FUSION_FEATURE_MAP,
        allowed_features=set(FUSION_FEATURE_MAP),
    )

    common_sheets = [sheet for sheet in sheet_names if sheet in baseline and sheet in fused]
    if not common_sheets:
        raise ValueError("No common sheets were available for fused rank analysis")

    summary_rows = []
    delta_rows = []
    friedman_rows = []
    long_rows = []
    for sheet_name in common_sheets:
        wide = _sheet_wide_table(sheet_name, baseline[sheet_name], fused[sheet_name])
        ranks = wide.rank(axis=1, ascending=False, method="average")

        for model in wide.index:
            for condition in FEATURE_CONDITIONS:
                long_rows.append(
                    {
                        "sheet": sheet_name,
                        "model": model,
                        "feature_condition": condition,
                        "AUROC": float(wide.loc[model, condition]),
                        "auc_ci_text": _auc_ci_text(
                            sheet_name,
                            model,
                            condition,
                            baseline[sheet_name],
                            fused[sheet_name],
                        ),
                        "rank_within_model": float(ranks.loc[model, condition]),
                    }
                )

        mean_ranks = ranks.mean(axis=0)
        rank_positions = mean_ranks.rank(method="min").astype(int)
        for condition in FEATURE_CONDITIONS:
            values = wide[condition].to_numpy(dtype=float)
            condition_ranks = ranks[condition].to_numpy(dtype=float)
            summary_rows.append(
                {
                    "sheet": sheet_name,
                    "feature_condition": condition,
                    "n_classifier_blocks": int(len(values)),
                    "mean_AUROC": float(np.mean(values)),
                    "median_AUROC": float(np.median(values)),
                    "SD_AUROC": _sample_sd(values),
                    "min_AUROC": float(np.min(values)),
                    "max_AUROC": float(np.max(values)),
                    "mean_rank": float(np.mean(condition_ranks)),
                    "median_rank": float(np.median(condition_ranks)),
                    "rank_position_by_mean_rank": int(rank_positions[condition]),
                    "best_rank_count": int(np.sum(condition_ranks == 1.0)),
                    "rank_note": "1 = highest AUROC within classifier block",
                }
            )

        for group, left_condition, right_condition in FUSION_DELTA_PAIRS:
            left = wide[left_condition].astype(float)
            right = wide[right_condition].astype(float)
            diff = left - right
            q1, q3 = np.percentile(diff.to_numpy(dtype=float), [25, 75])
            delta_rows.append(
                {
                    "sheet": sheet_name,
                    "comparison_group": group,
                    "comparison": f"{left_condition} vs {right_condition}",
                    "left_condition": left_condition,
                    "right_condition": right_condition,
                    "delta_definition": "left_condition - right_condition",
                    "n_classifier_blocks": int(len(diff)),
                    "left_mean_AUROC": float(left.mean()),
                    "right_mean_AUROC": float(right.mean()),
                    "mean_delta_AUROC": float(diff.mean()),
                    "median_delta_AUROC": float(diff.median()),
                    "IQR_delta_AUROC": float(q3 - q1),
                    "delta_Q1_AUROC": float(q1),
                    "delta_Q3_AUROC": float(q3),
                    "positive_count": int((diff > 0).sum()),
                    "negative_count": int((diff < 0).sum()),
                    "zero_count": int((diff == 0).sum()),
                }
            )

        statistic, p_value = stats.friedmanchisquare(
            *[wide[condition].to_numpy(dtype=float) for condition in FEATURE_CONDITIONS]
        )
        friedman_rows.append(
            {
                "sheet": sheet_name,
                "comparison": "feature_condition",
                "block": "classifier_model",
                "n_blocks": int(len(wide)),
                "n_conditions": int(len(FEATURE_CONDITIONS)),
                "friedman_statistic": float(statistic),
                "p_value": float(p_value),
                "rank_note": "1 = highest AUROC within classifier block",
                "conditions_compared": "; ".join(FEATURE_CONDITIONS),
            }
        )

    friedman = pd.DataFrame(friedman_rows)
    friedman.insert(
        friedman.columns.get_loc("p_value") + 1,
        "BH_FDR_q_value",
        apply_bh_fdr(friedman["p_value"]),
    )

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(delta_rows),
        friedman,
        pd.DataFrame(long_rows),
    )


def write_fused_feature_rank_outputs(
    summary: pd.DataFrame,
    deltas: pd.DataFrame,
    friedman: pd.DataFrame,
    long_values: pd.DataFrame,
    output_prefix: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Write descriptive rank, delta, and Friedman outputs."""
    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary_csv": output_prefix.with_name(
            f"{output_prefix.name}_descriptive_rank_summary.csv"
        ),
        "deltas_csv": output_prefix.with_name(
            f"{output_prefix.name}_descriptive_deltas.csv"
        ),
        "friedman_csv": output_prefix.with_name(
            f"{output_prefix.name}_friedman.csv"
        ),
        "long_values_csv": output_prefix.with_name(
            f"{output_prefix.name}_long_values.csv"
        ),
        "feature_mapping_csv": output_prefix.with_name(
            f"{output_prefix.name}_feature_mapping.csv"
        ),
        "workbook": output_prefix.with_suffix(".xlsx"),
    }
    for path in paths.values():
        if path.exists() and not overwrite:
            raise FileExistsError(f"Output already exists: {path}")

    summary.to_csv(paths["summary_csv"], index=False, encoding="utf-8-sig")
    deltas.to_csv(paths["deltas_csv"], index=False, encoding="utf-8-sig")
    friedman.to_csv(paths["friedman_csv"], index=False, encoding="utf-8-sig")
    long_values.to_csv(paths["long_values_csv"], index=False, encoding="utf-8-sig")
    _feature_mapping_table().to_csv(
        paths["feature_mapping_csv"],
        index=False,
        encoding="utf-8-sig",
    )
    with pd.ExcelWriter(paths["workbook"], engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="descriptive_rank_summary", index=False)
        deltas.to_excel(writer, sheet_name="descriptive_deltas", index=False)
        friedman.to_excel(writer, sheet_name="friedman", index=False)
        long_values.to_excel(writer, sheet_name="long_values", index=False)
    return paths


def write_fused_longitudinal_style_friedman_outputs(
    long_values: pd.DataFrame,
    output_dir: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Write friedman.xlsx and a longitudinal_friedman-style report workbook."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "friedman_workbook": output_dir / "friedman.xlsx",
        "report_workbook": output_dir / "friedman_feature_report.xlsx",
    }
    for path in paths.values():
        if path.exists() and not overwrite:
            raise FileExistsError(f"Output already exists: {path}")

    matrix_tables = _matrix_tables_from_long_values(long_values)
    _write_friedman_matrix_workbook(long_values, matrix_tables, paths["friedman_workbook"])
    _write_friedman_report_workbook(matrix_tables, paths["report_workbook"])
    return paths


def _load_feature_auc_tables(
    workbook_path: Path,
    *,
    sheet_names: Sequence[str],
    feature_map: dict[str, str],
    allowed_features: set[str],
) -> dict[str, pd.DataFrame]:
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    tables = {}
    for sheet_name in sheet_names:
        if sheet_name not in workbook.sheetnames:
            continue
        worksheet = workbook[sheet_name]
        auc_column = _combined_auc_column(worksheet)
        rows = []
        for row in worksheet.iter_rows(min_row=3, values_only=True):
            feature = row[2] if len(row) > 2 else None
            model = row[3] if len(row) > 3 else None
            value = row[auc_column - 1] if len(row) >= auc_column else None
            if feature is None and model is None and value is None:
                continue
            source_feature = str(feature)
            if source_feature not in allowed_features:
                continue
            rows.append(
                {
                    "source_feature": source_feature,
                    "feature_condition": feature_map[source_feature],
                    "model": str(model),
                    "AUROC": parse_auc_value(value),
                    "auc_ci_text": str(value),
                }
            )
        if rows:
            table = pd.DataFrame(rows)
            duplicated = table.duplicated(["feature_condition", "model"])
            if duplicated.any():
                duplicates = table.loc[duplicated, ["feature_condition", "model"]]
                raise ValueError(
                    f"Duplicate feature/model rows in {sheet_name}: "
                    f"{duplicates.to_dict(orient='records')}"
                )
            tables[sheet_name] = table
    return tables


def _sheet_wide_table(
    sheet_name: str,
    baseline: pd.DataFrame,
    fused: pd.DataFrame,
) -> pd.DataFrame:
    table = pd.concat([baseline, fused], ignore_index=True)
    wide = table.pivot(
        index="model",
        columns="feature_condition",
        values="AUROC",
    )
    missing = [condition for condition in FEATURE_CONDITIONS if condition not in wide]
    if missing:
        raise ValueError(f"{sheet_name} is missing feature conditions: {missing}")
    wide = wide.loc[:, list(FEATURE_CONDITIONS)].dropna()
    if wide.shape != (4, 7):
        raise ValueError(
            f"{sheet_name} expected a 4 classifier x 7 condition table; "
            f"found {wide.shape}"
        )
    return wide.sort_index()


def _auc_ci_text(
    sheet_name: str,
    model: str,
    condition: str,
    baseline: pd.DataFrame,
    fused: pd.DataFrame,
) -> str:
    table = pd.concat([baseline, fused], ignore_index=True)
    match = table.loc[
        table["model"].eq(model) & table["feature_condition"].eq(condition),
        "auc_ci_text",
    ]
    if match.empty:
        raise ValueError(f"Missing AUROC CI text for {sheet_name}: {model}, {condition}")
    return str(match.iloc[0])


def _matrix_tables_from_long_values(long_values: pd.DataFrame) -> dict[str, pd.DataFrame]:
    required = {"sheet", "model", "feature_condition", "AUROC"}
    missing = required.difference(long_values.columns)
    if missing:
        raise ValueError(f"long_values is missing columns: {sorted(missing)}")

    tables = {}
    for sheet_name, sheet_values in long_values.groupby("sheet", sort=False):
        numeric = sheet_values.pivot(
            index="model",
            columns="feature_condition",
            values="AUROC",
        )
        missing_conditions = [
            condition for condition in FEATURE_CONDITIONS if condition not in numeric
        ]
        if missing_conditions:
            raise ValueError(f"{sheet_name} is missing conditions: {missing_conditions}")
        numeric = numeric.loc[:, list(FEATURE_CONDITIONS)].sort_index()
        if numeric.shape != (4, 7):
            raise ValueError(
                f"{sheet_name} expected a 4 classifier x 7 condition table; "
                f"found {numeric.shape}"
            )

        if "auc_ci_text" in sheet_values.columns:
            text = sheet_values.pivot(
                index="model",
                columns="feature_condition",
                values="auc_ci_text",
            ).loc[numeric.index, list(FEATURE_CONDITIONS)]
        else:
            text = numeric.applymap(lambda value: f"{value:.3f}")
        tables[sheet_name] = {"numeric": numeric, "text": text}
    return tables


def _write_friedman_matrix_workbook(
    long_values: pd.DataFrame,
    matrix_tables: dict[str, dict[str, pd.DataFrame]],
    path: Path,
) -> None:
    wb = Workbook()
    sheet = wb.active
    sheet.title = "Sheet1"
    for column_index, value in enumerate(long_values.columns, start=1):
        sheet.cell(row=1, column=column_index, value=value)
    for row_index, row in enumerate(long_values.itertuples(index=False, name=None), start=2):
        for column_index, value in enumerate(row, start=1):
            sheet.cell(row=row_index, column=column_index, value=value)

    for sheet_name, tables in matrix_tables.items():
        ws = wb.create_sheet(sheet_name)
        ws.append(["Feature", "Model", *FEATURE_CONDITIONS])
        text = tables["text"]
        for model, row in text.iterrows():
            ws.append(["Classifier block", model, *[row[condition] for condition in FEATURE_CONDITIONS]])
    wb.save(path)


def _write_friedman_report_workbook(
    matrix_tables: dict[str, dict[str, pd.DataFrame]],
    path: Path,
) -> None:
    wb = Workbook()
    wb.remove(wb.active)
    for sheet_name, tables in matrix_tables.items():
        ws = wb.create_sheet(sheet_name)
        numeric = tables["numeric"]
        ranks = numeric.rank(axis=1, ascending=False, method="average")
        rank_summary = _rank_summary(numeric, ranks)
        statistic, p_value = stats.friedmanchisquare(
            *[numeric[condition].to_numpy(dtype=float) for condition in FEATURE_CONDITIONS]
        )
        kendall_w = float(statistic) / (len(numeric) * (len(FEATURE_CONDITIONS) - 1))

        ws.append(["1. Friedman overall comparison", None, None, None, None])
        ws.append([None, None, None, None, None])
        ws.append(["Rank", "setting", "Mean AUC", "Median AUC", "Mean rank"])
        for row in rank_summary.itertuples(index=False):
            ws.append(
                [
                    int(row.Rank),
                    row.setting,
                    float(row.Mean_AUC),
                    float(row.Median_AUC),
                    float(row.Mean_rank),
                ]
            )
        ws.append([None, None, None, None, None])
        ws.append([None, None, None, None, None])
        df = len(FEATURE_CONDITIONS) - 1
        ws.append(["Friedman test:", f"\u03c7\u00b2({df}) = {statistic:.3f}, p = {_format_p_value(float(p_value))}", None, None, None])
        ws.append(["Kendall's W:", f"W = {kendall_w:.3f}", None, None, None])
        ws.append([None, None, None, None, None])
        ws.append([None, None, None, None, None])
        ws.append(["2. Pairwise Wilcoxon comparisons", None, None, None, None])
        ws.append([None, None, None, None, None])
        ws.append(["Comparison", "Mean \u0394AUC", "Median \u0394AUC", "Wilcoxon p, two-sided", None])
        for left, right in combinations(rank_summary["setting"], 2):
            diff = numeric[left].astype(float) - numeric[right].astype(float)
            try:
                _, wilcoxon_p = stats.wilcoxon(
                    numeric[left].astype(float),
                    numeric[right].astype(float),
                    alternative="two-sided",
                )
            except ValueError:
                wilcoxon_p = np.nan
            ws.append(
                [
                    f"{left} vs {right}",
                    float(diff.mean()),
                    float(diff.median()),
                    float(wilcoxon_p),
                    None,
                ]
            )
        ws.append([None, None, None, None, None])
    wb.save(path)


def _rank_summary(numeric: pd.DataFrame, ranks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for condition in FEATURE_CONDITIONS:
        rows.append(
            {
                "setting": condition,
                "Mean_AUC": float(numeric[condition].mean()),
                "Median_AUC": float(numeric[condition].median()),
                "Mean_rank": float(ranks[condition].mean()),
            }
        )
    summary = pd.DataFrame(rows).sort_values(
        ["Mean_rank", "Median_AUC", "Mean_AUC"],
        ascending=[True, False, False],
        kind="stable",
    )
    summary.insert(
        0,
        "Rank",
        summary["Mean_rank"].rank(method="min", ascending=True).astype(int),
    )
    return summary


def _format_p_value(value: float) -> str:
    if pd.isna(value):
        return "NA"
    if value < 0.001:
        return "< 0.001"
    return f"{value:.3f}"


def _combined_auc_column(worksheet) -> int:
    for cell in worksheet[2]:
        if cell.value is not None and "Combined ROC-AUC" in str(cell.value):
            return int(cell.column)
    raise ValueError(f"Cannot find Combined ROC-AUC column in {worksheet.title}")


def _sample_sd(values: np.ndarray) -> float:
    if len(values) <= 1:
        return np.nan
    return float(np.std(values, ddof=1))


def _feature_mapping_table() -> pd.DataFrame:
    rows = [
        {
            "source_workbook": "baseline",
            "source_feature": feature,
            "feature_condition": feature,
        }
        for feature in BASELINE_FEATURES
    ]
    rows.extend(
        {
            "source_workbook": "fused",
            "source_feature": source,
            "feature_condition": condition,
        }
        for source, condition in FUSION_FEATURE_MAP.items()
    )
    return pd.DataFrame(rows)
