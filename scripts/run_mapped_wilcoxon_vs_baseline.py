#!/usr/bin/env python
"""Mapped Wilcoxon comparisons for fused/clinical workbooks vs baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.tb_auc_wilcoxon import (  # noqa: E402
    AUGMENTATION_COMPARISON_SHEET_NAMES,
    ComparisonSpec,
    analyze_auc_conditions,
    parse_auc_value,
    write_wilcoxon_outputs,
)


PRESETS = {
    "fused": {
        "workbook": Path("fused") / "wilcoxon_fused_metrics_summary.xlsx",
        "output_prefix": Path("fused") / "fused_mapped_vs_baseline_wilcoxon_results",
        "label": "fused",
        "feature_map": {
            "hubert_handcrafted": "HuBERT",
            "wav2vec_handcrafted": "Wav2vec",
            "whisper_handcrafted": "Whisper",
        },
        "expected_pairs": 12,
    },
    "clinical_external": {
        "workbook": Path("clinical_external") / "wilcoxon_clinical_external_metrics_summary.xlsx",
        "output_prefix": Path("clinical_external") / "clinical_external_mapped_vs_baseline_wilcoxon_results",
        "label": "clinical_external",
        "feature_map": {
            "handcrafted_clinical": "Handcrafted",
            "hubert_clinical": "HuBERT",
            "wav2vec_clinical": "Wav2vec",
            "whisper_clinical": "Whisper",
        },
        "expected_pairs": 16,
    },
    "clinical_full": {
        "workbook": Path("clinical_full") / "wilcoxon_clinical_full_metrics_summary.xlsx",
        "output_prefix": Path("clinical_full") / "clinical_full_mapped_vs_baseline_wilcoxon_results",
        "label": "clinical_full",
        "feature_map": {
            "handcrafted_clinical": "Handcrafted",
            "hubert_clinical": "HuBERT",
            "wav2vec_clinical": "Wav2vec",
            "whisper_clinical": "Whisper",
        },
        "expected_pairs": 16,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--preset",
        choices=[*PRESETS, "all"],
        default="all",
        help="Mapped comparison preset to run.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


def _available_sheets(path: Path) -> list[str]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    return list(workbook.sheetnames)


def _load_mapped_vectors(
    *,
    baseline_path: Path,
    comparator_path: Path,
    comparator_label: str,
    feature_map: dict[str, str],
    expected_pairs: int,
) -> tuple[dict[str, pd.Series], list[str]]:
    baseline_sheets = set(_available_sheets(baseline_path))
    comparator_sheets = set(_available_sheets(comparator_path))
    sheet_names = [
        sheet
        for sheet in AUGMENTATION_COMPARISON_SHEET_NAMES
        if sheet in baseline_sheets and sheet in comparator_sheets
    ]
    if not sheet_names:
        raise ValueError(f"No common comparison sheets for {comparator_path}")

    baseline_vectors = _load_workbook_vectors(
        baseline_path,
        label="baseline",
        sheet_names=sheet_names,
        feature_map=None,
        allowed_features=set(feature_map.values()),
        expected_pairs=expected_pairs,
    )
    comparator_vectors = _load_workbook_vectors(
        comparator_path,
        label=comparator_label,
        sheet_names=sheet_names,
        feature_map=feature_map,
        allowed_features=None,
        expected_pairs=expected_pairs,
    )

    for sheet_name in sheet_names:
        baseline_key = f"baseline_{sheet_name}"
        comparator_key = f"{comparator_label}_{sheet_name}"
        if not baseline_vectors[baseline_key].index.equals(comparator_vectors[comparator_key].index):
            raise ValueError(
                f"Mapped feature/model mismatch in {sheet_name}: "
                f"baseline={list(baseline_vectors[baseline_key].index)}, "
                f"{comparator_label}={list(comparator_vectors[comparator_key].index)}"
            )
    return {**baseline_vectors, **comparator_vectors}, sheet_names


def _load_workbook_vectors(
    path: Path,
    *,
    label: str,
    sheet_names: list[str],
    feature_map: dict[str, str] | None,
    allowed_features: set[str] | None,
    expected_pairs: int,
) -> dict[str, pd.Series]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    vectors = {}
    for sheet_name in sheet_names:
        worksheet = workbook[sheet_name]
        auc_column = _combined_auc_column(worksheet)
        rows = []
        for row in worksheet.iter_rows(min_row=3, values_only=True):
            feature = row[2] if len(row) > 2 else None
            model = row[3] if len(row) > 3 else None
            value = row[auc_column - 1] if len(row) >= auc_column else None
            if feature is None and model is None and value is None:
                continue
            mapped_feature = feature_map[str(feature)] if feature_map is not None else str(feature)
            if allowed_features is not None and mapped_feature not in allowed_features:
                continue
            rows.append((mapped_feature, str(model), parse_auc_value(value)))

        if len(rows) != expected_pairs:
            raise ValueError(
                f"{path.name}:{sheet_name} expected {expected_pairs} rows after mapping; "
                f"found {len(rows)}"
            )
        index = pd.MultiIndex.from_tuples(
            [(feature, model) for feature, model, _ in rows],
            names=["feature", "model"],
        )
        vectors[f"{label}_{sheet_name}"] = pd.Series(
            [auc for _, _, auc in rows],
            index=index,
            name=f"{label}_{sheet_name}",
            dtype=float,
        ).sort_index()
    return vectors


def _combined_auc_column(worksheet) -> int:
    for cell in worksheet[2]:
        if cell.value is not None and "Combined ROC-AUC" in str(cell.value):
            return int(cell.column)
    raise ValueError(f"Cannot find Combined ROC-AUC column in {worksheet.title}")


def _comparison_specs(label: str, sheet_names: list[str]) -> list[ComparisonSpec]:
    return [
        ComparisonSpec(
            comparison_id=f"{label}_mapped_vs_baseline_{index:02d}",
            analysis_group="mapped_vs_baseline",
            comparison_label=f"{sheet_name}: {label} mapped vs baseline",
            left_condition=f"{label}_{sheet_name}",
            right_condition=f"baseline_{sheet_name}",
        )
        for index, sheet_name in enumerate(sheet_names, start=1)
    ]


def _write_mapping_csv(output_prefix: Path, feature_map: dict[str, str]) -> Path:
    path = output_prefix.with_name(f"{output_prefix.name}_feature_mapping.csv")
    rows = [
        {"comparator_feature": comparator, "baseline_feature": baseline}
        for comparator, baseline in feature_map.items()
    ]
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def run_preset(name: str, *, input_root: Path, output_dir: Path, overwrite: bool) -> None:
    config = PRESETS[name]
    output_prefix = output_dir / config["output_prefix"]
    vectors, sheet_names = _load_mapped_vectors(
        baseline_path=input_root / "wilcoxon_baseline_metrics_summary.xlsx",
        comparator_path=input_root / config["workbook"],
        comparator_label=config["label"],
        feature_map=config["feature_map"],
        expected_pairs=config["expected_pairs"],
    )
    summary, paired_values, comparison_spec = analyze_auc_conditions(
        vectors,
        comparison_specs=_comparison_specs(config["label"], sheet_names),
    )
    paths = write_wilcoxon_outputs(
        summary,
        paired_values,
        comparison_spec,
        output_prefix,
        overwrite=overwrite,
    )
    mapping_csv = _write_mapping_csv(output_prefix, config["feature_map"])
    print(f"[{name}] sheets={len(sheet_names)}, expected_pairs={config['expected_pairs']}")
    print(f"[{name}] Wrote summary CSV: {paths.summary_csv}")
    print(f"[{name}] Wrote paired-values CSV: {paths.paired_values_csv}")
    print(f"[{name}] Wrote comparison-spec CSV: {paths.comparison_spec_csv}")
    print(f"[{name}] Wrote feature-mapping CSV: {mapping_csv}")
    print(f"[{name}] Wrote workbook: {paths.workbook}")
    print(
        f"[{name}] Diagnostics: summary_rows={len(summary)}, "
        f"paired_value_rows={len(paired_values)}, comparison_spec_rows={len(comparison_spec)}"
    )


def main() -> int:
    args = parse_args()
    presets = PRESETS if args.preset == "all" else [args.preset]
    for preset in presets:
        run_preset(preset, input_root=args.input_root, output_dir=args.output_dir, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
