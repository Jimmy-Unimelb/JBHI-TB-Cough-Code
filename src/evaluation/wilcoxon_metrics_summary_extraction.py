"""Extract Wilcoxon-ready metric sheets from a TB metrics summary workbook."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Sequence

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font


KEY_COLUMN_COUNT = 5
SOLICITED_METRIC_COLUMNS = tuple(range(6, 11))
LONGITUDINAL_METRIC_COLUMNS = tuple(range(11, 16))
DEFAULT_COHORTS = ("T1", "T3")


@dataclass(frozen=True)
class WilcoxonSheetSpec:
    sheet_name: str
    type_size: str
    test_set: str
    metric_group: str
    metric_columns: tuple[int, ...]


def build_wilcoxon_sheet_specs(cohorts: Sequence[str] = DEFAULT_COHORTS) -> tuple[WilcoxonSheetSpec, ...]:
    specs = []
    for cohort in cohorts:
        specs.extend(
            [
                WilcoxonSheetSpec(
                    f"Wil_so_{cohort}_cis",
                    "solicited_tb_non_tb_8",
                    cohort,
                    "solicited",
                    SOLICITED_METRIC_COLUMNS,
                ),
                WilcoxonSheetSpec(
                    f"Wil_lo_{cohort}_cis",
                    "longitudinal_tb_non_tb_8",
                    cohort,
                    "longitudinal",
                    LONGITUDINAL_METRIC_COLUMNS,
                ),
                WilcoxonSheetSpec(
                    f"Wil_so_{cohort}_trans",
                    "solicited_tb_non_tb_8",
                    cohort,
                    "longitudinal",
                    LONGITUDINAL_METRIC_COLUMNS,
                ),
                WilcoxonSheetSpec(
                    _longitudinal_transfer_sheet_name(cohort),
                    "longitudinal_tb_non_tb_8",
                    cohort,
                    "solicited",
                    SOLICITED_METRIC_COLUMNS,
                ),
            ]
        )
    return tuple(specs)


def _longitudinal_transfer_sheet_name(cohort: str) -> str:
    if cohort == "T1":
        return "Wil_lo_T1_tran"
    return f"Wil_lo_{cohort}_trans"


WILCOXON_SHEET_SPECS = build_wilcoxon_sheet_specs()


def extract_wilcoxon_metrics_summary(
    source_path: Path,
    output_path: Path,
    *,
    cohorts: Sequence[str] = DEFAULT_COHORTS,
    skip_missing_cohorts: bool = False,
    expected_rows_per_sheet: int | None = 16,
    overwrite: bool = False,
) -> Path:
    source_path = Path(source_path)
    output_path = Path(output_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Source metrics summary does not exist: {source_path}")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_path}")

    source_workbook = load_workbook(source_path, data_only=True)
    source_sheet = source_workbook.active
    output_workbook = Workbook()
    output_workbook.remove(output_workbook.active)

    header_row = [source_sheet.cell(row=2, column=column).value for column in range(1, 16)]
    written_sheets = 0
    for spec in build_wilcoxon_sheet_specs(cohorts):
        rows = _matching_rows(source_sheet, spec)
        if not rows and skip_missing_cohorts:
            continue
        if not rows:
            raise ValueError(f"{spec.sheet_name} found no matching rows")
        if expected_rows_per_sheet is not None and len(rows) != expected_rows_per_sheet:
            raise ValueError(
                f"{spec.sheet_name} expected {expected_rows_per_sheet} rows; "
                f"found {len(rows)}"
            )
        output_sheet = output_workbook.create_sheet(spec.sheet_name)
        _write_sheet_header(output_sheet, header_row, spec)
        for row_index, source_row in enumerate(rows, start=3):
            values = source_row[:KEY_COLUMN_COUNT] + tuple(
                source_row[column - 1] for column in spec.metric_columns
            )
            for column_index, value in enumerate(values, start=1):
                output_sheet.cell(row=row_index, column=column_index, value=value)
        _format_sheet(output_sheet)
        written_sheets += 1

    if written_sheets == 0:
        raise ValueError("No Wilcoxon sheets were written")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_workbook.save(output_path)
    return output_path


def _write_sheet_header(
    output_sheet,
    header_row: list[object],
    spec: WilcoxonSheetSpec,
) -> None:
    output_sheet.cell(row=1, column=6, value=spec.metric_group)
    headers = header_row[:KEY_COLUMN_COUNT] + [
        header_row[column - 1] for column in spec.metric_columns
    ]
    for column_index, value in enumerate(headers, start=1):
        output_sheet.cell(row=2, column=column_index, value=value)


def _matching_rows(source_sheet, spec: WilcoxonSheetSpec) -> list[tuple[object, ...]]:
    rows: list[tuple[object, ...]] = []
    for row in source_sheet.iter_rows(min_row=3, max_col=15, values_only=True):
        if row[1] == spec.type_size and row[4] == spec.test_set:
            rows.append(tuple(row))
    return rows


def _format_sheet(output_sheet) -> None:
    for row in output_sheet.iter_rows():
        for cell in row:
            cell.font = Font(name="Arial", bold=(cell.row == 2))
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for column_letter, width in {
        "A": 46,
        "B": 26,
        "C": 16,
        "D": 22,
        "E": 10,
        "F": 24,
        "G": 28,
        "H": 28,
        "I": 30,
        "J": 36,
    }.items():
        output_sheet.column_dimensions[column_letter].width = width
