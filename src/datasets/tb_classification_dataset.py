"""Build event-level datasets for TB/non-TB classification."""

from pathlib import Path
from typing import Union

import pandas as pd

from src.datasets.classification_dataset import (
    COUGH_MODE_COLUMN,
    EVENT_STEM_COLUMN,
    FILENAME_COLUMN,
    ID_COLUMN,
    PASSIVE_REP_COLUMN,
    SCORE_COLUMN,
    SOURCE_LABEL_COLUMN,
    TARGET_COLUMN,
    TB_STATUS_COLUMN,
    _require_columns,
    event_stem,
    read_event_table,
)


PathLike = Union[str, Path]

SAMPLING_DESIGN_COLUMN = "sampling_design"
LONGITUDINAL_REP_COLUMN = "longitudinal_rep"

SOLICITED_MODE = "solicited"
LONGITUDINAL_MODE = "longitudinal"
VALID_COUGH_MODES = {SOLICITED_MODE, LONGITUDINAL_MODE}

SOLICITED_8_DESIGN = "solicited_8"
LONGITUDINAL_8_DESIGN = "longitudinal_8"
LONGITUDINAL_50_DESIGN = "longitudinal_50"
LONGITUDINAL_100_DESIGN = "longitudinal_100"
LONGITUDINAL_150_DESIGN = "longitudinal_150"
LONGITUDINAL_200_DESIGN = "longitudinal_200"
LONGITUDINAL_250_DESIGN = "longitudinal_250"
LONGITUDINAL_272_DESIGN = "longitudinal_272"
VALID_SAMPLING_DESIGNS = {
    SOLICITED_8_DESIGN,
    LONGITUDINAL_8_DESIGN,
    LONGITUDINAL_50_DESIGN,
    LONGITUDINAL_100_DESIGN,
    LONGITUDINAL_150_DESIGN,
    LONGITUDINAL_200_DESIGN,
    LONGITUDINAL_250_DESIGN,
    LONGITUDINAL_272_DESIGN,
}

EVENT_TABLE_COLUMNS = [
    ID_COLUMN,
    FILENAME_COLUMN,
    SOURCE_LABEL_COLUMN,
    SCORE_COLUMN,
]
MANIFEST_COLUMNS = [
    ID_COLUMN,
    FILENAME_COLUMN,
    EVENT_STEM_COLUMN,
    COUGH_MODE_COLUMN,
    TB_STATUS_COLUMN,
    SCORE_COLUMN,
    TARGET_COLUMN,
    SAMPLING_DESIGN_COLUMN,
    LONGITUDINAL_REP_COLUMN,
    PASSIVE_REP_COLUMN,
]


def _binary_series(table: pd.DataFrame, column: str, *, table_name: str) -> pd.Series:
    values = table[column]
    numeric = pd.to_numeric(values, errors="coerce")
    invalid = values.isna() | numeric.isna() | ~numeric.isin([0, 1])
    if invalid.any():
        raise ValueError(
            f"{table_name} column {column} must contain unambiguous binary 0/1 "
            "labels"
        )
    return numeric.astype(int)


def build_tb_non_tb_manifest(
    event_table_path: PathLike,
    *,
    cough_mode: str,
    sampling_design: str,
    longitudinal_rep: int,
) -> pd.DataFrame:
    """Build a TB/non-TB event manifest from a sampled cough event table."""
    if cough_mode not in VALID_COUGH_MODES:
        raise ValueError(
            f"cough_mode must be one of {sorted(VALID_COUGH_MODES)}; got {cough_mode!r}"
        )
    if sampling_design not in VALID_SAMPLING_DESIGNS:
        raise ValueError(
            "sampling_design must be one of "
            f"{sorted(VALID_SAMPLING_DESIGNS)}; got {sampling_design!r}"
        )

    table = read_event_table(event_table_path)
    _require_columns(table, EVENT_TABLE_COLUMNS, table_name="TB event table")

    normalized = table[EVENT_TABLE_COLUMNS].copy()
    missing_id = normalized[ID_COLUMN].isna()
    if missing_id.any():
        raise ValueError(f"TB event table contains {int(missing_id.sum())} missing IDs")
    empty_id = normalized[ID_COLUMN].map(
        lambda value: isinstance(value, str) and not value.strip()
    )
    if empty_id.any():
        raise ValueError(f"TB event table contains {int(empty_id.sum())} empty IDs")

    labels = _binary_series(table, SOURCE_LABEL_COLUMN, table_name="TB event table")

    if TB_STATUS_COLUMN in table.columns:
        tb_status = _binary_series(table, TB_STATUS_COLUMN, table_name="TB event table")
        mismatch = tb_status != labels
        if mismatch.any():
            raise ValueError("TB event table contains inconsistent tb_status and label")
    else:
        tb_status = labels

    normalized[EVENT_STEM_COLUMN] = normalized[FILENAME_COLUMN].map(event_stem)
    normalized[COUGH_MODE_COLUMN] = cough_mode
    normalized[TB_STATUS_COLUMN] = tb_status
    normalized[TARGET_COLUMN] = labels
    normalized[SAMPLING_DESIGN_COLUMN] = sampling_design
    normalized[LONGITUDINAL_REP_COLUMN] = longitudinal_rep
    normalized[PASSIVE_REP_COLUMN] = longitudinal_rep
    manifest = normalized[MANIFEST_COLUMNS]

    key_columns = [
        ID_COLUMN,
        EVENT_STEM_COLUMN,
        COUGH_MODE_COLUMN,
        SAMPLING_DESIGN_COLUMN,
        LONGITUDINAL_REP_COLUMN,
    ]
    duplicate_key = manifest.duplicated(key_columns, keep=False)
    if duplicate_key.any():
        raise ValueError(
            "TB/non-TB manifest contains "
            f"{int(duplicate_key.sum())} rows with duplicate ID, event_stem, "
            "cough_mode, sampling_design, and longitudinal_rep keys"
        )
    participant_label_counts = manifest.groupby(ID_COLUMN)[TARGET_COLUMN].nunique()
    conflicting_ids = participant_label_counts.loc[participant_label_counts.gt(1)]
    if not conflicting_ids.empty:
        raise ValueError(
            "TB/non-TB disease labels are subject-level, but "
            f"{len(conflicting_ids)} ID values have conflicting labels"
        )
    return manifest.reset_index(drop=True)
