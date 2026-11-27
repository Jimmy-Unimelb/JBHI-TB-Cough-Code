"""Build event-level datasets for active/passive classification."""

from pathlib import Path
from typing import Iterable, Union

import pandas as pd


PathLike = Union[str, Path]

ID_COLUMN = "ID"
FILENAME_COLUMN = "filename"
SOURCE_LABEL_COLUMN = "label"
TB_STATUS_COLUMN = "tb_status"
SCORE_COLUMN = "sound_prediction_score"
EVENT_STEM_COLUMN = "event_stem"
COUGH_MODE_COLUMN = "cough_mode"
TARGET_COLUMN = "y_true"
PASSIVE_REP_COLUMN = "passive_rep"

ACTIVE_MODE = "active"
PASSIVE_MODE = "passive"
ACTIVE_LABEL = 1
PASSIVE_LABEL = 0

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
    PASSIVE_REP_COLUMN,
]
FEATURE_METADATA_REQUIRED_COLUMNS = [
    ID_COLUMN,
    FILENAME_COLUMN,
]
FEATURE_LABEL_COLUMN = "label"
FEATURE_EVENT_STEM_COLUMN = "_feature_event_stem"
FEATURE_MATCHED_COLUMN = "_feature_metadata_matched"


def _require_columns(
    table: pd.DataFrame,
    required_columns: Iterable[str],
    *,
    table_name: str,
) -> None:
    missing_columns = [
        column for column in required_columns if column not in table.columns
    ]
    if missing_columns:
        raise ValueError(f"{table_name} is missing required columns: {missing_columns}")


def event_stem(filename: object) -> str:
    """Return an extension-free event identifier from a metadata filename."""
    if not isinstance(filename, (str, Path)) or not str(filename).strip():
        raise ValueError("Event table contains a missing or empty filename")
    return Path(filename).stem


def read_event_table(path: PathLike) -> pd.DataFrame:
    """Read a CSV or Excel sampled event table."""
    input_path = Path(path).expanduser()
    if not input_path.is_file():
        raise FileNotFoundError(f"Event table not found: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(input_path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(input_path)
    raise ValueError(f"Unsupported event table type: {input_path}")


def read_feature_metadata(path: PathLike) -> pd.DataFrame:
    """Read a CSV or Excel feature metadata table."""
    input_path = Path(path).expanduser()
    if not input_path.is_file():
        raise FileNotFoundError(f"Feature metadata table not found: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(input_path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(input_path)
    raise ValueError(f"Unsupported feature metadata table type: {input_path}")


def _normalize_event_table(
    table: pd.DataFrame,
    *,
    table_name: str,
    cough_mode: str,
    y_true: int,
    passive_rep: int,
) -> pd.DataFrame:
    _require_columns(table, EVENT_TABLE_COLUMNS, table_name=table_name)
    normalized = table[EVENT_TABLE_COLUMNS].copy()

    missing_id = normalized[ID_COLUMN].isna()
    if missing_id.any():
        raise ValueError(f"{table_name} contains {int(missing_id.sum())} missing IDs")
    empty_id = normalized[ID_COLUMN].map(
        lambda value: isinstance(value, str) and not value.strip()
    )
    if empty_id.any():
        raise ValueError(f"{table_name} contains {int(empty_id.sum())} empty IDs")

    normalized[EVENT_STEM_COLUMN] = normalized[FILENAME_COLUMN].map(event_stem)
    normalized[COUGH_MODE_COLUMN] = cough_mode
    normalized = normalized.rename(columns={SOURCE_LABEL_COLUMN: TB_STATUS_COLUMN})
    normalized[TARGET_COLUMN] = y_true
    normalized[PASSIVE_REP_COLUMN] = passive_rep
    return normalized[MANIFEST_COLUMNS]


def build_active_passive_manifest(
    active_sample_path: PathLike,
    passive_sample_path: PathLike,
    *,
    passive_rep: int,
) -> pd.DataFrame:
    """Build an active/passive event manifest from paired sampled event tables."""
    active = _normalize_event_table(
        read_event_table(active_sample_path),
        table_name="Active event table",
        cough_mode=ACTIVE_MODE,
        y_true=ACTIVE_LABEL,
        passive_rep=passive_rep,
    )
    passive = _normalize_event_table(
        read_event_table(passive_sample_path),
        table_name="Passive event table",
        cough_mode=PASSIVE_MODE,
        y_true=PASSIVE_LABEL,
        passive_rep=passive_rep,
    )

    manifest = pd.concat([active, passive], ignore_index=True)
    key_columns = [ID_COLUMN, EVENT_STEM_COLUMN, COUGH_MODE_COLUMN]
    duplicate_key = manifest.duplicated(key_columns, keep=False)
    if duplicate_key.any():
        raise ValueError(
            "Active/passive manifest contains "
            f"{int(duplicate_key.sum())} rows with duplicate ID, event_stem, "
            "and cough_mode keys"
        )
    return manifest[MANIFEST_COLUMNS]


def align_manifest_to_features(
    manifest: pd.DataFrame,
    feature_metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Align sampled manifest rows to feature metadata by ID and event stem."""
    _require_columns(manifest, MANIFEST_COLUMNS, table_name="Active/passive manifest")
    _require_columns(
        feature_metadata,
        FEATURE_METADATA_REQUIRED_COLUMNS,
        table_name="Feature metadata",
    )

    features = feature_metadata.copy()
    features[FEATURE_EVENT_STEM_COLUMN] = features[FILENAME_COLUMN].map(event_stem)
    key_columns = [ID_COLUMN, FEATURE_EVENT_STEM_COLUMN]
    duplicate_key = features.duplicated(key_columns, keep=False)
    if duplicate_key.any():
        raise ValueError(
            "Feature metadata contains "
            f"{int(duplicate_key.sum())} rows with duplicate feature metadata keys"
        )

    excluded_feature_columns = {
        ID_COLUMN,
        FILENAME_COLUMN,
        FEATURE_LABEL_COLUMN,
        EVENT_STEM_COLUMN,
        FEATURE_EVENT_STEM_COLUMN,
        *MANIFEST_COLUMNS,
    }
    append_columns = [
        column
        for column in features.columns
        if column not in excluded_feature_columns
    ]
    feature_lookup = features[
        [ID_COLUMN, FEATURE_EVENT_STEM_COLUMN, *append_columns]
    ].copy()
    feature_lookup[FEATURE_MATCHED_COLUMN] = True

    aligned = manifest[MANIFEST_COLUMNS].merge(
        feature_lookup,
        how="left",
        left_on=[ID_COLUMN, EVENT_STEM_COLUMN],
        right_on=[ID_COLUMN, FEATURE_EVENT_STEM_COLUMN],
        sort=False,
    )
    missing_match = aligned[FEATURE_MATCHED_COLUMN].isna()
    if missing_match.any():
        raise ValueError(
            "Manifest contains "
            f"{int(missing_match.sum())} rows with missing feature metadata matches"
        )

    return aligned[
        [*MANIFEST_COLUMNS, *append_columns]
    ].reset_index(drop=True)
