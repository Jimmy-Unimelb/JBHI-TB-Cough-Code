"""Build nested participant-level train/validation/test splits."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence, Union

import pandas as pd


PathLike = Union[str, Path]

ID_COLUMN = "ID"
FOLD_COLUMN = "fold"
SPLIT_COLUMN = "split"
N_FOLDS = 5
TRAIN_SPLIT = "train"
VAL_SPLIT = "val"
TEST_SPLIT = "test"


@dataclass(frozen=True)
class NestedSplitSpec:
    outer_test_fold: int
    inner_val_fold: int
    train_folds: tuple[int, ...]
    val_fold: int
    test_fold: int


def _require_columns(
    table: pd.DataFrame,
    required_columns: Sequence[str],
    *,
    table_name: str,
) -> None:
    missing_columns = [
        column for column in required_columns if column not in table.columns
    ]
    if missing_columns:
        raise ValueError(f"{table_name} is missing required columns: {missing_columns}")


def read_participant_folds(path: PathLike) -> pd.DataFrame:
    """Read a CSV or Excel participant fold table."""
    input_path = Path(path).expanduser()
    if not input_path.is_file():
        raise FileNotFoundError(f"Participant fold table not found: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        table = pd.read_csv(input_path)
    elif suffix in {".xlsx", ".xls"}:
        table = pd.read_excel(input_path)
    else:
        raise ValueError(f"Unsupported participant fold table type: {input_path}")

    _require_columns(table, [ID_COLUMN, FOLD_COLUMN], table_name="Participant folds")
    return table[[ID_COLUMN, FOLD_COLUMN]].copy()


def iter_nested_split_specs(
    folds: Sequence[int] = range(N_FOLDS),
) -> Iterator[NestedSplitSpec]:
    """Yield nested split specifications for every outer and inner fold."""
    fold_tuple = tuple(folds)
    for outer_test_fold in fold_tuple:
        inner_folds = tuple(
            fold for fold in fold_tuple if fold != outer_test_fold
        )
        for inner_val_fold in inner_folds:
            train_folds = tuple(
                fold for fold in inner_folds if fold != inner_val_fold
            )
            yield NestedSplitSpec(
                outer_test_fold=outer_test_fold,
                inner_val_fold=inner_val_fold,
                train_folds=train_folds,
                val_fold=inner_val_fold,
                test_fold=outer_test_fold,
            )


def _normalize_participant_folds(participant_folds: pd.DataFrame) -> pd.DataFrame:
    _require_columns(
        participant_folds,
        [ID_COLUMN, FOLD_COLUMN],
        table_name="Participant folds",
    )
    normalized = participant_folds[[ID_COLUMN, FOLD_COLUMN]].copy()

    missing_id = normalized[ID_COLUMN].isna()
    if missing_id.any():
        raise ValueError(
            f"Participant folds contain {int(missing_id.sum())} missing IDs"
        )
    duplicate_id = normalized[ID_COLUMN].duplicated(keep=False)
    if duplicate_id.any():
        raise ValueError(
            "Participant folds contain "
            f"{int(duplicate_id.sum())} rows with duplicate IDs"
        )
    numeric_folds = pd.to_numeric(normalized[FOLD_COLUMN], errors="coerce")
    missing_fold = numeric_folds.isna()
    if missing_fold.any():
        raise ValueError(
            "Participant folds contain "
            f"{int(missing_fold.sum())} missing fold assignments"
        )
    normalized[FOLD_COLUMN] = numeric_folds.astype(int)
    return normalized


def assign_nested_split(
    manifest: pd.DataFrame,
    participant_folds: pd.DataFrame,
    spec: NestedSplitSpec,
) -> pd.DataFrame:
    """Join event rows to participant folds and assign train, val, or test labels."""
    _require_columns(manifest, [ID_COLUMN], table_name="Event manifest")
    folds = _normalize_participant_folds(participant_folds)
    fold_map = folds.set_index(ID_COLUMN)[FOLD_COLUMN]

    assigned = manifest.copy()
    assigned[FOLD_COLUMN] = assigned[ID_COLUMN].map(fold_map)
    missing_fold = assigned[FOLD_COLUMN].isna()
    if missing_fold.any():
        raise ValueError(
            "Event manifest contains "
            f"{int(missing_fold.sum())} rows with missing fold assignments"
        )
    assigned[FOLD_COLUMN] = assigned[FOLD_COLUMN].astype(int)

    split_by_fold = {fold: TRAIN_SPLIT for fold in spec.train_folds}
    split_by_fold[spec.val_fold] = VAL_SPLIT
    split_by_fold[spec.test_fold] = TEST_SPLIT
    assigned[SPLIT_COLUMN] = assigned[FOLD_COLUMN].map(split_by_fold)

    missing_split = assigned[SPLIT_COLUMN].isna()
    if missing_split.any():
        raise ValueError(
            "Event manifest contains "
            f"{int(missing_split.sum())} rows outside the nested split folds"
        )
    return assigned
