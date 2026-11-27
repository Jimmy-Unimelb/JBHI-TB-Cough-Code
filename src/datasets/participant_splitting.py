"""Create reproducible participant-level folds for the T1 and T2 cohorts."""

from itertools import combinations, product
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


PathLike = Union[str, Path]

ID_COLUMN = "ID"
LABEL_COLUMN = "tb_status"
FOLD_COLUMN = "fold"
LABELS = (0, 1)
N_FOLDS = 5
RANDOM_SEED = 66
T1_OUTPUT_NAME = "T1_participant_folds.csv"
T2_OUTPUT_NAME = "T2_participant_folds.csv"


def read_participant_table(path: PathLike) -> pd.DataFrame:
    """Read a CSV or Excel participant table."""
    input_path = Path(path).expanduser()
    if not input_path.is_file():
        raise FileNotFoundError(f"Participant table not found: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(input_path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(input_path)
    raise ValueError(f"Unsupported participant table type: {input_path}")


def _normalize_participant_table(
    table: pd.DataFrame,
    *,
    table_name: str,
) -> pd.DataFrame:
    missing_columns = [
        column for column in (ID_COLUMN, LABEL_COLUMN) if column not in table.columns
    ]
    if missing_columns:
        raise ValueError(
            f"{table_name} is missing required columns: {missing_columns}. "
            f"Required columns: {[ID_COLUMN, LABEL_COLUMN]}"
        )

    normalized = table[[ID_COLUMN, LABEL_COLUMN]].copy()
    missing_id = normalized[ID_COLUMN].isna()
    if missing_id.any():
        raise ValueError(f"{table_name} contains {int(missing_id.sum())} missing IDs")

    empty_id = normalized[ID_COLUMN].map(
        lambda value: isinstance(value, str) and not value.strip()
    )
    if empty_id.any():
        raise ValueError(f"{table_name} contains {int(empty_id.sum())} empty IDs")

    duplicate_id = normalized[ID_COLUMN].duplicated(keep=False)
    if duplicate_id.any():
        raise ValueError(
            f"{table_name} contains {int(duplicate_id.sum())} rows with duplicate IDs"
        )

    numeric_labels = pd.to_numeric(normalized[LABEL_COLUMN], errors="coerce")
    invalid_label = numeric_labels.isna() | ~numeric_labels.isin(LABELS)
    if invalid_label.any():
        raise ValueError(
            f"{table_name} contains {int(invalid_label.sum())} invalid tb_status values. "
            "Expected only 0 or 1."
        )
    normalized[LABEL_COLUMN] = numeric_labels.astype(int)
    return normalized


def assign_t1_folds(
    t1_table: pd.DataFrame,
    *,
    n_folds: int = N_FOLDS,
    random_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate stratified T1 folds while preserving participant row order."""
    t1 = _normalize_participant_table(t1_table, table_name="T1")
    label_counts = t1[LABEL_COLUMN].value_counts()
    insufficient = {
        int(label): int(label_counts.get(label, 0))
        for label in LABELS
        if int(label_counts.get(label, 0)) < n_folds
    }
    if insufficient:
        raise ValueError(
            f"T1 has fewer than {n_folds} participants for labels: {insufficient}"
        )

    splitter = StratifiedKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=random_seed,
    )
    folds = np.full(len(t1), -1, dtype=int)
    for fold, (_, test_index) in enumerate(
        splitter.split(t1[[ID_COLUMN]].values, t1[LABEL_COLUMN].values)
    ):
        folds[test_index] = fold

    result = t1.copy()
    result[FOLD_COLUMN] = folds
    return result


def _validate_t1_folds(t1_folds: pd.DataFrame, *, n_folds: int) -> pd.DataFrame:
    required_columns = [ID_COLUMN, LABEL_COLUMN, FOLD_COLUMN]
    missing_columns = [
        column for column in required_columns if column not in t1_folds.columns
    ]
    if missing_columns:
        raise ValueError(f"T1 folds are missing required columns: {missing_columns}")

    normalized = _normalize_participant_table(t1_folds, table_name="T1 folds")
    numeric_folds = pd.to_numeric(t1_folds[FOLD_COLUMN], errors="coerce")
    invalid_fold = numeric_folds.isna() | ~numeric_folds.isin(range(n_folds))
    if invalid_fold.any():
        raise ValueError(
            f"T1 folds contain {int(invalid_fold.sum())} invalid fold values. "
            f"Expected integers from 0 to {n_folds - 1}."
        )
    normalized[FOLD_COLUMN] = numeric_folds.astype(int)
    return normalized


def _build_balanced_targets(
    inherited_counts: pd.DataFrame,
    total_label_counts: Dict[int, int],
    *,
    n_folds: int,
) -> pd.DataFrame:
    """Choose feasible label capacities that minimize final total-fold imbalance."""
    options_by_label: List[List[Tuple[int, ...]]] = []
    for label in LABELS:
        base, remainder = divmod(total_label_counts[label], n_folds)
        label_options = []
        for higher_folds in combinations(range(n_folds), remainder):
            higher = set(higher_folds)
            targets = tuple(base + int(fold in higher) for fold in range(n_folds))
            if all(
                targets[fold] >= inherited_counts.loc[fold, label]
                for fold in range(n_folds)
            ):
                label_options.append(targets)
        if not label_options:
            raise ValueError(
                "Cannot balance T2 labels while preserving inherited T1 folds"
            )
        options_by_label.append(label_options)

    best_targets = None
    best_score = None
    for candidate in product(*options_by_label):
        totals = tuple(sum(values) for values in zip(*candidate))
        score = (
            max(totals) - min(totals),
            sum((value * n_folds - sum(totals)) ** 2 for value in totals),
            totals,
            candidate,
        )
        if best_score is None or score < best_score:
            best_score = score
            best_targets = candidate

    if best_targets is None:
        raise ValueError("Cannot determine balanced T2 fold capacities")
    return pd.DataFrame(
        {
            label: best_targets[index]
            for index, label in enumerate(LABELS)
        },
        index=range(n_folds),
    )


def assign_t2_folds(
    t1_folds: pd.DataFrame,
    t2_table: pd.DataFrame,
    *,
    n_folds: int = N_FOLDS,
    random_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Inherit T1 folds and allocate T2-only participants to balanced capacities."""
    inherited = _validate_t1_folds(t1_folds, n_folds=n_folds)
    t2 = _normalize_participant_table(t2_table, table_name="T2")

    inherited_labels = inherited.set_index(ID_COLUMN)[LABEL_COLUMN]
    t2_labels = t2.set_index(ID_COLUMN)[LABEL_COLUMN]
    missing_t1_ids = inherited_labels.index.difference(t2_labels.index)
    if len(missing_t1_ids):
        raise ValueError(f"T2 is missing T1 participants: {len(missing_t1_ids)}")

    shared_labels = t2_labels.loc[inherited_labels.index]
    conflicting = shared_labels != inherited_labels
    if conflicting.any():
        raise ValueError(
            f"T2 has conflicting tb_status values for {int(conflicting.sum())} "
            "shared participants"
        )

    inherited_counts = (
        pd.crosstab(inherited[FOLD_COLUMN], inherited[LABEL_COLUMN])
        .reindex(index=range(n_folds), columns=LABELS, fill_value=0)
        .astype(int)
    )
    total_label_counts = {
        label: int((t2[LABEL_COLUMN] == label).sum()) for label in LABELS
    }
    targets = _build_balanced_targets(
        inherited_counts,
        total_label_counts,
        n_folds=n_folds,
    )

    result = t2.copy()
    inherited_fold_map = inherited.set_index(ID_COLUMN)[FOLD_COLUMN]
    result[FOLD_COLUMN] = result[ID_COLUMN].map(inherited_fold_map)

    random_state = np.random.RandomState(random_seed)
    for label in LABELS:
        extra_index = result.index[
            result[FOLD_COLUMN].isna() & (result[LABEL_COLUMN] == label)
        ].to_numpy()
        extra_index = random_state.permutation(extra_index)
        cursor = 0
        for fold in range(n_folds):
            required = int(targets.loc[fold, label] - inherited_counts.loc[fold, label])
            selected = extra_index[cursor : cursor + required]
            result.loc[selected, FOLD_COLUMN] = fold
            cursor += required
        if cursor != len(extra_index):
            raise ValueError(f"Failed to allocate all T2-only participants for label {label}")

    if result[FOLD_COLUMN].isna().any():
        raise ValueError("Failed to assign a fold to every T2 participant")
    result[FOLD_COLUMN] = result[FOLD_COLUMN].astype(int)
    return result


def _ensure_outputs_available(
    t1_output: Path,
    t2_output: Path,
    *,
    overwrite: bool,
) -> None:
    if overwrite:
        return
    existing = [path for path in (t1_output, t2_output) if path.exists()]
    if existing:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"Output file already exists: {joined}. Pass overwrite=True to replace it."
        )


def write_participant_fold_outputs(
    t1_path: PathLike,
    t2_path: PathLike,
    output_dir: PathLike,
    *,
    overwrite: bool = False,
    n_folds: int = N_FOLDS,
    random_seed: int = RANDOM_SEED,
) -> Tuple[Path, Path]:
    """Generate T1 and T2 fold maps and write ID/fold CSV outputs."""
    output_directory = Path(output_dir).expanduser()
    t1_output = output_directory / T1_OUTPUT_NAME
    t2_output = output_directory / T2_OUTPUT_NAME
    _ensure_outputs_available(t1_output, t2_output, overwrite=overwrite)

    t1_table = read_participant_table(t1_path)
    t2_table = read_participant_table(t2_path)
    t1_folds = assign_t1_folds(t1_table, n_folds=n_folds, random_seed=random_seed)
    t2_folds = assign_t2_folds(
        t1_folds,
        t2_table,
        n_folds=n_folds,
        random_seed=random_seed,
    )

    output_directory.mkdir(parents=True, exist_ok=True)
    t1_folds[[ID_COLUMN, FOLD_COLUMN]].to_csv(t1_output, index=False)
    t2_folds[[ID_COLUMN, FOLD_COLUMN]].to_csv(t2_output, index=False)
    return t1_output, t2_output
