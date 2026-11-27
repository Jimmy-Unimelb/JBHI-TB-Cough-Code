"""Create reproducible participant-level cough-audio metadata samples."""

from pathlib import Path
from typing import Dict, Iterable, Tuple, Union

import numpy as np
import pandas as pd


PathLike = Union[str, Path]

MASTER_SEED = 76
SOLICITED_K = 8
LONGITUDINAL_REPLICATE_K = 8
LONGITUDINAL_272_K = 272
LONGITUDINAL_REPLICATES = 5

ID_COLUMN = "ID"
SOURCE_ID_COLUMN = "so_participant"
SOURCE_FILENAME_COLUMN = "filename"
SOURCE_SCORE_COLUMN = "sound_prediction_score"
BASELINE_LABEL_COLUMN = "tb_status"
OUTPUT_LABEL_COLUMN = "label"
OUTPUT_COLUMNS = [
    ID_COLUMN,
    SOURCE_FILENAME_COLUMN,
    OUTPUT_LABEL_COLUMN,
    SOURCE_SCORE_COLUMN,
]

SOLICITED_OUTPUT_NAME = "so_paired_8.xlsx"
LONGITUDINAL_REPLICATE_OUTPUT_NAMES = tuple(
    f"lo_paired_8_rep{index:02d}.xlsx"
    for index in range(1, LONGITUDINAL_REPLICATES + 1)
)
LONGITUDINAL_272_OUTPUT_NAME = "lo_paired_272.xlsx"


def read_table(path: PathLike) -> pd.DataFrame:
    """Read a CSV or Excel metadata table."""
    input_path = Path(path).expanduser()
    if not input_path.is_file():
        raise FileNotFoundError(f"Metadata table not found: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(input_path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(input_path)
    raise ValueError(f"Unsupported metadata table type: {input_path}")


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


def _normalize_baseline_table(table: pd.DataFrame) -> pd.DataFrame:
    _require_columns(
        table,
        [ID_COLUMN, BASELINE_LABEL_COLUMN],
        table_name="Baseline table",
    )
    normalized = table[[ID_COLUMN, BASELINE_LABEL_COLUMN]].copy()

    missing_id = normalized[ID_COLUMN].isna()
    if missing_id.any():
        raise ValueError(f"Baseline table contains {int(missing_id.sum())} missing IDs")
    empty_id = normalized[ID_COLUMN].map(
        lambda value: isinstance(value, str) and not value.strip()
    )
    if empty_id.any():
        raise ValueError(f"Baseline table contains {int(empty_id.sum())} empty IDs")
    duplicate_id = normalized[ID_COLUMN].duplicated(keep=False)
    if duplicate_id.any():
        raise ValueError(
            f"Baseline table contains {int(duplicate_id.sum())} rows with duplicate IDs"
        )

    numeric_labels = pd.to_numeric(
        normalized[BASELINE_LABEL_COLUMN],
        errors="coerce",
    )
    invalid_label = numeric_labels.isna() | ~numeric_labels.isin([0, 1])
    if invalid_label.any():
        raise ValueError(
            "Baseline table contains "
            f"{int(invalid_label.sum())} invalid tb_status values. Expected only 0 or 1."
        )
    normalized[BASELINE_LABEL_COLUMN] = numeric_labels.astype(int)
    return normalized


def _convert_wav_filename(filename: object) -> str:
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Audio metadata contains a missing or empty filename")
    path = Path(filename)
    if path.suffix.lower() != ".wav":
        raise ValueError(f"Audio filename does not end in .wav: {filename}")
    return path.with_suffix(".npy").name


def prepare_audio_metadata(
    audio_table: pd.DataFrame,
    baseline_table: pd.DataFrame,
) -> pd.DataFrame:
    """Validate and normalize audio metadata into the four-column output schema."""
    _require_columns(
        audio_table,
        [SOURCE_ID_COLUMN, SOURCE_FILENAME_COLUMN, SOURCE_SCORE_COLUMN],
        table_name="Audio metadata",
    )
    baseline = _normalize_baseline_table(baseline_table)
    normalized = audio_table[
        [SOURCE_ID_COLUMN, SOURCE_FILENAME_COLUMN, SOURCE_SCORE_COLUMN]
    ].copy()

    missing_id = normalized[SOURCE_ID_COLUMN].isna()
    if missing_id.any():
        raise ValueError(
            f"Audio metadata contains {int(missing_id.sum())} missing participant IDs"
        )
    empty_id = normalized[SOURCE_ID_COLUMN].map(
        lambda value: isinstance(value, str) and not value.strip()
    )
    if empty_id.any():
        raise ValueError(
            f"Audio metadata contains {int(empty_id.sum())} empty participant IDs"
        )
    duplicate_audio = normalized.duplicated(
        [SOURCE_ID_COLUMN, SOURCE_FILENAME_COLUMN],
        keep=False,
    )
    if duplicate_audio.any():
        raise ValueError(
            "Audio metadata contains "
            f"{int(duplicate_audio.sum())} rows with duplicate participant-filename pairs"
        )

    label_map = baseline.set_index(ID_COLUMN)[BASELINE_LABEL_COLUMN]
    unknown_participant = ~normalized[SOURCE_ID_COLUMN].isin(label_map.index)
    if unknown_participant.any():
        raise ValueError(
            "Audio metadata contains "
            f"{int(unknown_participant.sum())} participant rows not found in baseline"
        )

    normalized[SOURCE_FILENAME_COLUMN] = normalized[SOURCE_FILENAME_COLUMN].map(
        _convert_wav_filename
    )
    normalized[OUTPUT_LABEL_COLUMN] = normalized[SOURCE_ID_COLUMN].map(label_map)
    normalized = normalized.rename(columns={SOURCE_ID_COLUMN: ID_COLUMN})
    return normalized[OUTPUT_COLUMNS]


def sample_k_per_participant(
    metadata: pd.DataFrame,
    *,
    k: int,
    seed: int,
) -> pd.DataFrame:
    """Keep at most K rows per participant using legacy-compatible sampling."""
    _require_columns(metadata, OUTPUT_COLUMNS, table_name="Prepared audio metadata")
    if k <= 0:
        raise ValueError(f"k must be positive: {k}")

    sampled_groups = []
    for _, group in metadata.groupby(ID_COLUMN, sort=False):
        if len(group) <= k:
            sampled_groups.append(group)
        else:
            sampled_groups.append(group.sample(n=k, random_state=seed))
    if not sampled_groups:
        return metadata[OUTPUT_COLUMNS].copy().reset_index(drop=True)
    return pd.concat(sampled_groups, ignore_index=True)[OUTPUT_COLUMNS]


def derive_replicate_seeds(
    *,
    master_seed: int = MASTER_SEED,
    n_replicates: int = LONGITUDINAL_REPLICATES,
) -> Tuple[int, ...]:
    """Derive deterministic, distinct child seeds from one project master seed."""
    if n_replicates <= 0:
        raise ValueError(f"n_replicates must be positive: {n_replicates}")
    children = np.random.SeedSequence(master_seed).spawn(n_replicates)
    seeds = tuple(int(child.generate_state(1, dtype=np.uint32)[0]) for child in children)
    if len(set(seeds)) != len(seeds):
        raise ValueError("Derived replicate seeds are not distinct")
    return seeds


def _output_paths(output_dir: Path) -> Dict[str, Path]:
    names = (
        SOLICITED_OUTPUT_NAME,
        *LONGITUDINAL_REPLICATE_OUTPUT_NAMES,
        LONGITUDINAL_272_OUTPUT_NAME,
    )
    return {name: output_dir / name for name in names}


def _ensure_outputs_available(
    output_paths: Iterable[Path],
    *,
    overwrite: bool,
) -> None:
    if overwrite:
        return
    existing = [path for path in output_paths if path.exists()]
    if existing:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"Output file already exists: {joined}. Pass overwrite=True to replace it."
        )


def write_audio_resampling_outputs(
    baseline_path: PathLike,
    solicited_path: PathLike,
    longitudinal_path: PathLike,
    output_dir: PathLike,
    *,
    overwrite: bool = False,
    master_seed: int = MASTER_SEED,
) -> Dict[str, Path]:
    """Generate and write the requested solicited and longitudinal samples."""
    output_directory = Path(output_dir).expanduser()
    outputs = _output_paths(output_directory)
    _ensure_outputs_available(outputs.values(), overwrite=overwrite)

    baseline = read_table(baseline_path)
    solicited = prepare_audio_metadata(read_table(solicited_path), baseline)
    longitudinal = prepare_audio_metadata(read_table(longitudinal_path), baseline)
    replicate_seeds = derive_replicate_seeds(master_seed=master_seed)

    samples = {
        SOLICITED_OUTPUT_NAME: sample_k_per_participant(
            solicited,
            k=SOLICITED_K,
            seed=master_seed,
        ),
        LONGITUDINAL_272_OUTPUT_NAME: sample_k_per_participant(
            longitudinal,
            k=LONGITUDINAL_272_K,
            seed=master_seed,
        ),
    }
    for output_name, replicate_seed in zip(
        LONGITUDINAL_REPLICATE_OUTPUT_NAMES,
        replicate_seeds,
    ):
        samples[output_name] = sample_k_per_participant(
            longitudinal,
            k=LONGITUDINAL_REPLICATE_K,
            seed=replicate_seed,
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    for output_name, output_path in outputs.items():
        samples[output_name].to_excel(output_path, index=False)
    return outputs
