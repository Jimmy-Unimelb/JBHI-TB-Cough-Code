import hashlib
import os
import random
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Mapping, Type

import numpy as np
import pandas as pd
import soundfile as sf
from audiomentations import (
    AddBackgroundNoise,
    BandPassFilter,
    Gain,
    PitchShift,
    SevenBandParametricEQ,
    Shift,
    TimeStretch,
)


NOISE_DIR = Path(os.environ.get("TB_DREAM_NOISE_DIR", "data/noise"))
INPUT_WORKBOOKS = {
    "solicited": (
        Path("2.Participant Splitting&Resample/so_paired_8.xlsx"),
    ),
    "longitudinal": (
        Path("2.Participant Splitting&Resample/lo_paired_272.xlsx"),
        Path("2.Participant Splitting&Resample/lo_paired_8_rep01.xlsx"),
        Path("2.Participant Splitting&Resample/lo_paired_8_rep02.xlsx"),
        Path("2.Participant Splitting&Resample/lo_paired_8_rep03.xlsx"),
        Path("2.Participant Splitting&Resample/lo_paired_8_rep04.xlsx"),
        Path("2.Participant Splitting&Resample/lo_paired_8_rep05.xlsx"),
    ),
}
REALPATH_WORKBOOKS = {
    "solicited": Path("features/solicited_realpath.xlsx"),
    "longitudinal": Path("features/longitudinal_realpath.xlsx"),
}
WORKBOOK_REQUIRED_COLUMNS = {"ID", "filename", "label", "sound_prediction_score"}
REALPATH_REQUIRED_COLUMNS = {"ID", "filename", "path", "label"}
MANIFEST_COLUMNS = ["cough_mode", "ID", "filename", "path", "label"]
EXTRACTOR_METADATA_COLUMNS = ["ID", "filename", "path", "label"]
FEATURE_TYPES = ("Handcrafted", "wav2vec", "HuBERT", "Whisper")
MASTER_SEED = 76
EPS = 1e-12
NOISE_LOG_COLUMNS = [
    "cough_mode",
    "filename",
    "source_audio_path",
    "augmented_audio_path",
    "noise_file_path",
    "noise_start_index",
    "noise_end_index",
    "snr_db",
    "sample_rate",
    "seed",
]


@dataclass(frozen=True)
class AugmentConfig:
    transform_class: Type
    kwargs: Mapping[str, Any]

    def build(self):
        return self.transform_class(**dict(self.kwargs))


AUGMENT_CONFIGS = {
    "noise": AugmentConfig(
        AddBackgroundNoise,
        {
            "sounds_path": NOISE_DIR,
            "min_snr_db": 15,
            "max_snr_db": 35,
            "p": 1.0,
        },
    ),
    "shift": AugmentConfig(
        Shift,
        {
            "min_shift": -0.05,
            "max_shift": 0.05,
            "shift_unit": "seconds",
            "rollover": False,
            "fade_duration": 0.005,
            "p": 1.0,
        },
    ),
    "speed": AugmentConfig(
        TimeStretch,
        {
            "min_rate": 0.95,
            "max_rate": 1.05,
            "leave_length_unchanged": True,
            "method": "signalsmith_stretch",
            "p": 1.0,
        },
    ),
    "eq": AugmentConfig(
        SevenBandParametricEQ,
        {
            "min_gain_db": -4,
            "max_gain_db": 4,
            "p": 1.0,
        },
    ),
    "bandpass": AugmentConfig(
        BandPassFilter,
        {
            "min_center_freq": 1000,
            "max_center_freq": 2500,
            "min_bandwidth_fraction": 1.5,
            "max_bandwidth_fraction": 1.99,
            "min_rolloff": 12,
            "max_rolloff": 24,
            "zero_phase": False,
            "p": 1.0,
        },
    ),
    "pitch": AugmentConfig(
        PitchShift,
        {
            "min_semitones": -1,
            "max_semitones": 1,
            "method": "signalsmith_stretch",
            "p": 1.0,
        },
    ),
    "gain": AugmentConfig(
        Gain,
        {
            "min_gain_db": -6,
            "max_gain_db": 6,
            "p": 1.0,
        },
    ),
}


def build_augmentation_transform(name: str):
    try:
        config = AUGMENT_CONFIGS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown augmentation: {name}") from exc
    return config.build()


def stable_augmentation_seed(master_seed, augmentation_name, cough_mode, filename) -> int:
    key = "\x1f".join(
        [
            str(master_seed),
            str(augmentation_name),
            str(cough_mode),
            str(filename),
        ]
    )
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % (2**32 - 1)


def load_audio_float32_mono(path):
    path = Path(path)
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    samples = np.asarray(samples, dtype=np.float32)

    if samples.ndim == 2:
        samples = samples.mean(axis=1, dtype=np.float32)
    elif samples.ndim != 1:
        raise ValueError(f"Expected 1-D or 2-D audio samples for {path}; got shape {samples.shape}")

    if samples.size == 0:
        raise ValueError(f"Audio file is empty: {path}")
    if not np.isfinite(samples).all():
        raise ValueError(f"Audio file contains non-finite samples: {path}")

    return np.ascontiguousarray(samples, dtype=np.float32), int(sample_rate)


def peak_normalize_np(samples):
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1:
        raise ValueError(f"Expected 1-D samples; got shape {samples.shape}")
    if samples.size == 0:
        raise ValueError("Audio samples are empty")
    if not np.isfinite(samples).all():
        raise ValueError("Audio samples contain non-finite values")

    peak = float(np.max(np.abs(samples)))
    if np.isfinite(peak) and peak > EPS:
        return np.ascontiguousarray(samples / peak, dtype=np.float32)
    return np.ascontiguousarray(samples, dtype=np.float32)


def _augmented_audio_cache_path(output_root, augmentation_name, cough_mode, filename):
    return (
        Path(output_root)
        / "_audio"
        / str(augmentation_name)
        / str(cough_mode)
        / f"{Path(str(filename)).stem}.wav"
    )


def _validate_augmentation_names(augmentation_names):
    unknown = [name for name in augmentation_names if name not in AUGMENT_CONFIGS]
    if unknown:
        raise ValueError(f"Unknown augmentation: {unknown[0]}")


def _get_transform(name, transforms):
    if transforms and name in transforms:
        return transforms[name]
    return build_augmentation_transform(name)


def _apply_transform(transform, samples, sample_rate):
    augmented = transform(samples, sample_rate)
    augmented = np.asarray(augmented, dtype=np.float32)
    if augmented.ndim == 2:
        augmented = augmented.mean(axis=1, dtype=np.float32)
    return augmented


def _noise_log_row(row, target_path, sample_rate, seed, parameters):
    return {
        "cough_mode": row["cough_mode"],
        "filename": row["filename"],
        "source_audio_path": row["path"],
        "augmented_audio_path": str(target_path),
        "noise_file_path": parameters.get("noise_file_path"),
        "noise_start_index": parameters.get("noise_start_index"),
        "noise_end_index": parameters.get("noise_end_index"),
        "snr_db": parameters.get("snr_db"),
        "sample_rate": sample_rate,
        "seed": seed,
    }


def write_augmented_audio_cache(
    metadata,
    augmentation_names=None,
    output_root=Path("features/Augmented"),
    overwrite=False,
    resume=False,
    transforms=None,
    master_seed=MASTER_SEED,
):
    if overwrite and resume:
        raise ValueError("overwrite and resume are mutually exclusive")
    _validate_columns(metadata, set(MANIFEST_COLUMNS), "metadata")

    if augmentation_names is None:
        augmentation_names = list(AUGMENT_CONFIGS)
    else:
        augmentation_names = list(augmentation_names)
    _validate_augmentation_names(augmentation_names)

    output_root = Path(output_root)
    transforms = transforms or {}
    noise_log_path = output_root / "noise" / "noise_sampling_log.csv"
    if "noise" in augmentation_names and noise_log_path.exists() and not (overwrite or resume):
        raise FileExistsError(f"Noise sampling log already exists: {noise_log_path}")

    target_paths = []
    for _, row in metadata.iterrows():
        for augmentation_name in augmentation_names:
            target_paths.append(
                _augmented_audio_cache_path(
                    output_root,
                    augmentation_name,
                    row["cough_mode"],
                    row["filename"],
                )
            )
    duplicate_targets = pd.Series([str(path) for path in target_paths])
    duplicated = duplicate_targets[duplicate_targets.duplicated(keep=False)]
    if not duplicated.empty:
        raise ValueError(f"Duplicate augmented audio cache path: {duplicated.iloc[0]}")
    existing_targets = [path for path in target_paths if path.exists()]
    if existing_targets and not (overwrite or resume):
        raise FileExistsError(f"Augmented audio cache already exists: {existing_targets[0]}")

    transform_by_name = {
        name: _get_transform(name, transforms)
        for name in augmentation_names
    }
    output_rows = []
    noise_rows = []

    for _, row in metadata.iterrows():
        source_samples = None
        sample_rate = None
        for augmentation_name in augmentation_names:
            seed = stable_augmentation_seed(
                master_seed,
                augmentation_name,
                row["cough_mode"],
                row["filename"],
            )
            target_path = _augmented_audio_cache_path(
                output_root,
                augmentation_name,
                row["cough_mode"],
                row["filename"],
            )
            if resume and target_path.exists():
                augmented = None
            else:
                if source_samples is None or sample_rate is None:
                    source_samples, sample_rate = load_audio_float32_mono(row["path"])
                random.seed(seed)
                np.random.seed(seed)

                transform = transform_by_name[augmentation_name]
                augmented = _apply_transform(transform, source_samples, sample_rate)
                augmented = peak_normalize_np(augmented)
                target_path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(target_path, augmented, sample_rate, subtype="FLOAT")

            output_rows.append(
                {
                    "cough_mode": row["cough_mode"],
                    "ID": row["ID"],
                    "filename": row["filename"],
                    "path": str(target_path),
                    "label": row["label"],
                    "augmentation": augmentation_name,
                }
            )

            if augmentation_name == "noise" and augmented is not None:
                parameters = getattr(transform, "parameters", None)
                if isinstance(parameters, Mapping):
                    noise_rows.append(_noise_log_row(row, target_path, sample_rate, seed, parameters))

    if noise_rows:
        noise_log_path.parent.mkdir(parents=True, exist_ok=True)
        noise_log = pd.DataFrame(noise_rows, columns=NOISE_LOG_COLUMNS)
        if resume and noise_log_path.exists():
            existing_log = pd.read_csv(noise_log_path)
            _validate_columns(existing_log, set(NOISE_LOG_COLUMNS), noise_log_path)
            noise_log = pd.concat(
                [existing_log.loc[:, NOISE_LOG_COLUMNS], noise_log],
                ignore_index=True,
            )
            noise_log = noise_log.drop_duplicates("augmented_audio_path", keep="last")
        noise_log.to_csv(noise_log_path, index=False)
    elif overwrite and noise_log_path.exists():
        noise_log_path.unlink()

    return pd.DataFrame(
        output_rows,
        columns=["cough_mode", "ID", "filename", "path", "label", "augmentation"],
    )


def read_table(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input table not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)

    raise ValueError(f"Unsupported table format for {path}; expected .csv, .xlsx, or .xls")


def _validate_columns(df, required_columns, path):
    missing = sorted(required_columns.difference(df.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def _filename_stem(value):
    return Path(str(value)).stem


def build_unique_audio_manifest(input_workbooks, realpath_workbooks):
    manifest_parts = []

    for cough_mode, workbook_paths in input_workbooks.items():
        if cough_mode not in realpath_workbooks:
            raise ValueError(f"Missing realpath workbook for cough_mode: {cough_mode}")

        realpath_path = realpath_workbooks[cough_mode]
        realpath_df = read_table(realpath_path)
        _validate_columns(realpath_df, REALPATH_REQUIRED_COLUMNS, realpath_path)
        realpath_lookup = realpath_df.loc[:, ["ID", "filename", "path", "label"]].copy()
        realpath_lookup["_stem"] = realpath_lookup["filename"].map(_filename_stem)
        realpath_lookup = realpath_lookup.drop_duplicates("_stem", keep="first")

        mode_rows = []
        for workbook_path in workbook_paths:
            workbook_df = read_table(workbook_path)
            _validate_columns(workbook_df, WORKBOOK_REQUIRED_COLUMNS, workbook_path)
            workbook_rows = workbook_df.loc[:, ["ID", "filename", "label", "sound_prediction_score"]].copy()
            workbook_rows["_workbook_filename"] = workbook_rows["filename"]
            workbook_rows["_stem"] = workbook_rows["filename"].map(_filename_stem)
            mode_rows.append(workbook_rows)

        if not mode_rows:
            continue

        mode_df = pd.concat(mode_rows, ignore_index=True)
        mode_df = mode_df.drop_duplicates("_stem", keep="first")
        merged = mode_df.merge(realpath_lookup, how="left", on="_stem", suffixes=("_workbook", ""))
        missing = merged[merged["path"].isna()]
        if not missing.empty:
            examples = ", ".join(missing["_workbook_filename"].astype(str).head(5))
            raise ValueError(
                f"Workbook filenames for cough_mode '{cough_mode}' could not be mapped "
                f"to realpath by stem: {examples}"
            )
        id_conflicts = merged["ID_workbook"].astype(str) != merged["ID"].astype(str)
        label_conflicts = (
            pd.to_numeric(merged["label_workbook"], errors="coerce")
            != pd.to_numeric(merged["label"], errors="coerce")
        )
        conflicts = merged[id_conflicts | label_conflicts]
        if not conflicts.empty:
            examples = ", ".join(conflicts["_workbook_filename"].astype(str).head(5))
            raise ValueError(
                f"Workbook metadata for cough_mode '{cough_mode}' conflicts with "
                f"realpath by stem: {examples}"
            )

        merged.insert(0, "cough_mode", cough_mode)
        manifest_parts.append(merged.loc[:, MANIFEST_COLUMNS])

    if not manifest_parts:
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    return pd.concat(manifest_parts, ignore_index=True).loc[:, MANIFEST_COLUMNS]


def build_default_unique_audio_manifest(project_root=Path(".")):
    project_root = Path(project_root)
    input_workbooks = {
        cough_mode: tuple(project_root / path for path in paths)
        for cough_mode, paths in INPUT_WORKBOOKS.items()
    }
    realpath_workbooks = {
        cough_mode: project_root / path
        for cough_mode, path in REALPATH_WORKBOOKS.items()
    }
    return build_unique_audio_manifest(input_workbooks, realpath_workbooks)


def _validate_feature_types(feature_types):
    unknown = [feature_type for feature_type in feature_types if feature_type not in FEATURE_TYPES]
    if unknown:
        raise ValueError(f"Unknown feature type: {unknown[0]}")


def _normalise_augmentations(augmentations):
    if augmentations is None:
        augmentations = list(AUGMENT_CONFIGS)
    else:
        augmentations = list(augmentations)
    _validate_augmentation_names(augmentations)
    return augmentations


def _normalise_feature_types(feature_types):
    if feature_types is None:
        feature_types = list(FEATURE_TYPES)
    else:
        feature_types = list(feature_types)
    _validate_feature_types(feature_types)
    return feature_types


def _coerce_source_manifest(metadata):
    if metadata is None:
        manifest = build_default_unique_audio_manifest()
    elif isinstance(metadata, pd.DataFrame):
        manifest = metadata.copy()
    else:
        manifest = read_table(metadata)

    _validate_columns(manifest, set(MANIFEST_COLUMNS), "metadata")
    return manifest.loc[:, MANIFEST_COLUMNS].copy()


def _limit_manifest_per_mode(manifest, limit_per_mode):
    if limit_per_mode is None:
        return manifest
    if limit_per_mode < 1:
        raise ValueError("limit_per_mode must be a positive integer")

    limited_parts = []
    for _, group in manifest.groupby("cough_mode", sort=False):
        limited_parts.append(group.head(limit_per_mode))
    if not limited_parts:
        return manifest.iloc[0:0].copy()
    return pd.concat(limited_parts, ignore_index=True)


def plan_augmented_feature_outputs(output_root, augmentation_name, cough_mode):
    output_root = Path(output_root)
    augmentation_root = output_root / str(augmentation_name)
    cough_mode = str(cough_mode)

    return {
        "Handcrafted": {
            "feature_output": (
                augmentation_root
                / "Handcrafted"
                / f"{cough_mode}_handcrafted_features.csv"
            ),
            "failed_output": (
                augmentation_root
                / "Handcrafted"
                / f"{cough_mode}_handcrafted_failed.csv"
            ),
        },
        "wav2vec": {
            "output_dir": augmentation_root / "wav2vec" / cough_mode,
            "manifest_output": (
                augmentation_root
                / "wav2vec"
                / f"{cough_mode}_wav2vec.xlsx"
            ),
            "failed_output": (
                augmentation_root
                / "wav2vec"
                / f"{cough_mode}_wav2vec_failed.csv"
            ),
        },
        "HuBERT": {
            "output_dir": augmentation_root / "HuBERT" / cough_mode,
            "manifest_output": (
                augmentation_root
                / "HuBERT"
                / f"{cough_mode}_hubert.xlsx"
            ),
            "failed_output": (
                augmentation_root
                / "HuBERT"
                / f"{cough_mode}_hubert_failed.csv"
            ),
        },
        "Whisper": {
            "output_dir": augmentation_root / "Whisper" / cough_mode,
            "manifest_output": (
                augmentation_root
                / "Whisper"
                / f"{cough_mode}_whisper.xlsx"
            ),
            "failed_output": (
                augmentation_root
                / "Whisper"
                / f"{cough_mode}_whisper_failed.csv"
            ),
        },
    }


def write_augmented_metadata_tables(cache_manifest, output_root):
    required = set(MANIFEST_COLUMNS + ["augmentation"])
    _validate_columns(cache_manifest, required, "cache_manifest")

    output_root = Path(output_root)
    metadata_paths = {}
    for (augmentation, cough_mode), group in cache_manifest.groupby(
        ["augmentation", "cough_mode"],
        sort=False,
    ):
        metadata_path = (
            output_root
            / str(augmentation)
            / "metadata"
            / f"{cough_mode}_metadata.csv"
        )
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        group.loc[:, EXTRACTOR_METADATA_COLUMNS].to_csv(metadata_path, index=False)
        metadata_paths[(augmentation, cough_mode)] = metadata_path
    return metadata_paths


def _default_extractor(feature_type):
    if feature_type == "Handcrafted":
        from src.preprocessing.event_features import extract_feature_table

        return partial(extract_feature_table, sample_rate=16000)
    if feature_type == "wav2vec":
        from src.preprocessing.wav2vec_embeddings import extract_embedding_manifest

        return extract_embedding_manifest
    if feature_type == "HuBERT":
        from src.preprocessing.hubert_embeddings import extract_embedding_manifest

        return extract_embedding_manifest
    if feature_type == "Whisper":
        from src.preprocessing.whisper_embeddings import extract_embedding_manifest

        return extract_embedding_manifest
    raise ValueError(f"Unknown feature type: {feature_type}")


def _dry_run_summary(manifest, augmentations, feature_types):
    records = []
    for cough_mode, group in manifest.groupby("cough_mode", sort=False):
        records.append(
            {
                "cough_mode": cough_mode,
                "source_count": int(len(group)),
                "augmentations": ",".join(augmentations),
                "feature_types": ",".join(feature_types),
                "dry_run": True,
            }
        )
    return pd.DataFrame(
        records,
        columns=["cough_mode", "source_count", "augmentations", "feature_types", "dry_run"],
    )


def _summary_row(augmentation, cough_mode, feature_type, metadata_path, outputs):
    row = {
        "augmentation": augmentation,
        "cough_mode": cough_mode,
        "feature_type": feature_type,
        "metadata_path": str(metadata_path),
        "feature_output": None,
        "output_dir": None,
        "manifest_output": None,
        "failed_output": None,
    }
    for key, value in outputs.items():
        row[key] = str(value)
    return row


def _handcrafted_outputs_complete(metadata_path, feature_output, failed_output):
    feature_output = Path(feature_output)
    failed_output = Path(failed_output)
    if not feature_output.exists() or not failed_output.exists():
        return False

    metadata_rows = len(read_table(metadata_path))
    feature_rows = len(pd.read_csv(feature_output))
    failed_rows = len(pd.read_csv(failed_output))
    return feature_rows + failed_rows == metadata_rows


def _remove_incomplete_handcrafted_outputs(feature_output, failed_output):
    for path in (Path(feature_output), Path(failed_output)):
        if path.exists():
            path.unlink()


def extract_augmented_features(
    metadata=None,
    *,
    augmentations=None,
    feature_types=None,
    output_root=Path("features/Augmented"),
    limit_per_mode=None,
    overwrite=False,
    resume=False,
    device="auto",
    dry_run=False,
    extractors=None,
    transforms=None,
    whisper_batch_size=1,
    show_progress=False,
):
    if overwrite and resume:
        raise ValueError("overwrite and resume are mutually exclusive")

    augmentations = _normalise_augmentations(augmentations)
    feature_types = _normalise_feature_types(feature_types)
    source_manifest = _limit_manifest_per_mode(
        _coerce_source_manifest(metadata),
        limit_per_mode,
    )

    if dry_run:
        return _dry_run_summary(source_manifest, augmentations, feature_types)

    output_root = Path(output_root)
    cache_manifest = write_augmented_audio_cache(
        source_manifest,
        augmentation_names=augmentations,
        output_root=output_root,
        overwrite=overwrite,
        resume=resume,
        transforms=transforms,
    )
    metadata_paths = write_augmented_metadata_tables(cache_manifest, output_root)
    extractors = extractors or {}
    extractor_device = None if device == "auto" else device

    summary_rows = []
    for (augmentation, cough_mode), metadata_path in metadata_paths.items():
        planned_outputs = plan_augmented_feature_outputs(output_root, augmentation, cough_mode)
        for feature_type in feature_types:
            extractor = extractors.get(feature_type)
            if extractor is None:
                extractor = _default_extractor(feature_type)
            outputs = planned_outputs[feature_type]

            if feature_type == "Handcrafted":
                outputs["feature_output"].parent.mkdir(parents=True, exist_ok=True)
                outputs["failed_output"].parent.mkdir(parents=True, exist_ok=True)
                if not resume or not _handcrafted_outputs_complete(
                    metadata_path,
                    outputs["feature_output"],
                    outputs["failed_output"],
                ):
                    if resume:
                        _remove_incomplete_handcrafted_outputs(
                            outputs["feature_output"],
                            outputs["failed_output"],
                        )
                    extractor(
                        metadata_path,
                        outputs["feature_output"],
                        outputs["failed_output"],
                        overwrite=overwrite,
                        show_progress=show_progress,
                    )
            else:
                outputs["output_dir"].mkdir(parents=True, exist_ok=True)
                outputs["manifest_output"].parent.mkdir(parents=True, exist_ok=True)
                outputs["failed_output"].parent.mkdir(parents=True, exist_ok=True)
                extractor(
                    metadata_path,
                    outputs["output_dir"],
                    outputs["manifest_output"],
                    outputs["failed_output"],
                    overwrite=overwrite,
                    resume=resume,
                    show_progress=show_progress,
                    device=extractor_device,
                    **({"batch_size": whisper_batch_size} if feature_type == "Whisper" else {}),
                )
            summary_rows.append(
                _summary_row(augmentation, cough_mode, feature_type, metadata_path, outputs)
            )

    return pd.DataFrame(
        summary_rows,
        columns=[
            "augmentation",
            "cough_mode",
            "feature_type",
            "metadata_path",
            "feature_output",
            "output_dir",
            "manifest_output",
            "failed_output",
        ],
    )
