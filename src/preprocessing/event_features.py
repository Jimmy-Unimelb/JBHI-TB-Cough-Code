"""Extract historical 92-dimensional handcrafted features from cough events."""

from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import librosa
import numpy as np
import pandas as pd
from scipy.stats import entropy
from tqdm import tqdm


PathLike = Union[str, Path]

SR = 44100
N_FFT = 1102
HOP_LENGTH = 441
N_MELS = 40
N_MFCC = 13
FMIN = 20.0
FMAX = 22050.0
EPS = 1e-12

METADATA_COLUMNS = ["ID", "filename", "path", "label"]
FAILED_COLUMNS = METADATA_COLUMNS + ["reason"]


def _build_feature_columns() -> List[str]:
    columns = [
        "zcr_mean",
        "zcr_std",
        "zcr_max",
        "centroid_mean",
        "centroid_std",
        "bandwidth_mean",
        "bandwidth_std",
        "rolloff85_mean",
        "rolloff95_mean",
        "flatness_mean",
        "spec_entropy_mean",
        "spec_entropy_std",
        "ratio_mid_low",
        "ratio_high_low",
    ]
    for index in range(1, N_MFCC + 1):
        columns.extend(
            [
                f"mfcc_{index}_mean",
                f"mfcc_{index}_std",
                f"delta_mfcc_{index}_mean",
                f"delta_mfcc_{index}_std",
                f"delta2_mfcc_{index}_mean",
                f"delta2_mfcc_{index}_std",
            ]
        )
    return columns


FEATURE_COLUMNS = _build_feature_columns()


def peak_normalize(audio: np.ndarray) -> np.ndarray:
    """Normalize audio amplitude by its finite absolute peak."""
    if audio is None or audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak <= 0.0 or not np.isfinite(peak):
        return audio
    return audio / (peak + EPS)


def compute_mel_band_ratios(
    mel_power: np.ndarray,
    fmin: float,
    fmax: float,
) -> Tuple[float, float]:
    """Return mid-to-low and high-to-low Mel-band power ratios."""
    if mel_power is None or mel_power.size == 0:
        return np.nan, np.nan

    mel_freqs = librosa.mel_frequencies(
        n_mels=mel_power.shape[0],
        fmin=fmin,
        fmax=fmax,
    )
    low_idx = mel_freqs < 500
    mid_idx = (mel_freqs >= 500) & (mel_freqs < 2000)
    high_idx = mel_freqs >= 2000

    def safe_mean(values: np.ndarray) -> float:
        return float(np.mean(values)) if values.size > 0 else np.nan

    low_energy = safe_mean(mel_power[low_idx])
    mid_energy = safe_mean(mel_power[mid_idx])
    high_energy = safe_mean(mel_power[high_idx])
    if not np.isfinite(low_energy):
        return np.nan, np.nan

    mid_low = mid_energy / (low_energy + 1e-6) if np.isfinite(mid_energy) else np.nan
    high_low = high_energy / (low_energy + 1e-6) if np.isfinite(high_energy) else np.nan
    return mid_low, high_low


def compute_delta_mfcc(
    mfcc: np.ndarray,
    order: int = 1,
    max_width: int = 9,
) -> np.ndarray:
    """Compute MFCC deltas while preserving the historical short-audio behavior."""
    if mfcc is None or mfcc.size == 0:
        raise ValueError("MFCC matrix is empty")

    n_frames = mfcc.shape[1]
    width = min(max_width, n_frames)
    if width % 2 == 0:
        width -= 1
    width = max(width, 3)

    if n_frames < width:
        pad = width - n_frames
        mfcc = np.pad(mfcc, ((0, 0), (0, pad)), mode="edge")

    return librosa.feature.delta(mfcc, order=order, width=width, mode="nearest")


def _safe_float(value: Any) -> float:
    """Convert a value to a finite float, replacing invalid values with zero."""
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(converted):
        return 0.0
    return converted


def analysis_parameters(sample_rate: int) -> Tuple[int, int, float]:
    """Keep 25 ms frames and 10 ms hops at either supported sample rate."""
    if sample_rate == SR:
        return N_FFT, HOP_LENGTH, FMAX
    if sample_rate == 16000:
        return 400, 160, 8000.0
    raise ValueError("sample_rate must be 16000 or 44100 Hz")


def extract_event_features(
    audio_path: PathLike,
    *,
    sample_rate: int = SR,
) -> Dict[str, float]:
    """Extract 92 features from the full audio, retaining historical defaults."""
    n_fft, hop_length, fmax = analysis_parameters(sample_rate)
    path = Path(audio_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    audio, sr = librosa.load(path, sr=None if sample_rate == 16000 else sample_rate, mono=True)
    if audio is None or len(audio) == 0:
        raise ValueError(f"Audio file is empty: {path}")

    if sr != sample_rate:
        import torch
        import torchaudio

        audio = torchaudio.functional.resample(torch.from_numpy(audio), sr, sample_rate).numpy()
        sr = sample_rate

    audio = peak_normalize(audio)
    fmax = min(fmax, float(sr) / 2.0)

    zcr = librosa.feature.zero_crossing_rate(
        audio,
        frame_length=n_fft,
        hop_length=hop_length,
    )[0]
    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
    )[0]
    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
    )[0]
    rolloff85 = librosa.feature.spectral_rolloff(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        roll_percent=0.85,
    )[0]
    rolloff95 = librosa.feature.spectral_rolloff(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        roll_percent=0.95,
    )[0]
    flatness = librosa.feature.spectral_flatness(
        y=audio,
        n_fft=n_fft,
        hop_length=hop_length,
    )[0]

    power = np.abs(
        librosa.stft(
            audio,
            n_fft=n_fft,
            hop_length=hop_length,
            center=True,
        )
    ) ** 2
    normalized_power = power / (power.sum(axis=0, keepdims=True) + EPS)
    spectral_entropy = entropy(normalized_power, base=2, axis=0)

    mel_power = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=fmax,
        power=2.0,
    )
    ratio_mid_low, ratio_high_low = compute_mel_band_ratios(
        mel_power,
        fmin=FMIN,
        fmax=fmax,
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=fmax,
    )
    delta_mfcc = compute_delta_mfcc(mfcc, order=1)
    delta2_mfcc = compute_delta_mfcc(mfcc, order=2)

    features: Dict[str, float] = {
        "zcr_mean": _safe_float(zcr.mean()),
        "zcr_std": _safe_float(zcr.std()),
        "zcr_max": _safe_float(zcr.max()),
        "centroid_mean": _safe_float(centroid.mean()),
        "centroid_std": _safe_float(centroid.std()),
        "bandwidth_mean": _safe_float(bandwidth.mean()),
        "bandwidth_std": _safe_float(bandwidth.std()),
        "rolloff85_mean": _safe_float(rolloff85.mean()),
        "rolloff95_mean": _safe_float(rolloff95.mean()),
        "flatness_mean": _safe_float(flatness.mean()),
        "spec_entropy_mean": _safe_float(spectral_entropy.mean()),
        "spec_entropy_std": _safe_float(spectral_entropy.std()),
        "ratio_mid_low": _safe_float(ratio_mid_low),
        "ratio_high_low": _safe_float(ratio_high_low),
    }

    for index in range(N_MFCC):
        name_index = index + 1
        features[f"mfcc_{name_index}_mean"] = _safe_float(mfcc[index].mean())
        features[f"mfcc_{name_index}_std"] = _safe_float(mfcc[index].std())
        features[f"delta_mfcc_{name_index}_mean"] = _safe_float(
            delta_mfcc[index].mean()
        )
        features[f"delta_mfcc_{name_index}_std"] = _safe_float(
            delta_mfcc[index].std()
        )
        features[f"delta2_mfcc_{name_index}_mean"] = _safe_float(
            delta2_mfcc[index].mean()
        )
        features[f"delta2_mfcc_{name_index}_std"] = _safe_float(
            delta2_mfcc[index].std()
        )

    return features


def read_metadata_table(metadata_path: PathLike) -> pd.DataFrame:
    """Read CSV or Excel event metadata and validate its required columns."""
    path = Path(metadata_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Metadata table not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        metadata = pd.read_csv(path)
    elif suffix in {".xlsx", ".xls"}:
        metadata = pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported metadata file type: {path}")

    available_columns = {str(column).strip().lower(): column for column in metadata.columns}
    selected_columns = {
        column: available_columns.get(column.lower()) for column in METADATA_COLUMNS
    }
    missing = [column for column, source in selected_columns.items() if source is None]
    if missing:
        raise ValueError(
            f"Metadata table is missing required columns: {missing}. "
            f"Required columns: {METADATA_COLUMNS}"
        )
    normalized = metadata[list(selected_columns.values())].copy()
    return normalized.rename(columns={source: column for column, source in selected_columns.items()})


def _ensure_output_paths_available(
    output_path: Path,
    failed_output_path: Path,
    overwrite: bool,
) -> None:
    if output_path.resolve() == failed_output_path.resolve():
        raise ValueError("Feature output and failed-row output must be different files")
    if overwrite:
        return

    existing = [path for path in (output_path, failed_output_path) if path.exists()]
    if existing:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"Output file already exists: {joined}. Pass overwrite=True to replace it."
        )


def extract_feature_table(
    metadata_path: PathLike,
    output_path: PathLike,
    failed_output_path: PathLike,
    *,
    sample_rate: int = SR,
    overwrite: bool = False,
    show_progress: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract event-level features and always write feature and failure CSV files."""
    analysis_parameters(sample_rate)
    output = Path(output_path).expanduser()
    failed_output = Path(failed_output_path).expanduser()
    _ensure_output_paths_available(output, failed_output, overwrite)
    metadata = read_metadata_table(metadata_path)

    records: List[Dict[str, Any]] = []
    failed_records: List[Dict[str, Any]] = []
    rows = tqdm(
        metadata.itertuples(index=False),
        total=len(metadata),
        desc="Extracting event-level features",
        disable=not show_progress,
    )
    for row in rows:
        row_metadata = {column: getattr(row, column) for column in METADATA_COLUMNS}
        try:
            features = extract_event_features(row_metadata["path"], sample_rate=sample_rate)
        except Exception as exc:
            failed_records.append(
                {
                    **row_metadata,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        records.append({**row_metadata, **features})

    feature_table = pd.DataFrame(records, columns=METADATA_COLUMNS + FEATURE_COLUMNS)
    failed_table = pd.DataFrame(failed_records, columns=FAILED_COLUMNS)

    output.parent.mkdir(parents=True, exist_ok=True)
    failed_output.parent.mkdir(parents=True, exist_ok=True)
    feature_table.to_csv(output, index=False)
    failed_table.to_csv(failed_output, index=False)
    return feature_table, failed_table
