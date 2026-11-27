"""Select and plot representative cough events for manuscript figures."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Union
import warnings

import librosa
import matplotlib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "axes.titleweight": "bold",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
    }
)
import matplotlib.pyplot as plt


PathLike = Union[str, Path]

SEED = 76
TARGET_SR = 16000
N_MFCC = 13
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 64
EPS = 1e-12
NEAR_SILENT_PEAK = 1e-4
CLIPPING_AMPLITUDE = 0.999
SEVERE_CLIPPING_FRACTION = 0.2
DISPLAY_MFCC_START = 1
DISPLAY_N_MFCC = N_MFCC - DISPLAY_MFCC_START

CANDIDATE_COLUMNS = ["ID", "filename", "label", "sound_prediction_score"]
MANIFEST_COLUMNS = ["ID", "filename", "path", "label"]
TABLE_OUTPUT_NAMES = [
    "selected_representative_samples.csv",
    "selected_figure_2x2_samples.csv",
    "all_candidate_ranking.csv",
]
SCALE_OUTPUT_NAME = "figure_4audio_mfcc_mel_scale_summary.csv"
FIGURE_STEMS = [
    "figure_active_TB_vs_nonTB_waveform_MFCC",
    "figure_passive_TB_vs_nonTB_waveform_MFCC",
    "figure_4audio_waveform_MFCC_mel_spectrogram",
]
FIGURE_SUFFIXES = [".png", ".pdf", ".svg"]
LOG_OUTPUT_NAME = "representative_cough_figures.log"


@dataclass(frozen=True)
class AudioAnalysis:
    """Audio waveform, MFCC summary, and eligibility status for one event."""

    audio_path: str
    waveform: np.ndarray
    duration_seconds: float
    mfcc: np.ndarray
    mel_db: np.ndarray
    selection_vector: np.ndarray
    peak_amplitude: float
    clipping_fraction: float
    read_audio_status: str
    eligible: bool
    notes: str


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


def _candidate_wav_filename(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Candidate metadata contains a missing or empty filename")
    return Path(value).with_suffix(".wav").name


def _validate_manifest_paths(manifest: pd.DataFrame) -> None:
    for row in manifest.itertuples(index=False):
        if not isinstance(row.filename, str) or not row.filename.strip():
            raise ValueError("Manifest contains a missing or empty filename")
        if not isinstance(row.path, str) or not row.path.strip():
            raise ValueError("Manifest contains a missing or empty path")
        if Path(row.path).name != row.filename:
            raise ValueError(
                "Manifest path basename must equal manifest filename: "
                f"{row.path!r} != {row.filename!r}"
            )


def resolve_candidate_paths(
    candidates: pd.DataFrame,
    manifest: pd.DataFrame,
    *,
    cough_type: str,
) -> pd.DataFrame:
    """Resolve sampled candidate filenames to validated local WAV paths."""
    _require_columns(candidates, CANDIDATE_COLUMNS, table_name="Candidate metadata")
    _require_columns(manifest, MANIFEST_COLUMNS, table_name="Manifest")
    if not isinstance(cough_type, str) or not cough_type.strip():
        raise ValueError("cough_type must be a non-empty string")

    candidate_rows = candidates[CANDIDATE_COLUMNS].copy()
    candidate_rows["filename"] = candidate_rows["filename"].map(
        _candidate_wav_filename
    )
    candidate_rows["_candidate_row"] = range(len(candidate_rows))
    candidate_rows = candidate_rows.rename(
        columns={
            "ID": "participant_id",
            "label": "candidate_label",
        }
    )

    manifest_rows = manifest[MANIFEST_COLUMNS].copy()
    _validate_manifest_paths(manifest_rows)
    manifest_rows = manifest_rows.rename(
        columns={
            "ID": "participant_id",
            "path": "audio_path",
            "label": "manifest_label",
        }
    )

    merged = candidate_rows.merge(
        manifest_rows,
        on=["participant_id", "filename"],
        how="left",
        indicator=True,
    )
    match_counts = (
        merged["_merge"]
        .eq("both")
        .groupby(merged["_candidate_row"])
        .sum()
        .reindex(candidate_rows["_candidate_row"], fill_value=0)
    )
    invalid_match = match_counts.ne(1)
    if invalid_match.any():
        raise ValueError(
            "Every candidate must map to exactly one manifest row; "
            f"{int(invalid_match.sum())} candidate rows do not."
        )

    resolved = merged.loc[merged["_merge"].eq("both")].copy()
    label_disagreement = resolved["candidate_label"].ne(resolved["manifest_label"])
    if label_disagreement.any():
        raise ValueError(
            "Candidate and manifest labels disagree for "
            f"{int(label_disagreement.sum())} rows."
        )

    for audio_path in resolved["audio_path"]:
        if not Path(audio_path).is_file():
            raise FileNotFoundError(f"Resolved WAV file not found: {audio_path}")

    resolved["disease_label"] = resolved["candidate_label"]
    resolved["cough_type"] = cough_type
    return resolved[
        [
            "participant_id",
            "filename",
            "audio_path",
            "disease_label",
            "cough_type",
            "sound_prediction_score",
        ]
    ].reset_index(drop=True)


def peak_normalize(audio: np.ndarray) -> np.ndarray:
    """Normalize audio amplitude by its finite absolute peak."""
    if audio is None or audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak <= 0.0 or not np.isfinite(peak):
        return audio
    return audio / (peak + EPS)


def analyze_audio_event(audio_path: PathLike) -> AudioAnalysis:
    """Load one cough event and calculate plotting and selection features."""
    path = Path(audio_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="PySoundFile failed.*",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="librosa.core.audio.__audioread_load.*",
            category=FutureWarning,
        )
        for module_name in ["aifc", "audioop", "sunau"]:
            warnings.filterwarnings(
                "ignore",
                message=rf"'{module_name}' is deprecated.*",
                category=DeprecationWarning,
            )
        audio, _ = librosa.load(path, sr=TARGET_SR, mono=True)
    audio = np.asarray(audio, dtype=np.float32)
    duration_seconds = len(audio) / TARGET_SR
    notes = []

    if audio.size == 0:
        notes.append("empty audio")
    if audio.size > 0 and not np.isfinite(audio).all():
        notes.append("non-finite audio")

    finite_audio = np.nan_to_num(audio, copy=True)
    peak_amplitude = (
        float(np.max(np.abs(finite_audio))) if finite_audio.size > 0 else 0.0
    )
    clipping_fraction = (
        float(np.mean(np.abs(finite_audio) >= CLIPPING_AMPLITUDE))
        if finite_audio.size > 0
        else 0.0
    )
    if finite_audio.size > 0 and peak_amplitude <= NEAR_SILENT_PEAK:
        notes.append("near-silent audio")
    if clipping_fraction >= SEVERE_CLIPPING_FRACTION:
        notes.append("severe clipping")

    waveform = peak_normalize(finite_audio)
    if finite_audio.size > 0:
        mfcc = librosa.feature.mfcc(
            y=finite_audio,
            sr=TARGET_SR,
            n_mfcc=N_MFCC,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
        )
        mel_power = librosa.feature.melspectrogram(
            y=finite_audio,
            sr=TARGET_SR,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            fmin=0.0,
            fmax=TARGET_SR / 2,
            power=2.0,
        )
        mel_db = librosa.power_to_db(mel_power, ref=1.0)
        selection_vector = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    else:
        mfcc = np.empty((N_MFCC, 0), dtype=np.float32)
        mel_db = np.empty((N_MELS, 0), dtype=np.float32)
        selection_vector = np.zeros(2 * N_MFCC, dtype=np.float32)

    return AudioAnalysis(
        audio_path=str(path),
        waveform=waveform,
        duration_seconds=duration_seconds,
        mfcc=mfcc,
        mel_db=mel_db,
        selection_vector=selection_vector,
        peak_amplitude=peak_amplitude,
        clipping_fraction=clipping_fraction,
        read_audio_status="ok",
        eligible=not notes,
        notes="; ".join(notes),
    )


def _finite_minmax(values: pd.Series) -> pd.Series:
    """Scale finite values to zero through one and leave invalid values missing."""
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    finite = np.isfinite(numeric)
    scaled = pd.Series(np.nan, index=values.index, dtype=float)
    if not finite.any():
        return scaled

    finite_values = numeric.loc[finite]
    minimum = float(finite_values.min())
    maximum = float(finite_values.max())
    if maximum == minimum:
        scaled.loc[finite] = 0.0
    else:
        scaled.loc[finite] = (finite_values - minimum) / (maximum - minimum)
    return scaled


def robust_deviation_penalty(values: pd.Series) -> pd.Series:
    """Penalize values far from their median using a robust within-group scale."""
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    finite = np.isfinite(numeric)
    penalty = pd.Series(np.nan, index=values.index, dtype=float)
    if not finite.any():
        return penalty

    finite_values = numeric.loc[finite]
    median = float(finite_values.median())
    deviation = (finite_values - median).abs()
    median_absolute_deviation = float(deviation.median())
    if median_absolute_deviation > 0.0:
        deviation = deviation / median_absolute_deviation
    penalty.loc[finite] = _finite_minmax(deviation)
    return penalty


def low_value_penalty(values: pd.Series) -> pd.Series:
    """Penalize low finite values within a group."""
    scaled = _finite_minmax(values)
    return 1.0 - scaled


def rank_candidate_group(
    group: pd.DataFrame,
    *,
    center_method: str = "median",
) -> pd.DataFrame:
    """Rank eligible candidate events using group-local MFCC medoid scores."""
    if center_method not in {"median", "mean"}:
        raise ValueError(f"Unsupported center_method: {center_method}")
    required_columns = ["analysis", "sound_prediction_score"]
    _require_columns(group, required_columns, table_name="Candidate group")

    ranked = group.copy().reset_index(drop=True)
    ranked["read_audio_status"] = ranked["analysis"].map(
        lambda analysis: analysis.read_audio_status
    )
    ranked["notes"] = ranked["analysis"].map(lambda analysis: analysis.notes)
    ranked["eligible"] = ranked["analysis"].map(lambda analysis: analysis.eligible)
    ranked["duration_seconds"] = ranked["analysis"].map(
        lambda analysis: analysis.duration_seconds
    )
    ranked["distance_to_center"] = np.nan
    ranked["distance_penalty"] = np.nan
    ranked["duration_penalty"] = np.nan
    ranked["quality_penalty"] = np.nan
    ranked["snr_penalty"] = np.nan
    ranked["final_score"] = np.nan
    ranked["rank_in_group"] = pd.Series(pd.NA, index=ranked.index, dtype="Int64")

    eligible_index = ranked.index[ranked["eligible"]]
    if eligible_index.empty:
        return ranked

    vectors = [
        np.asarray(analysis.selection_vector, dtype=float)
        for analysis in ranked.loc[eligible_index, "analysis"]
    ]
    vector_lengths = {vector.shape for vector in vectors}
    if len(vector_lengths) != 1 or any(vector.ndim != 1 for vector in vectors):
        raise ValueError("Eligible selection vectors must have one consistent shape")
    matrix = np.vstack(vectors)
    if not np.isfinite(matrix).all():
        raise ValueError("Eligible selection vectors must contain only finite values")

    standardized = StandardScaler().fit_transform(matrix)
    if center_method == "median":
        center = np.median(standardized, axis=0)
    else:
        center = np.mean(standardized, axis=0)
    distances = np.linalg.norm(standardized - center, axis=1)
    ranked.loc[eligible_index, "distance_to_center"] = distances

    eligible_distance = ranked.loc[eligible_index, "distance_to_center"]
    ranked.loc[eligible_index, "distance_penalty"] = _finite_minmax(
        eligible_distance
    )
    ranked.loc[eligible_index, "duration_penalty"] = robust_deviation_penalty(
        ranked.loc[eligible_index, "duration_seconds"]
    )
    ranked.loc[eligible_index, "quality_penalty"] = low_value_penalty(
        ranked.loc[eligible_index, "sound_prediction_score"]
    )
    if "snr" in ranked.columns:
        ranked.loc[eligible_index, "snr_penalty"] = low_value_penalty(
            ranked.loc[eligible_index, "snr"]
        )
    else:
        ranked.loc[eligible_index, "snr_penalty"] = 0.0

    score_columns = [
        "distance_penalty",
        "duration_penalty",
        "quality_penalty",
        "snr_penalty",
    ]
    ranked.loc[eligible_index, "final_score"] = ranked.loc[
        eligible_index, score_columns
    ].sum(axis=1)
    ranks = ranked.loc[eligible_index, "final_score"].rank(
        method="first",
        ascending=True,
    )
    ranked.loc[eligible_index, "rank_in_group"] = ranks.astype("Int64")
    return ranked


def _failed_audio_analysis(audio_path: PathLike, error: Exception) -> AudioAnalysis:
    """Represent one unreadable event without aborting the batch."""
    return AudioAnalysis(
        audio_path=str(audio_path),
        waveform=np.empty(0, dtype=np.float32),
        duration_seconds=0.0,
        mfcc=np.empty((N_MFCC, 0), dtype=np.float32),
        mel_db=np.empty((N_MELS, 0), dtype=np.float32),
        selection_vector=np.zeros(2 * N_MFCC, dtype=np.float32),
        peak_amplitude=0.0,
        clipping_fraction=0.0,
        read_audio_status="failed",
        eligible=False,
        notes=f"{type(error).__name__}: {error}",
    )


def analyze_and_rank_candidates(
    candidates: pd.DataFrame,
    *,
    center_method: str = "median",
) -> pd.DataFrame:
    """Analyze candidate WAV files and rank each cough-type and label group."""
    required_columns = [
        "audio_path",
        "cough_type",
        "disease_label",
        "sound_prediction_score",
    ]
    _require_columns(candidates, required_columns, table_name="Resolved candidates")

    analyzed = candidates.copy()
    analyses = []
    for audio_path in analyzed["audio_path"]:
        try:
            analyses.append(analyze_audio_event(audio_path))
        except Exception as error:
            analyses.append(_failed_audio_analysis(audio_path, error))
    analyzed["analysis"] = analyses

    ranked_groups = [
        rank_candidate_group(group, center_method=center_method)
        for _, group in analyzed.groupby(
            ["cough_type", "disease_label"],
            sort=False,
            dropna=False,
        )
    ]
    if not ranked_groups:
        return analyzed
    return pd.concat(ranked_groups, ignore_index=True)


def select_group_representatives(ranking: pd.DataFrame) -> pd.DataFrame:
    """Select the rank-one eligible event from each independently ranked group."""
    required_columns = [
        "cough_type",
        "disease_label",
        "eligible",
        "rank_in_group",
    ]
    _require_columns(ranking, required_columns, table_name="Candidate ranking")
    selected = ranking.loc[
        ranking["eligible"] & ranking["rank_in_group"].eq(1)
    ].copy()
    return selected.sort_values(
        ["cough_type", "disease_label"],
        kind="stable",
    ).reset_index(drop=True)


def _best_row_per_participant(group: pd.DataFrame) -> pd.DataFrame:
    """Keep each participant's lowest-scoring eligible event."""
    return (
        group.sort_values(
            ["final_score", "participant_id", "filename"],
            kind="stable",
        )
        .drop_duplicates("participant_id", keep="first")
        .reset_index(drop=True)
    )


def select_figure_2x2_samples(ranking: pd.DataFrame) -> pd.DataFrame:
    """Select active and passive rows for each label, preferring paired participants."""
    required_columns = [
        "participant_id",
        "filename",
        "cough_type",
        "disease_label",
        "eligible",
        "final_score",
        "rank_in_group",
    ]
    _require_columns(ranking, required_columns, table_name="Candidate ranking")
    eligible = ranking.loc[ranking["eligible"]].copy()

    selected_groups = []
    for disease_label in sorted(eligible["disease_label"].unique()):
        label_rows = eligible.loc[eligible["disease_label"].eq(disease_label)]
        active = _best_row_per_participant(
            label_rows.loc[label_rows["cough_type"].eq("active")]
        )
        passive = _best_row_per_participant(
            label_rows.loc[label_rows["cough_type"].eq("passive")]
        )
        if active.empty or passive.empty:
            raise ValueError(
                f"Disease label {disease_label!r} requires eligible active and passive rows"
            )

        shared = active[["participant_id", "final_score"]].merge(
            passive[["participant_id", "final_score"]],
            on="participant_id",
            how="inner",
            suffixes=("_active", "_passive"),
        )
        if shared.empty:
            chosen = pd.concat(
                [
                    active.sort_values("rank_in_group", kind="stable").head(1),
                    passive.sort_values("rank_in_group", kind="stable").head(1),
                ]
            )
            chosen["same_participant_active_passive"] = False
        else:
            shared["paired_final_score"] = (
                shared["final_score_active"] + shared["final_score_passive"]
            )
            participant_id = shared.sort_values(
                ["paired_final_score", "participant_id"],
                kind="stable",
            ).iloc[0]["participant_id"]
            chosen = pd.concat(
                [
                    active.loc[active["participant_id"].eq(participant_id)],
                    passive.loc[passive["participant_id"].eq(participant_id)],
                ]
            )
            chosen["same_participant_active_passive"] = True
        selected_groups.append(chosen)

    if not selected_groups:
        return eligible.assign(
            same_participant_active_passive=pd.Series(dtype=bool)
        )
    selected = pd.concat(selected_groups, ignore_index=True)
    selected["_cough_type_order"] = selected["cough_type"].map(
        {"active": 0, "passive": 1}
    )
    return (
        selected.sort_values(
            ["disease_label", "_cough_type_order"],
            kind="stable",
        )
        .drop(columns="_cough_type_order")
        .reset_index(drop=True)
    )


def _shared_waveform_limits(samples: pd.DataFrame) -> tuple[float, float]:
    peak = max(
        float(np.max(np.abs(analysis.waveform)))
        for analysis in samples["analysis"]
    )
    limit = max(peak, 1e-3) * 1.05
    return -limit, limit


def _display_mfcc(analysis: AudioAnalysis) -> np.ndarray:
    """Return MFCC C1 through C12 for visualization, excluding energy-dominated C0."""
    return analysis.mfcc[DISPLAY_MFCC_START:]


def _shared_mfcc_limits(samples: pd.DataFrame) -> tuple[float, float]:
    values = np.concatenate(
        [
            np.asarray(_display_mfcc(analysis), dtype=float).ravel()
            for analysis in samples["analysis"]
        ]
    )
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return -1.0, 1.0
    limit = float(np.max(np.abs(finite_values)))
    if limit == 0.0:
        limit = 1.0
    return -limit, limit


def _robust_limits(values: np.ndarray, percentile: float = 2.0) -> tuple[float, float]:
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return -1.0, 1.0
    lower = float(np.percentile(finite_values, percentile))
    upper = float(np.percentile(finite_values, 100.0 - percentile))
    if not np.isfinite(lower) or not np.isfinite(upper) or lower == upper:
        midpoint = float(np.nanmedian(finite_values))
        return midpoint - 1.0, midpoint + 1.0
    return lower, upper


def _mfcc_coefficient_scale_table(samples: pd.DataFrame) -> pd.DataFrame:
    records = []
    for coefficient_index in range(DISPLAY_N_MFCC):
        values = np.concatenate(
            [
                _display_mfcc(analysis)[coefficient_index].ravel()
                for analysis in samples["analysis"]
            ]
        )
        lower, upper = _robust_limits(values)
        records.append(
            {
                "feature": f"MFCC_C{coefficient_index + 1}",
                "scale_group": "same coefficient across four audio samples",
                "lower_percentile": 2.0,
                "upper_percentile": 98.0,
                "vmin": lower,
                "vmax": upper,
            }
        )
    return pd.DataFrame.from_records(records)


def _scale_mfcc_by_coefficient(
    mfcc_display: np.ndarray,
    coefficient_limits: pd.DataFrame,
) -> np.ndarray:
    scaled = np.zeros_like(mfcc_display, dtype=float)
    for coefficient_index in range(DISPLAY_N_MFCC):
        row = coefficient_limits.iloc[coefficient_index]
        lower = float(row["vmin"])
        upper = float(row["vmax"])
        values = (mfcc_display[coefficient_index] - lower) / (upper - lower)
        scaled[coefficient_index] = np.clip(values * 2.0 - 1.0, -1.0, 1.0)
    return scaled


def _mel_limits(samples: pd.DataFrame) -> tuple[float, float]:
    values = np.concatenate(
        [
            np.asarray(analysis.mel_db, dtype=float).ravel()
            for analysis in samples["analysis"]
        ]
    )
    return _robust_limits(values)


def _figure_4audio_scale_table(samples: pd.DataFrame) -> pd.DataFrame:
    mel_min, mel_max = _mel_limits(samples)
    return pd.concat(
        [
            _mfcc_coefficient_scale_table(samples),
            pd.DataFrame.from_records(
                [
                    {
                        "feature": "mel_spectrogram_db",
                        "scale_group": "all four audio samples",
                        "lower_percentile": 2.0,
                        "upper_percentile": 98.0,
                        "vmin": mel_min,
                        "vmax": mel_max,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )


def _display_cough_type(cough_type: object) -> str:
    return {"active": "solicited", "passive": "longitudinal"}.get(
        str(cough_type),
        str(cough_type),
    )


def _sample_title(row: pd.Series) -> str:
    label = "TB" if row["disease_label"] == 1 else "non-TB"
    cough_type = _display_cough_type(row["cough_type"]).capitalize()
    return f"{label}, {cough_type} cough"


def _compact_sample_label(row: pd.Series) -> str:
    label = "TB" if row["disease_label"] == 1 else "non-TB"
    return f"{label} {_display_cough_type(row['cough_type'])}"


def _panel_title(index: int, row: pd.Series, panel_name: str) -> str:
    letter = chr(ord("a") + index)
    return f"({letter}) {_compact_sample_label(row)} {panel_name}"


def _frame_time_extent(frame_count: int) -> tuple[float, float]:
    if frame_count <= 1:
        return 0.0, HOP_LENGTH / TARGET_SR
    return 0.0, float((frame_count - 1) * HOP_LENGTH / TARGET_SR)


def _plot_samples(samples: pd.DataFrame, *, title: str) -> plt.Figure:
    """Plot aligned waveform and MFCC panels for selected samples."""
    if samples.empty:
        raise ValueError("Cannot plot an empty sample table")
    if "analysis" not in samples.columns:
        raise ValueError("Selected samples are missing analysis objects")

    waveform_limits = _shared_waveform_limits(samples)
    mfcc_limits = _shared_mfcc_limits(samples)
    figure, axes = plt.subplots(
        len(samples),
        2,
        figsize=(10.0, 2.8 * len(samples)),
        squeeze=False,
        constrained_layout=True,
    )
    for row_index, (_, row) in enumerate(samples.iterrows()):
        analysis = row["analysis"]
        time_seconds = np.arange(len(analysis.waveform)) / TARGET_SR
        waveform_axis = axes[row_index, 0]
        waveform_axis.plot(
            time_seconds,
            analysis.waveform,
            color="#333333",
            linewidth=0.8,
        )
        waveform_axis.set_ylim(waveform_limits)
        waveform_axis.set_ylabel("Amplitude")
        waveform_axis.set_title(_sample_title(row))
        waveform_axis.set_xlabel("Time (s)")

        mfcc_axis = axes[row_index, 1]
        display_mfcc = _display_mfcc(analysis)
        mfcc_time = np.arange(display_mfcc.shape[1]) * HOP_LENGTH / TARGET_SR
        extent = [
            0.0,
            float(mfcc_time[-1]) if len(mfcc_time) > 1 else HOP_LENGTH / TARGET_SR,
            0.5,
            DISPLAY_N_MFCC + 0.5,
        ]
        mfcc_axis.imshow(
            display_mfcc,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap="RdBu_r",
            extent=extent,
            vmin=mfcc_limits[0],
            vmax=mfcc_limits[1],
        )
        mfcc_axis.set_yticks(range(1, DISPLAY_N_MFCC + 1))
        mfcc_axis.set_ylabel("MFCC C1-C12")
        mfcc_axis.set_xlabel("Time (s)")

    figure.suptitle(title)
    return figure


def plot_tb_vs_nontb_figure(samples: pd.DataFrame, *, cough_type: str) -> plt.Figure:
    """Plot TB and non-TB representative samples for one cough type."""
    selected = samples.loc[samples["cough_type"].eq(cough_type)].sort_values(
        "disease_label",
        kind="stable",
    )
    return _plot_samples(
        selected,
        title=(
            f"Representative {_display_cough_type(cough_type)} cough "
            "waveform and MFCC"
        ),
    )


def plot_four_audio_waveform_mfcc_mel_figure(samples: pd.DataFrame) -> plt.Figure:
    """Plot waveform, coefficient-scaled MFCC, and mel panels for four samples."""
    selected = samples.copy()
    selected["_cough_type_order"] = selected["cough_type"].map(
        {"active": 0, "passive": 1}
    )
    selected = selected.sort_values(
        ["disease_label", "_cough_type_order"],
        kind="stable",
    ).drop(columns="_cough_type_order")
    if len(selected) != 4:
        raise ValueError(
            "Expected 4 selected samples for the combined figure, "
            f"got {len(selected)}"
        )

    waveform_limits = _shared_waveform_limits(selected)
    coefficient_limits = _mfcc_coefficient_scale_table(selected)
    mel_limits = _mel_limits(selected)
    figure, axes = plt.subplots(
        len(selected),
        3,
        figsize=(8.2, 7.4),
        squeeze=False,
        constrained_layout=True,
    )
    panel_index = 0
    for row_index, (_, row) in enumerate(selected.iterrows()):
        analysis = row["analysis"]
        time_seconds = np.arange(len(analysis.waveform)) / TARGET_SR

        waveform_axis = axes[row_index, 0]
        waveform_axis.plot(
            time_seconds,
            analysis.waveform,
            color="#2f80c0",
            linewidth=0.65,
        )
        waveform_axis.set_ylim(waveform_limits)
        waveform_axis.set_ylabel("Amplitude")
        waveform_axis.set_xlabel("Time (s)")
        waveform_axis.set_title(
            _panel_title(panel_index, row, "Waveform"),
            loc="left",
            fontsize=7,
            pad=3,
        )
        panel_index += 1

        mfcc_axis = axes[row_index, 1]
        display_mfcc = _display_mfcc(analysis)
        scaled_mfcc = _scale_mfcc_by_coefficient(display_mfcc, coefficient_limits)
        mfcc_start, mfcc_end = _frame_time_extent(scaled_mfcc.shape[1])
        mfcc_axis.imshow(
            scaled_mfcc,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap="RdYlBu_r",
            extent=[mfcc_start, mfcc_end, 0.5, DISPLAY_N_MFCC + 0.5],
            vmin=-1.0,
            vmax=1.0,
        )
        mfcc_axis.set_yticks(range(1, DISPLAY_N_MFCC + 1))
        mfcc_axis.set_ylabel("MFCC")
        mfcc_axis.set_xlabel("Time (s)")
        mfcc_axis.set_title(
            _panel_title(panel_index, row, "MFCCs"),
            loc="left",
            fontsize=7,
            pad=3,
        )
        panel_index += 1

        mel_axis = axes[row_index, 2]
        mel_start, mel_end = _frame_time_extent(analysis.mel_db.shape[1])
        mel_axis.imshow(
            analysis.mel_db,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap="viridis",
            extent=[mel_start, mel_end, 0.0, TARGET_SR / 2000],
            vmin=mel_limits[0],
            vmax=mel_limits[1],
        )
        mel_axis.set_ylabel("Freq. (kHz)")
        mel_axis.set_xlabel("Time (s)")
        mel_axis.set_title(
            _panel_title(panel_index, row, "Mel-spectrogram"),
            loc="left",
            fontsize=7,
            pad=3,
        )
        panel_index += 1
    return figure


def save_figure_formats(
    figure: plt.Figure,
    output_dir: PathLike,
    stem: str,
) -> dict[str, Path]:
    """Save one figure as PNG, PDF, and SVG."""
    output_directory = Path(output_dir)
    outputs = {}
    for suffix in FIGURE_SUFFIXES:
        output_path = output_directory / f"{stem}{suffix}"
        save_kwargs = {"dpi": 300} if suffix == ".png" else {}
        figure.savefig(output_path, **save_kwargs)
        outputs[output_path.name] = output_path
    plt.close(figure)
    return outputs


def _output_paths(output_dir: Path) -> dict[str, Path]:
    names = [
        *TABLE_OUTPUT_NAMES,
        SCALE_OUTPUT_NAME,
        LOG_OUTPUT_NAME,
        *[
            f"{stem}{suffix}"
            for stem in FIGURE_STEMS
            for suffix in FIGURE_SUFFIXES
        ],
    ]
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


def _table_for_csv(table: pd.DataFrame) -> pd.DataFrame:
    export = table.drop(columns=["analysis"], errors="ignore").copy()
    export["same_participant_active_passive"] = export.get(
        "same_participant_active_passive",
        False,
    )
    return export


def write_representative_outputs(
    ranking: pd.DataFrame,
    output_dir: PathLike,
    *,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Write audit tables, logs, and manuscript figure formats."""
    output_directory = Path(output_dir).expanduser()
    outputs = _output_paths(output_directory)
    _ensure_outputs_available(outputs.values(), overwrite=overwrite)
    output_directory.mkdir(parents=True, exist_ok=True)

    representatives = select_group_representatives(ranking)
    paired = select_figure_2x2_samples(ranking)
    _table_for_csv(representatives).to_csv(
        outputs["selected_representative_samples.csv"],
        index=False,
    )
    _table_for_csv(paired).to_csv(
        outputs["selected_figure_2x2_samples.csv"],
        index=False,
    )
    _table_for_csv(ranking).to_csv(
        outputs["all_candidate_ranking.csv"],
        index=False,
    )
    scale_table = _figure_4audio_scale_table(paired)
    scale_table.to_csv(outputs[SCALE_OUTPUT_NAME], index=False)

    figure_outputs = {}
    figure_outputs.update(
        save_figure_formats(
            plot_tb_vs_nontb_figure(representatives, cough_type="active"),
            output_directory,
            FIGURE_STEMS[0],
        )
    )
    figure_outputs.update(
        save_figure_formats(
            plot_tb_vs_nontb_figure(representatives, cough_type="passive"),
            output_directory,
            FIGURE_STEMS[1],
        )
    )
    figure_outputs.update(
        save_figure_formats(
            plot_four_audio_waveform_mfcc_mel_figure(paired),
            output_directory,
            FIGURE_STEMS[2],
        )
    )

    eligible_count = int(ranking["eligible"].sum())
    failed_count = int((~ranking["eligible"]).sum())
    outputs[LOG_OUTPUT_NAME].write_text(
        "\n".join(
            [
                f"candidate_rows = {len(ranking)}",
                f"eligible_rows = {eligible_count}",
                f"failed_rows = {failed_count}",
                "snr_penalty = 0 because SNR metadata are absent",
                "C0 excluded from visualization because it is dominated by signal energy.",
                "TB/non-TB figures use shared waveform amplitude and MFCC color scales within each figure.",
                (
                    "Four-audio MFCC scale = same coefficient across four audio "
                    "samples; mel scale = all four audio samples."
                ),
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {
        **{name: outputs[name] for name in TABLE_OUTPUT_NAMES},
        SCALE_OUTPUT_NAME: outputs[SCALE_OUTPUT_NAME],
        LOG_OUTPUT_NAME: outputs[LOG_OUTPUT_NAME],
        **figure_outputs,
    }


def run_representative_figure_workflow(
    active_input: PathLike,
    passive_input: PathLike,
    active_realpath_manifest: PathLike,
    passive_realpath_manifest: PathLike,
    output_dir: PathLike,
    *,
    center_method: str = "median",
    overwrite: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Path]]:
    """Run metadata resolution, batch ranking, selection, and figure writing."""
    active_candidates = read_table(active_input)
    passive_candidates = read_table(passive_input)
    active = resolve_candidate_paths(
        active_candidates,
        read_table(active_realpath_manifest),
        cough_type="active",
    )
    passive = resolve_candidate_paths(
        passive_candidates,
        read_table(passive_realpath_manifest),
        cough_type="passive",
    )
    ranking = analyze_and_rank_candidates(
        pd.concat([active, passive], ignore_index=True),
        center_method=center_method,
    )
    representatives = select_group_representatives(ranking)
    paired = select_figure_2x2_samples(ranking)
    outputs = write_representative_outputs(
        ranking,
        output_dir,
        overwrite=overwrite,
    )
    return ranking, representatives, paired, outputs
