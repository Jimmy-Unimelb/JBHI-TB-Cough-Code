from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset

from cough_denoising.src.audio_utils import (
    load_audio_mono,
    match_length,
    mix_at_snr,
    save_audio,
    stft_mag_phase,
)
from cough_denoising.src.textgrid_utils import parse_cough_events, parse_nonempty_notes


EVENT_COLUMNS = [
    "sample_id",
    "source_wav",
    "source_textgrid",
    "source_stem",
    "cough_start",
    "cough_end",
    "duration_sec",
    "split",
]

SKIP_COLUMNS = ["source_wav", "source_textgrid", "source_stem", "reason", "detail"]

TEST_MANIFEST_COLUMNS = [
    "sample_id",
    "source_wav",
    "source_textgrid",
    "cough_start",
    "cough_end",
    "noise_path",
    "noise_start_sample",
    "noise_end_sample",
    "snr_db",
    "reference_cough_path",
    "scaled_noise_path",
    "noisy_test_path",
    "duration_sec",
]

WAV_SAVE_PEAK_LIMIT = 0.99


@dataclass(frozen=True)
class NoiseSelection:
    noise_path: Path
    start_sample: int
    end_sample: int
    waveform: torch.Tensor


class _BaseDenoisingDataset(Dataset):
    def __init__(
        self,
        events: pd.DataFrame,
        noise_dir: Path,
        sample_rate: int,
        snr_levels: Sequence[float],
        seed: int,
        n_fft: int,
        win_length: int,
        hop_length: int,
        center: bool,
        mode: str,
    ) -> None:
        if mode not in {"train", "val"}:
            raise ValueError(f"mode must be 'train' or 'val', got: {mode}")
        if events.empty:
            raise ValueError("events must contain at least one cough event")
        missing_columns = [column for column in EVENT_COLUMNS[:-1] if column not in events.columns]
        if missing_columns:
            raise ValueError(f"events missing required columns: {', '.join(missing_columns)}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got: {sample_rate}")
        if not snr_levels:
            raise ValueError("snr_levels must contain at least one SNR value")

        self.events = events.reset_index(drop=True).copy()
        self.noise_files = list_noise_files(noise_dir)
        self.sample_rate = int(sample_rate)
        self.snr_levels = [float(value) for value in snr_levels]
        self.seed = int(seed)
        self.n_fft = int(n_fft)
        self.win_length = int(win_length)
        self.hop_length = int(hop_length)
        self.center = bool(center)
        self.mode = mode
        self._magnitude_cache: dict[int, tuple[torch.Tensor, torch.Tensor, float]] = {}

    def _event_num_samples(self, event_index: int) -> int:
        row = self.events.iloc[int(event_index)]
        start_sample = int(round(float(row["cough_start"]) * self.sample_rate))
        end_sample = int(round(float(row["cough_end"]) * self.sample_rate))
        if end_sample <= start_sample:
            raise ValueError(
                f"Cough event {row['sample_id']} is empty after sample conversion: "
                f"{start_sample}:{end_sample}"
            )
        return end_sample - start_sample

    def _event_frame_count(self, event_index: int) -> int:
        num_samples = self._event_num_samples(event_index)
        if self.center:
            return int(num_samples // self.hop_length) + 1
        if num_samples < self.n_fft:
            return 0
        return int((num_samples - self.n_fft) // self.hop_length) + 1

    def _reference_waveform(self, event_index: int) -> torch.Tensor:
        row = self.events.iloc[int(event_index)]
        source_wav = Path(str(row["source_wav"]))
        audio = load_audio_mono(source_wav, self.sample_rate)
        start_sample = int(round(float(row["cough_start"]) * self.sample_rate))
        end_sample = int(round(float(row["cough_end"]) * self.sample_rate))
        if end_sample <= start_sample:
            raise ValueError(
                f"Cough event {row['sample_id']} is empty after sample conversion: "
                f"{start_sample}:{end_sample}"
            )
        if start_sample < 0 or end_sample > audio.numel():
            raise ValueError(
                f"Cough event {row['sample_id']} sample range {start_sample}:{end_sample} "
                f"is outside source audio length {audio.numel()}"
            )
        return audio[start_sample:end_sample].contiguous()

    def _mixed_magnitudes(
        self,
        event_index: int,
        item_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        if int(event_index) in self._magnitude_cache:
            return self._magnitude_cache[int(event_index)]
        row = self.events.iloc[int(event_index)]
        sample_id = str(row["sample_id"])
        item_key = f"{self.mode}:{sample_id}"
        reference = self._reference_waveform(event_index)
        noise_selection = select_noise_segment(
            item_key,
            self.noise_files,
            reference.numel(),
            self.seed,
            self.sample_rate,
        )
        snr_db = self._snr_for_key(item_key)
        noisy, _ = mix_at_snr(reference, noise_selection.waveform, snr_db)
        clean_mag, _ = stft_mag_phase(
            reference,
            self.n_fft,
            self.win_length,
            self.hop_length,
            self.center,
        )
        noisy_mag, _ = stft_mag_phase(
            noisy,
            self.n_fft,
            self.win_length,
            self.hop_length,
            self.center,
        )
        cached = (clean_mag, noisy_mag, snr_db)
        self._magnitude_cache[int(event_index)] = cached
        return cached

    def _snr_for_key(self, item_key: str) -> float:
        index = _stable_uint64(f"snr:{self.seed}:{item_key}") % len(self.snr_levels)
        return self.snr_levels[int(index)]


class FNNDenoisingDataset(_BaseDenoisingDataset):
    def __init__(
        self,
        events: pd.DataFrame,
        noise_dir: Path,
        sample_rate: int,
        snr_levels: Sequence[float],
        seed: int,
        n_fft: int,
        win_length: int,
        hop_length: int,
        center: bool,
        context_frames: int = 8,
        mode: str = "train",
    ) -> None:
        super().__init__(
            events=events,
            noise_dir=noise_dir,
            sample_rate=sample_rate,
            snr_levels=snr_levels,
            seed=seed,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            center=center,
            mode=mode,
        )
        if context_frames <= 0:
            raise ValueError(f"context_frames must be positive, got: {context_frames}")
        self.context_frames = int(context_frames)
        self._items = self._build_items()
        if not self._items:
            raise ValueError("FNNDenoisingDataset has no valid frame windows")

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, object]:
        event_index, frame_index = self._items[int(index)]
        clean_mag, noisy_mag, snr_db = self._mixed_magnitudes(event_index, int(index))
        clean_mag = _pad_frames(clean_mag, frame_index + 1)
        noisy_mag = _pad_frames(noisy_mag, frame_index + 1)
        start_frame = frame_index - self.context_frames + 1
        context = noisy_mag[:, start_frame : frame_index + 1]
        row = self.events.iloc[int(event_index)]
        return {
            "model_input": context.contiguous().reshape(-1).to(torch.float32),
            "target": clean_mag[:, frame_index].contiguous().to(torch.float32),
            "sample_id": str(row["sample_id"]),
            "frame_index": int(frame_index),
            "snr_db": float(snr_db),
        }

    def _build_items(self) -> list[tuple[int, int]]:
        items = []
        for event_index in range(len(self.events)):
            frame_count = max(self._event_frame_count(event_index), self.context_frames)
            for frame_index in range(self.context_frames - 1, frame_count):
                items.append((event_index, frame_index))
        return items


class UNetDenoisingDataset(_BaseDenoisingDataset):
    def __init__(
        self,
        events: pd.DataFrame,
        noise_dir: Path,
        sample_rate: int,
        snr_levels: Sequence[float],
        seed: int,
        n_fft: int,
        win_length: int,
        hop_length: int,
        center: bool,
        patch_frames: int = 128,
        patch_stride: int = 64,
        mode: str = "train",
    ) -> None:
        super().__init__(
            events=events,
            noise_dir=noise_dir,
            sample_rate=sample_rate,
            snr_levels=snr_levels,
            seed=seed,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            center=center,
            mode=mode,
        )
        if patch_frames <= 0:
            raise ValueError(f"patch_frames must be positive, got: {patch_frames}")
        if patch_stride <= 0:
            raise ValueError(f"patch_stride must be positive, got: {patch_stride}")
        self.patch_frames = int(patch_frames)
        self.patch_stride = int(patch_stride)
        self._items = self._build_items()
        if not self._items:
            raise ValueError("UNetDenoisingDataset has no valid spectrogram patches")

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, object]:
        event_index, patch_start_frame = self._items[int(index)]
        clean_mag, noisy_mag, snr_db = self._mixed_magnitudes(event_index, int(index))
        patch_end_frame = patch_start_frame + self.patch_frames
        clean_mag = _pad_frames(clean_mag, patch_end_frame)
        noisy_mag = _pad_frames(noisy_mag, patch_end_frame)
        clean_patch = clean_mag[:, patch_start_frame:patch_end_frame].unsqueeze(0)
        noisy_patch = noisy_mag[:, patch_start_frame:patch_end_frame].unsqueeze(0)
        row = self.events.iloc[int(event_index)]
        return {
            "model_input": torch.log1p(noisy_patch).contiguous().to(torch.float32),
            "noisy_mag": noisy_patch.contiguous().to(torch.float32),
            "target": clean_patch.contiguous().to(torch.float32),
            "sample_id": str(row["sample_id"]),
            "patch_start_frame": int(patch_start_frame),
            "snr_db": float(snr_db),
        }

    def _build_items(self) -> list[tuple[int, int]]:
        items = []
        for event_index in range(len(self.events)):
            frame_count = max(self._event_frame_count(event_index), self.patch_frames)
            last_start = frame_count - self.patch_frames
            starts = list(range(0, last_start + 1, self.patch_stride))
            if starts[-1] != last_start:
                starts.append(last_start)
            items.extend((event_index, start) for start in starts)
        return items


def discover_paired_files(wav_dir: Path, textgrid_dir: Path) -> list[tuple[Path, Path]]:
    wav_by_stem = _files_by_stem(Path(wav_dir), ".wav")
    textgrid_by_stem = _files_by_stem(Path(textgrid_dir), ".TextGrid")
    paired_stems = sorted(set(wav_by_stem) & set(textgrid_by_stem))
    return [(wav_by_stem[stem], textgrid_by_stem[stem]) for stem in paired_stems]


def build_event_manifest(
    wav_dir: Path,
    textgrid_dir: Path,
    cough_labels: Sequence[str],
    sample_rate: int,
    debug_first_n: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if debug_first_n is not None and debug_first_n < 0:
        raise ValueError(f"debug_first_n must be non-negative, got: {debug_first_n}")

    wav_dir = Path(wav_dir)
    textgrid_dir = Path(textgrid_dir)
    wav_by_stem = _files_by_stem(wav_dir, ".wav")
    textgrid_by_stem = _files_by_stem(textgrid_dir, ".TextGrid")

    events = []
    skips = []
    for stem in sorted(set(wav_by_stem) - set(textgrid_by_stem)):
        skips.append(_skip_row(wav_by_stem[stem], None, stem, "unpaired_wav", "missing TextGrid"))
    for stem in sorted(set(textgrid_by_stem) - set(wav_by_stem)):
        skips.append(
            _skip_row(None, textgrid_by_stem[stem], stem, "unpaired_textgrid", "missing wav")
        )

    paired_stems = sorted(set(wav_by_stem) & set(textgrid_by_stem))
    if debug_first_n is not None:
        paired_stems = paired_stems[:debug_first_n]

    for stem in paired_stems:
        wav_path = wav_by_stem[stem]
        textgrid_path = textgrid_by_stem[stem]

        try:
            notes = parse_nonempty_notes(textgrid_path)
        except Exception as exc:
            skips.append(_skip_row(wav_path, textgrid_path, stem, "textgrid_error", str(exc)))
            continue
        if notes:
            skips.append(_skip_row(wav_path, textgrid_path, stem, "marked_notes", "; ".join(notes)))
            continue

        try:
            _validate_audio(wav_path, sample_rate)
        except Exception as exc:
            skips.append(_skip_row(wav_path, textgrid_path, stem, "invalid_audio", str(exc)))
            continue

        try:
            cough_events = parse_cough_events(wav_path, textgrid_path, cough_labels)
        except Exception as exc:
            skips.append(_skip_row(wav_path, textgrid_path, stem, "textgrid_error", str(exc)))
            continue

        if not cough_events:
            skips.append(_skip_row(wav_path, textgrid_path, stem, "no_cough_events", ""))
            continue

        for event in cough_events:
            events.append(
                {
                    "sample_id": event.sample_id,
                    "source_wav": event.source_wav,
                    "source_textgrid": event.source_textgrid,
                    "source_stem": stem,
                    "cough_start": event.cough_start,
                    "cough_end": event.cough_end,
                    "duration_sec": round(event.cough_end - event.cough_start, 10),
                    "split": "",
                }
            )

    return pd.DataFrame(events, columns=EVENT_COLUMNS), pd.DataFrame(skips, columns=SKIP_COLUMNS)


def add_grouped_train_val_split(
    events: pd.DataFrame,
    val_fraction: float,
    seed: int,
) -> pd.DataFrame:
    if not 0.0 <= float(val_fraction) <= 1.0:
        raise ValueError(f"val_fraction must be between 0 and 1, got: {val_fraction}")

    split_events = events.copy()
    if "split" not in split_events.columns:
        split_events["split"] = ""
    if split_events.empty:
        return split_events
    if "source_stem" not in split_events.columns:
        raise ValueError("events must include source_stem for grouped train/val split")

    source_stems = sorted(split_events["source_stem"].dropna().unique())
    if not source_stems:
        split_events["split"] = "train"
        return split_events

    if len(source_stems) == 1 or val_fraction == 0.0:
        val_stems = set()
    elif val_fraction == 1.0:
        val_stems = set(source_stems[1:])
    else:
        rng = np.random.default_rng(seed)
        shuffled = list(source_stems)
        rng.shuffle(shuffled)
        n_val = int(round(len(source_stems) * float(val_fraction)))
        n_val = min(len(source_stems) - 1, max(1, n_val))
        val_stems = set(shuffled[:n_val])

    split_events["split"] = np.where(split_events["source_stem"].isin(val_stems), "val", "train")
    return split_events


def list_noise_files(noise_dir: Path) -> list[Path]:
    noise_dir = Path(noise_dir)
    if not noise_dir.is_dir():
        raise FileNotFoundError(f"Noise directory not found: {noise_dir}")
    noise_files = sorted(
        path for path in noise_dir.iterdir() if path.is_file() and path.suffix == ".wav"
    )
    if not noise_files:
        raise ValueError(f"No wav noise files found in noise directory: {noise_dir}")
    return noise_files


def select_noise_segment(
    sample_id: str,
    noise_files: Sequence[Path],
    target_num_samples: int,
    seed: int,
    sample_rate: int,
) -> NoiseSelection:
    if target_num_samples <= 0:
        raise ValueError(f"target_num_samples must be positive, got: {target_num_samples}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got: {sample_rate}")
    sorted_noise_files = sorted(Path(path) for path in noise_files)
    if not sorted_noise_files:
        raise ValueError("noise_files must include at least one wav file")

    rng = np.random.default_rng(_stable_uint64(f"{int(seed)}:{sample_id}"))
    noise_path = sorted_noise_files[int(rng.integers(0, len(sorted_noise_files)))]
    noise = load_audio_mono(noise_path, sample_rate)

    if noise.numel() >= target_num_samples:
        max_start = int(noise.numel()) - int(target_num_samples)
        start_sample = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        waveform = noise[start_sample : start_sample + target_num_samples].contiguous()
    else:
        start_sample = 0
        waveform = match_length(noise, target_num_samples)

    return NoiseSelection(
        noise_path=noise_path,
        start_sample=start_sample,
        end_sample=start_sample + int(target_num_samples),
        waveform=waveform,
    )


def prepare_noisy_test_set(
    wav_dir: Path,
    textgrid_dir: Path,
    noise_dir: Path,
    output_dir: Path,
    cough_labels: Sequence[str],
    sample_rate: int,
    snr_levels: Sequence[float],
    seed: int,
    debug_first_n: int | None = None,
    regenerate: bool = False,
) -> pd.DataFrame:
    output_dir = Path(output_dir)
    manifest_path = output_dir / "test_manifest.csv"
    if manifest_path.is_file() and not regenerate:
        manifest = pd.read_csv(manifest_path)
        _validate_reusable_test_manifest(manifest, manifest_path)
        return manifest

    output_dir.mkdir(parents=True, exist_ok=True)
    noise_files = list_noise_files(noise_dir)
    events, skips = build_event_manifest(
        Path(wav_dir),
        Path(textgrid_dir),
        cough_labels,
        sample_rate,
        debug_first_n=debug_first_n,
    )
    _stringify_paths(skips).to_csv(output_dir / "test_skip_log.csv", index=False)

    rows = []
    for _, event in events.iterrows():
        source_wav = Path(event["source_wav"])
        source_textgrid = Path(event["source_textgrid"])
        sample_id = str(event["sample_id"])
        source_audio = load_audio_mono(source_wav, sample_rate)
        start_sample = int(round(float(event["cough_start"]) * int(sample_rate)))
        end_sample = int(round(float(event["cough_end"]) * int(sample_rate)))
        if end_sample <= start_sample:
            raise ValueError(
                f"Cough event {sample_id} is empty after sample conversion: "
                f"{start_sample}:{end_sample}"
            )
        if start_sample < 0 or end_sample > source_audio.numel():
            raise ValueError(
                f"Cough event {sample_id} sample range {start_sample}:{end_sample} "
                f"is outside source audio length {source_audio.numel()}"
            )

        reference = source_audio[start_sample:end_sample].contiguous()
        noise_selection = select_noise_segment(
            sample_id,
            noise_files,
            reference.numel(),
            seed,
            sample_rate,
        )

        for snr_db in snr_levels:
            snr_value = float(snr_db)
            snr_token = _format_snr_token(snr_value)
            safe_sample_id = _safe_filename_part(sample_id)
            file_name = f"{safe_sample_id}_snr{snr_token}.wav"
            snr_dir = output_dir / "noisy_test" / f"snr_{snr_token}"
            reference_path = snr_dir / "reference_cough" / file_name
            scaled_noise_path = snr_dir / "noise" / file_name
            noisy_test_path = snr_dir / "noisy" / file_name
            noisy, scaled_noise = mix_at_snr(reference, noise_selection.waveform, snr_value)
            reference_to_save, scaled_noise, noisy = _attenuate_for_wav_save(
                reference,
                scaled_noise,
                noisy,
            )

            save_audio(reference_path, reference_to_save, sample_rate)
            save_audio(scaled_noise_path, scaled_noise, sample_rate)
            save_audio(noisy_test_path, noisy, sample_rate)

            rows.append(
                {
                    "sample_id": sample_id,
                    "source_wav": str(source_wav),
                    "source_textgrid": str(source_textgrid),
                    "cough_start": float(event["cough_start"]),
                    "cough_end": float(event["cough_end"]),
                    "noise_path": str(noise_selection.noise_path),
                    "noise_start_sample": int(noise_selection.start_sample),
                    "noise_end_sample": int(noise_selection.end_sample),
                    "snr_db": snr_value,
                    "reference_cough_path": str(reference_path),
                    "scaled_noise_path": str(scaled_noise_path),
                    "noisy_test_path": str(noisy_test_path),
                    "duration_sec": float(reference.numel()) / float(sample_rate),
                }
            )

    manifest = pd.DataFrame(rows, columns=TEST_MANIFEST_COLUMNS)
    manifest.to_csv(manifest_path, index=False)
    return manifest


def _validate_reusable_test_manifest(manifest: pd.DataFrame, manifest_path: Path) -> None:
    missing_columns = [column for column in TEST_MANIFEST_COLUMNS if column not in manifest.columns]
    problems = []
    if missing_columns:
        problems.append(f"missing columns: {', '.join(missing_columns)}")
    for column in ["reference_cough_path", "scaled_noise_path", "noisy_test_path"]:
        if column not in manifest.columns:
            continue
        missing_paths = [
            str(value)
            for value in manifest[column]
            if pd.isna(value) or not Path(str(value)).is_file()
        ]
        if missing_paths:
            problems.append(f"{column} missing files: {', '.join(missing_paths[:3])}")
    if problems:
        detail = "; ".join(problems)
        raise ValueError(
            f"Existing test manifest is invalid: {manifest_path}. "
            f"{detail}. Re-run with --regenerate."
        )


def _attenuate_for_wav_save(
    reference: torch.Tensor,
    scaled_noise: torch.Tensor,
    noisy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    peak = torch.stack(
        [
            torch.max(torch.abs(reference)),
            torch.max(torch.abs(scaled_noise)),
            torch.max(torch.abs(noisy)),
        ]
    ).max()
    if float(peak) <= WAV_SAVE_PEAK_LIMIT:
        return reference, scaled_noise, noisy
    scale = torch.as_tensor(WAV_SAVE_PEAK_LIMIT, dtype=reference.dtype, device=reference.device) / peak
    return reference * scale, scaled_noise * scale, noisy * scale


def _files_by_stem(directory: Path, suffix: str) -> dict[str, Path]:
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    return {
        path.stem: path
        for path in sorted(directory.iterdir())
        if path.is_file() and path.suffix == suffix
    }


def _validate_audio(wav_path: Path, sample_rate: int) -> None:
    info = sf.info(wav_path)
    if int(info.samplerate) != int(sample_rate):
        raise ValueError(
            f"Audio file {wav_path} has sample rate {info.samplerate}, expected {sample_rate}"
        )
    if int(info.frames) <= 0:
        raise ValueError(f"Audio file is empty: {wav_path}")
    _ = float(info.duration)


def _skip_row(
    wav_path: Path | None,
    textgrid_path: Path | None,
    stem: str,
    reason: str,
    detail: str,
) -> dict[str, object]:
    return {
        "source_wav": wav_path if wav_path is not None else "",
        "source_textgrid": textgrid_path if textgrid_path is not None else "",
        "source_stem": stem,
        "reason": reason,
        "detail": detail,
    }


def _stable_uint64(value: str) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _format_snr_token(snr_db: float) -> str:
    snr_value = float(snr_db)
    if snr_value.is_integer():
        return str(int(snr_value))
    return str(snr_value).replace("-", "neg").replace(".", "p")


def _safe_filename_part(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)


def _stringify_paths(frame: pd.DataFrame) -> pd.DataFrame:
    stringified = frame.copy()
    for column in ["source_wav", "source_textgrid"]:
        if column in stringified.columns:
            stringified[column] = stringified[column].map(
                lambda value: str(value) if value != "" else ""
            )
    return stringified


def _pad_frames(magnitude: torch.Tensor, min_frames: int) -> torch.Tensor:
    if magnitude.ndim != 2:
        raise ValueError(f"magnitude must be two-dimensional, got shape: {magnitude.shape}")
    if min_frames <= magnitude.shape[1]:
        return magnitude
    padded = torch.zeros(
        (magnitude.shape[0], int(min_frames)),
        dtype=magnitude.dtype,
        device=magnitude.device,
    )
    padded[:, : magnitude.shape[1]] = magnitude
    return padded
