#!/usr/bin/env python3
"""Render the original Supplementary Fig. S6 panel design from three input recordings."""

from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
    }
)


def plot_example(audio: dict[str, np.ndarray], sample_rate: int, output_base: Path, suptitle: str) -> None:
    series = [
        ("Noisy Recording", audio["noisy"]),
        ("FNN Denoised Recording", audio["fnn"]),
        ("U-Net Denoised Recording", audio["unet"]),
    ]
    specs = [spectrogram_db(waveform, sample_rate) for _, waveform in series]
    spec_values = np.concatenate([spec.ravel() for spec, _, _ in specs])
    vmax = float(np.percentile(spec_values, 99.5))
    vmin = vmax - 80.0
    max_abs = max(float(np.max(np.abs(waveform))) for _, waveform in series)
    y_limit = max(0.05, min(1.0, max_abs * 1.08))

    fig, axes = plt.subplots(3, 2, figsize=(7.2, 5.6), constrained_layout=True)
    panel_labels = ["a", "b", "c", "d", "e", "f"]
    for row_index, ((title, waveform), (spec, times, freqs)) in enumerate(zip(series, specs)):
        waveform_axis = axes[row_index, 0]
        time = np.arange(len(waveform)) / float(sample_rate)
        waveform_axis.plot(time, waveform, color="#2C7FB8", linewidth=0.55)
        waveform_axis.set_xlim(0, time[-1] if len(time) else 0)
        waveform_axis.set_ylim(-y_limit, y_limit)
        waveform_axis.set_ylabel("Amplitude")
        waveform_axis.set_xlabel("Time (s)")
        waveform_axis.grid(color="#E6E6E6", linewidth=0.45, alpha=0.8)
        waveform_axis.set_title(f"({panel_labels[row_index * 2]}) {title} Waveform", fontweight="bold", pad=4)

        spec_axis = axes[row_index, 1]
        extent = [float(times[0]), float(times[-1]), float(freqs[0]) / 1000.0, float(freqs[-1]) / 1000.0]
        spec_axis.imshow(
            spec,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )
        spec_axis.set_ylim(0, sample_rate / 2000.0)
        spec_axis.set_ylabel("Frequency (kHz)")
        spec_axis.set_xlabel("Time (s)")
        spec_axis.set_title(f"({panel_labels[row_index * 2 + 1]}) {title} Spectrogram", fontweight="bold", pad=4)

    fig.suptitle(suptitle, fontweight="bold", y=1.02)
    fig.savefig(f"{output_base}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{output_base}.svg", bbox_inches="tight")
    fig.savefig(f"{output_base}.pdf", bbox_inches="tight")
    fig.savefig(f"{output_base}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


def spectrogram_db(waveform: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_fft = 512
    hop_length = 128
    stft = librosa.stft(waveform.astype(np.float32), n_fft=n_fft, hop_length=hop_length, window="hann", center=True)
    power = np.abs(stft) ** 2
    spec = librosa.power_to_db(np.maximum(power, 1e-12), ref=1.0)
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft)
    times = librosa.frames_to_time(np.arange(spec.shape[1]), sr=sample_rate, hop_length=hop_length, n_fft=n_fft)
    return spec, times, freqs



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noisy", type=Path, required=True)
    parser.add_argument("--fnn", type=Path, required=True)
    parser.add_argument("--unet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    audio = {}
    rates = set()
    for label, path in (("noisy", args.noisy), ("fnn", args.fnn), ("unet", args.unet)):
        waveform, sample_rate = sf.read(path, dtype="float32")
        if waveform.ndim != 1 or len(waveform) == 0 or not np.isfinite(waveform).all():
            parser.error(f"{label} must be a non-empty, finite mono recording")
        audio[label] = waveform
        rates.add(sample_rate)
    if len(rates) != 1:
        parser.error("All recordings must have the same sample rate")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_example(
        audio, rates.pop(), args.output_dir / "coughvid_10db_representative_waveform_spectrogram",
        "COUGHVID synthetic 10 dB representative recording",
    )


if __name__ == "__main__":
    main()
