"""Audio helpers for the cough denoising pipeline."""

from pathlib import Path
from typing import Tuple

import soundfile as sf
import torch


def load_audio_mono(path: Path, sample_rate: int) -> torch.Tensor:
    """Load an audio file as a finite mono float32 tensor at the expected sample rate."""
    audio_path = Path(path).expanduser()
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if sample_rate <= 0:
        raise ValueError(f"Expected a positive sample rate, got: {sample_rate}")

    audio, observed_sample_rate = sf.read(audio_path, always_2d=True, dtype="float32")
    if int(observed_sample_rate) != int(sample_rate):
        raise ValueError(
            f"Audio file {audio_path} has sample rate {observed_sample_rate}, "
            f"expected {sample_rate}"
        )
    if audio.shape[0] == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")

    waveform = torch.as_tensor(audio, dtype=torch.float32).mean(dim=1).contiguous()
    _validate_1d_tensor("waveform", waveform)
    return waveform


def save_audio(path: Path, waveform: torch.Tensor, sample_rate: int, subtype: str = "FLOAT") -> None:
    """Save a one-dimensional waveform as WAV-safe audio without peak normalization."""
    audio_path = Path(path).expanduser()
    if sample_rate <= 0:
        raise ValueError(f"Expected a positive sample rate, got: {sample_rate}")
    waveform = _validate_1d_tensor("waveform", waveform).detach().cpu().to(torch.float32)

    clipped = waveform.clamp(min=-1.0, max=1.0)
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(audio_path, clipped.numpy(), int(sample_rate), subtype=subtype)


def match_length(noise: torch.Tensor, target_num_samples: int) -> torch.Tensor:
    """Loop or crop one-dimensional noise to exactly the target number of samples."""
    if target_num_samples <= 0:
        raise ValueError(f"target_num_samples must be positive, got: {target_num_samples}")
    noise = _validate_1d_tensor("noise", noise)

    if noise.numel() >= target_num_samples:
        return noise[:target_num_samples].contiguous()

    repeats = (target_num_samples + noise.numel() - 1) // noise.numel()
    return noise.repeat(repeats)[:target_num_samples].contiguous()


def mix_at_snr(
    clean: torch.Tensor,
    noise: torch.Tensor,
    snr_db: float,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scale noise to the requested input SNR and return noisy audio plus scaled noise."""
    clean = _validate_1d_tensor("clean", clean)
    noise = _validate_1d_tensor("noise", noise)
    _validate_matching_shapes(clean, noise, "clean", "noise")

    clean_energy = torch.sum(clean**2)
    noise_energy = torch.sum(noise**2)
    if clean_energy <= eps:
        raise ValueError("clean must contain non-zero energy")
    if noise_energy <= eps:
        raise ValueError("noise must contain non-zero energy")

    target_noise_energy = clean_energy / (10.0 ** (float(snr_db) / 10.0))
    scale = torch.sqrt(target_noise_energy / noise_energy)
    scaled_noise = noise * scale
    return clean + scaled_noise, scaled_noise


def compute_input_snr(
    reference: torch.Tensor,
    scaled_noise: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute 10*log10(reference energy / scaled noise energy)."""
    reference = _validate_1d_tensor("reference", reference)
    scaled_noise = _validate_1d_tensor("scaled_noise", scaled_noise)
    _validate_matching_shapes(reference, scaled_noise, "reference", "scaled_noise")
    return _snr_from_energy(torch.sum(reference**2), torch.sum(scaled_noise**2), eps)


def compute_output_snr(
    reference: torch.Tensor,
    estimate: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute 10*log10(reference energy / reconstruction error energy)."""
    reference = _validate_1d_tensor("reference", reference)
    estimate = _validate_1d_tensor("estimate", estimate)
    _validate_matching_shapes(reference, estimate, "reference", "estimate")
    return _snr_from_energy(torch.sum(reference**2), torch.sum((estimate - reference) ** 2), eps)


def stft_mag_phase(
    waveform: torch.Tensor,
    n_fft: int,
    win_length: int,
    hop_length: int,
    center: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return STFT magnitude and phase using a Hann window."""
    waveform = _validate_1d_tensor("waveform", waveform)
    _validate_stft_params(n_fft, win_length, hop_length)
    window = torch.hann_window(win_length, dtype=waveform.dtype, device=waveform.device)
    spectrum = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        return_complex=True,
    )
    return torch.abs(spectrum), torch.angle(spectrum)


def istft_from_mag_phase(
    magnitude: torch.Tensor,
    phase: torch.Tensor,
    length: int,
    n_fft: int,
    win_length: int,
    hop_length: int,
    center: bool,
) -> torch.Tensor:
    """Reconstruct a waveform from STFT magnitude and phase using a Hann window."""
    if not center:
        raise ValueError("istft_from_mag_phase requires center=True; center=False is unsupported")
    if magnitude.shape != phase.shape:
        raise ValueError(f"magnitude and phase shapes must match, got {magnitude.shape} and {phase.shape}")
    if magnitude.ndim != 2:
        raise ValueError(f"Expected two-dimensional STFT tensors, got shape: {magnitude.shape}")
    if length <= 0:
        raise ValueError(f"length must be positive, got: {length}")
    if not torch.isfinite(magnitude).all() or not torch.isfinite(phase).all():
        raise ValueError("magnitude and phase must contain only finite values")
    _validate_stft_params(n_fft, win_length, hop_length)

    window = torch.hann_window(win_length, dtype=magnitude.dtype, device=magnitude.device)
    spectrum = torch.polar(magnitude, phase)
    return torch.istft(
        spectrum,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        length=length,
    )


def get_device() -> torch.device:
    """Return the preferred available torch device: MPS, then CUDA, then CPU."""
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _validate_1d_tensor(name: str, tensor: torch.Tensor) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if tensor.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape: {tensor.shape}")
    if tensor.numel() == 0:
        raise ValueError(f"{name} must not be empty")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain only finite values")
    return tensor


def _validate_matching_shapes(
    left: torch.Tensor,
    right: torch.Tensor,
    left_name: str,
    right_name: str,
) -> None:
    if left.shape != right.shape:
        raise ValueError(
            f"{left_name} and {right_name} must have matching shapes, "
            f"got {left.shape} and {right.shape}"
        )


def _validate_stft_params(n_fft: int, win_length: int, hop_length: int) -> None:
    if n_fft <= 0:
        raise ValueError(f"n_fft must be positive, got: {n_fft}")
    if win_length <= 0:
        raise ValueError(f"win_length must be positive, got: {win_length}")
    if hop_length <= 0:
        raise ValueError(f"hop_length must be positive, got: {hop_length}")
    if win_length > n_fft:
        raise ValueError(f"win_length must be <= n_fft, got {win_length} and {n_fft}")


def _snr_from_energy(signal_energy: torch.Tensor, noise_energy: torch.Tensor, eps: float) -> torch.Tensor:
    if signal_energy <= eps:
        raise ValueError("signal energy must be positive")
    return 10.0 * torch.log10(signal_energy / torch.clamp_min(noise_energy, eps))
