"""Extract Whisper-small encoder embeddings from cough events."""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm

from src.preprocessing.event_features import METADATA_COLUMNS, read_metadata_table


PathLike = Union[str, Path]

TARGET_SR = 16000
MAX_SAMPLES = 8000
MIN_SAMPLES = 400
PEAK_TARGET = 0.99
EPS = 1e-9
SEED = 76
MODEL_NAME = "openai/whisper-small"
MANIFEST_COLUMNS = METADATA_COLUMNS + ["embedding_path"]
FAILED_COLUMNS = METADATA_COLUMNS + ["reason"]


def set_seed(seed: int = SEED) -> None:
    """Set deterministic random seeds for reproducible inference."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def default_device() -> str:
    """Return the preferred inference device."""
    return resolve_device("auto")


def resolve_device(requested: str) -> str:
    """Resolve an available inference device from a CLI-compatible name."""
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    if requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise ValueError("MPS is not available")
    if requested not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported device: {requested}")
    return requested


def peak_normalize(
    waveform: torch.Tensor,
    peak: float = PEAK_TARGET,
    eps: float = EPS,
) -> torch.Tensor:
    """Scale a finite one-dimensional waveform to the requested absolute peak."""
    if waveform.ndim != 1:
        raise ValueError(f"Expected one-dimensional waveform, got shape: {waveform.shape}")
    if waveform.numel() == 0:
        return waveform
    if not torch.isfinite(waveform).all():
        raise ValueError("Waveform contains non-finite values")

    max_abs = waveform.abs().max()
    if max_abs <= eps:
        return waveform
    return (waveform * (peak / max_abs)).clamp(min=-1.0, max=1.0)


def load_prepare_audio(
    audio_path: PathLike,
    target_sr: int = TARGET_SR,
    max_samples: int = MAX_SAMPLES,
) -> torch.Tensor:
    """Load, mono-convert, resample, normalize, and truncate one audio file."""
    path = Path(audio_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    waveform, sr = _load_audio(path)
    if waveform.ndim != 2:
        raise ValueError(f"Unexpected waveform shape for {path}: {waveform.shape}")
    if waveform.numel() == 0:
        raise ValueError(f"Audio file is empty: {path}")

    waveform = waveform.mean(dim=0)
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    waveform = peak_normalize(waveform)
    if waveform.numel() == 0:
        raise ValueError(f"Audio file is empty after preprocessing: {path}")
    if waveform.numel() < MIN_SAMPLES:
        raise ValueError(
            f"Audio file must contain at least {MIN_SAMPLES} samples after "
            f"resampling: {path}"
        )
    return waveform[:max_samples].contiguous()


def _load_audio(path: Path) -> tuple[torch.Tensor, int]:
    try:
        return torchaudio.load(path)
    except (ImportError, RuntimeError, OSError):
        audio, sr = sf.read(path, always_2d=True, dtype="float32")
        waveform = torch.as_tensor(audio.T.copy(), dtype=torch.float32)
        return waveform, int(sr)


def downsample_mel_attention_mask(
    mel_attention_mask: torch.Tensor,
    hidden_steps: int,
) -> torch.Tensor:
    """Map Whisper Mel-frame validity to its stride-2 encoder time axis."""
    if mel_attention_mask.ndim != 2:
        raise ValueError(
            "Mel attention mask should have shape (B, F), got: "
            f"{tuple(mel_attention_mask.shape)}"
        )
    if hidden_steps <= 0:
        raise ValueError(f"hidden_steps must be positive, got: {hidden_steps}")

    mel_steps = mel_attention_mask.shape[1]
    if mel_steps != hidden_steps * 2:
        raise ValueError(
            "Whisper Mel-to-encoder mapping must be stride-2, got "
            f"mel_steps={mel_steps} and hidden_steps={hidden_steps}"
        )

    encoder_attention_mask = mel_attention_mask[:, ::2].bool()
    if encoder_attention_mask.shape[1] != hidden_steps:
        raise RuntimeError(
            "Downsampled encoder attention mask has unexpected shape: "
            f"{tuple(encoder_attention_mask.shape)}"
        )
    return encoder_attention_mask


def masked_mean_pool_hidden_states(
    hidden_states: torch.Tensor,
    encoder_attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean-pool Whisper hidden states without including padded positions."""
    if hidden_states.ndim != 3:
        raise ValueError(
            f"Hidden states should have shape (B, T, D), got: {hidden_states.shape}"
        )
    if encoder_attention_mask.ndim != 2:
        raise ValueError(
            "Encoder attention mask should have shape (B, T), got: "
            f"{tuple(encoder_attention_mask.shape)}"
        )

    batch_size, hidden_steps, _ = hidden_states.shape
    mask_batch_size, mask_steps = encoder_attention_mask.shape
    if mask_batch_size != batch_size:
        raise ValueError(
            f"Batch mismatch: hidden states B={batch_size}, mask B={mask_batch_size}"
        )
    if mask_steps != hidden_steps:
        raise ValueError(
            f"Time-axis mismatch: hidden states T={hidden_steps}, mask T={mask_steps}"
        )

    mask = encoder_attention_mask.unsqueeze(-1).to(dtype=hidden_states.dtype)
    denominator = mask.sum(dim=1).clamp_min(1.0)
    return (hidden_states * mask).sum(dim=1) / denominator


def extract_whisper_embedding(
    audio_path: PathLike,
    feature_extractor,
    model,
    device: Union[str, torch.device],
) -> np.ndarray:
    """Extract one finite 768-dimensional Whisper encoder embedding."""
    waveform = load_prepare_audio(audio_path)
    inputs = feature_extractor(
        waveform.numpy(),
        sampling_rate=TARGET_SR,
        return_tensors="pt",
        padding="max_length",
        max_length=feature_extractor.n_samples,
        truncation=True,
        return_attention_mask=True,
    )
    input_features = inputs["input_features"].to(device)
    if input_features.ndim != 3 or input_features.shape[1] != 80:
        raise ValueError(
            f"Expected input features with shape (B, 80, F), got: {input_features.shape}"
        )

    with torch.no_grad():
        outputs = model.encoder(input_features=input_features)
    hidden_states = outputs.last_hidden_state
    encoder_attention_mask = downsample_mel_attention_mask(
        inputs["attention_mask"].to(device),
        hidden_steps=hidden_states.shape[1],
    )
    embedding = (
        masked_mean_pool_hidden_states(hidden_states, encoder_attention_mask)
        .squeeze(0)
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    if embedding.shape != (768,):
        raise ValueError(f"Expected embedding shape (768,), got: {embedding.shape}")
    if not np.isfinite(embedding).all():
        raise ValueError("Embedding contains non-finite values")
    return embedding


def extract_whisper_embeddings_batch(
    audio_paths: List[PathLike],
    feature_extractor,
    model,
    device: Union[str, torch.device],
) -> np.ndarray:
    """Extract finite 768-dimensional Whisper encoder embeddings for a batch."""
    if len(audio_paths) == 0:
        return np.empty((0, 768), dtype=np.float32)

    waveforms = [load_prepare_audio(audio_path).numpy() for audio_path in audio_paths]
    inputs = feature_extractor(
        waveforms,
        sampling_rate=TARGET_SR,
        return_tensors="pt",
        padding="max_length",
        max_length=feature_extractor.n_samples,
        truncation=True,
        return_attention_mask=True,
    )
    input_features = inputs["input_features"].to(device)
    if input_features.ndim != 3 or input_features.shape[1] != 80:
        raise ValueError(
            f"Expected input features with shape (B, 80, F), got: {input_features.shape}"
        )
    if input_features.shape[0] != len(audio_paths):
        raise ValueError(
            "Batch mismatch: "
            f"input_features B={input_features.shape[0]}, paths={len(audio_paths)}"
        )

    with torch.no_grad():
        outputs = model.encoder(input_features=input_features)
    hidden_states = outputs.last_hidden_state
    encoder_attention_mask = downsample_mel_attention_mask(
        inputs["attention_mask"].to(device),
        hidden_steps=hidden_states.shape[1],
    )
    embeddings = (
        masked_mean_pool_hidden_states(hidden_states, encoder_attention_mask)
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    if embeddings.shape != (len(audio_paths), 768):
        raise ValueError(
            f"Expected embedding batch shape ({len(audio_paths)}, 768), got: "
            f"{embeddings.shape}"
        )
    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding batch contains non-finite values")
    return embeddings


def _validate_output_paths(
    metadata: pd.DataFrame,
    output_dir: Path,
    manifest_output: Path,
    failed_output: Path,
    overwrite: bool,
    resume: bool,
) -> List[Path]:
    stems = metadata["filename"].map(lambda value: Path(str(value)).stem)
    duplicates = stems[stems.duplicated(keep=False)].unique()
    if len(duplicates) > 0:
        raise ValueError(f"Duplicate output stems: {sorted(duplicates)}")

    embedding_paths = [output_dir / f"{stem}.npy" for stem in stems]
    if manifest_output.suffix.lower() != ".xlsx":
        raise ValueError("Manifest output must be an .xlsx file")
    if manifest_output.resolve() == failed_output.resolve():
        raise ValueError("Manifest output and failed-row output must be different files")
    table_outputs = {manifest_output.resolve(), failed_output.resolve()}
    embedding_outputs = {path.resolve() for path in embedding_paths}
    if table_outputs & embedding_outputs:
        raise ValueError("Table outputs and embedding outputs must not overlap")
    if overwrite or resume:
        return embedding_paths

    existing = [
        path
        for path in [manifest_output, failed_output, *embedding_paths]
        if path.exists()
    ]
    if existing:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Output file already exists: {joined}")
    return embedding_paths


def is_valid_embedding_file(path: PathLike) -> bool:
    """Return whether a NumPy file contains a reusable Whisper embedding."""
    try:
        embedding = np.load(Path(path).expanduser(), allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return False
    return (
        embedding.shape == (768,)
        and embedding.dtype == np.float32
        and np.isfinite(embedding).all()
    )


def extract_embedding_manifest(
    metadata_path: PathLike,
    output_dir: PathLike,
    manifest_output_path: PathLike,
    failed_output_path: PathLike,
    *,
    overwrite: bool = False,
    resume: bool = False,
    show_progress: bool = False,
    feature_extractor=None,
    model=None,
    device: Optional[Union[str, torch.device]] = None,
    embedding_fn: Callable[..., np.ndarray] = extract_whisper_embedding,
    embedding_batch_fn: Optional[Callable[..., np.ndarray]] = None,
    batch_size: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """Extract one Whisper embedding per metadata row and write output tables."""
    output = Path(output_dir).expanduser()
    manifest_output = Path(manifest_output_path).expanduser()
    failed_output = Path(failed_output_path).expanduser()
    if overwrite and resume:
        raise ValueError("overwrite and resume are mutually exclusive")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got: {batch_size}")
    metadata = read_metadata_table(metadata_path)
    embedding_paths = _validate_output_paths(
        metadata,
        output,
        manifest_output,
        failed_output,
        overwrite,
        resume,
    )

    if device is None:
        device = default_device()
    set_seed()

    records: List[Dict[str, Any]] = []
    failed_records: List[Dict[str, Any]] = []
    summary = {"computed": 0, "resumed": 0}
    dependencies_ready = False
    use_batch = embedding_batch_fn is not None or (
        embedding_fn is extract_whisper_embedding and batch_size > 1
    )
    if use_batch and embedding_batch_fn is None:
        embedding_batch_fn = extract_whisper_embeddings_batch

    def ensure_dependencies():
        nonlocal dependencies_ready, feature_extractor, model
        if dependencies_ready:
            return
        if feature_extractor is None or model is None:
            from transformers import WhisperFeatureExtractor, WhisperModel

            feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_NAME)
            model = WhisperModel.from_pretrained(MODEL_NAME)
        model = model.to(device) if hasattr(model, "to") else model
        if hasattr(model, "eval"):
            model.eval()
        dependencies_ready = True

    pending: List[Tuple[Dict[str, Any], Path]] = []

    def save_embedding(row_metadata: Dict[str, Any], embedding_path: Path, embedding):
        embedding = np.asarray(embedding, dtype=np.float32)
        if embedding.shape != (768,):
            raise ValueError(f"Expected embedding shape (768,), got: {embedding.shape}")
        if not np.isfinite(embedding).all():
            raise ValueError("Embedding contains non-finite values")
        np.save(embedding_path, embedding)
        records.append({**row_metadata, "embedding_path": str(embedding_path)})
        summary["computed"] += 1

    def flush_pending_batch():
        nonlocal pending
        if not pending:
            return
        ensure_dependencies()
        batch = pending
        pending = []

        if use_batch:
            try:
                audio_paths = [row_metadata["path"] for row_metadata, _ in batch]
                embeddings = embedding_batch_fn(
                    audio_paths,
                    feature_extractor,
                    model,
                    device,
                )
                embeddings = np.asarray(embeddings, dtype=np.float32)
                if embeddings.shape != (len(batch), 768):
                    raise ValueError(
                        f"Expected embedding batch shape ({len(batch)}, 768), "
                        f"got: {embeddings.shape}"
                    )
                for (row_metadata, embedding_path), embedding in zip(batch, embeddings):
                    save_embedding(row_metadata, embedding_path, embedding)
                return
            except Exception:
                for _, embedding_path in batch:
                    embedding_path.unlink(missing_ok=True)

        for row_metadata, embedding_path in batch:
            try:
                embedding = embedding_fn(
                    row_metadata["path"],
                    feature_extractor,
                    model,
                    device,
                )
                save_embedding(row_metadata, embedding_path, embedding)
            except Exception as exc:
                embedding_path.unlink(missing_ok=True)
                failed_records.append(
                    {
                        **row_metadata,
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                )

    rows = zip(metadata.itertuples(index=False), embedding_paths)
    rows = tqdm(
        rows,
        total=len(metadata),
        desc="Extracting Whisper embeddings",
        disable=not show_progress,
    )
    output.mkdir(parents=True, exist_ok=True)
    for row, embedding_path in rows:
        row_metadata = {column: getattr(row, column) for column in METADATA_COLUMNS}
        if resume and is_valid_embedding_file(embedding_path):
            records.append({**row_metadata, "embedding_path": str(embedding_path)})
            summary["resumed"] += 1
            continue
        if overwrite or resume:
            embedding_path.unlink(missing_ok=True)
        pending.append((row_metadata, embedding_path))
        if len(pending) >= batch_size:
            flush_pending_batch()
    flush_pending_batch()

    manifest = pd.DataFrame(records, columns=MANIFEST_COLUMNS)
    failed = pd.DataFrame(failed_records, columns=FAILED_COLUMNS)
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    failed_output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_excel(manifest_output, index=False)
    failed.to_csv(failed_output, index=False)
    return manifest, failed, summary
