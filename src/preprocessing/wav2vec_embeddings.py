"""Extract wav2vec 2.0 embeddings from cough events."""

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
MODEL_NAME = "facebook/wav2vec2-base"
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


def extract_wav2vec_embedding(
    audio_path: PathLike,
    feature_extractor,
    model,
    device: Union[str, torch.device],
) -> np.ndarray:
    """Extract one finite 768-dimensional wav2vec 2.0 embedding."""
    waveform = load_prepare_audio(audio_path)
    inputs = feature_extractor(
        waveform.numpy(),
        sampling_rate=TARGET_SR,
        return_tensors="pt",
    )
    with torch.no_grad():
        outputs = model(input_values=inputs.input_values.to(device))
    embedding = (
        outputs.last_hidden_state.mean(dim=1).squeeze(0).detach().cpu().numpy()
    ).astype(np.float32)

    if embedding.shape != (768,):
        raise ValueError(f"Expected embedding shape (768,), got: {embedding.shape}")
    if not np.isfinite(embedding).all():
        raise ValueError("Embedding contains non-finite values")
    return embedding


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
    """Return whether a NumPy file contains a reusable wav2vec embedding."""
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
    embedding_fn: Callable[..., np.ndarray] = extract_wav2vec_embedding,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """Extract one embedding per metadata row and write manifest and failure CSVs."""
    output = Path(output_dir).expanduser()
    manifest_output = Path(manifest_output_path).expanduser()
    failed_output = Path(failed_output_path).expanduser()
    if overwrite and resume:
        raise ValueError("overwrite and resume are mutually exclusive")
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
    rows = zip(metadata.itertuples(index=False), embedding_paths)
    rows = tqdm(
        rows,
        total=len(metadata),
        desc="Extracting wav2vec2 embeddings",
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
        try:
            if not dependencies_ready:
                if feature_extractor is None or model is None:
                    from transformers import AutoFeatureExtractor, Wav2Vec2Model

                    feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
                    model = Wav2Vec2Model.from_pretrained(MODEL_NAME)
                model = model.to(device) if hasattr(model, "to") else model
                if hasattr(model, "eval"):
                    model.eval()
                dependencies_ready = True
            embedding = embedding_fn(
                row_metadata["path"],
                feature_extractor,
                model,
                device,
            )
            np.save(embedding_path, embedding)
        except Exception as exc:
            failed_records.append(
                {
                    **row_metadata,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        records.append({**row_metadata, "embedding_path": str(embedding_path)})
        summary["computed"] += 1

    manifest = pd.DataFrame(records, columns=MANIFEST_COLUMNS)
    failed = pd.DataFrame(failed_records, columns=FAILED_COLUMNS)
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    failed_output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_excel(manifest_output, index=False)
    failed.to_csv(failed_output, index=False)
    return manifest, failed, summary
