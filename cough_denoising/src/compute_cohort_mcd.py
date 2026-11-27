from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cough_denoising.src.audio_utils import get_device
from cough_denoising.src.batch_denoise import load_audio_mono_resampled
from cough_denoising.src.compute_mcd import compute_mcd, format_mcd_cell
from cough_denoising.src.infer_denoise import (
    _load_model,
    _resolve_config,
    denoise_with_fnn,
    denoise_with_unet,
)
from cough_denoising.src.train_utils import load_checkpoint


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TB_DREAM_AUDIO_ROOT = Path(
    os.environ.get("TB_DREAM_AUDIO_ROOT", "data/tb_dream_audio")
)
TBSCREEN_CODEX_ROOT = Path(
    os.environ.get("TBSCREEN_CODEX_ROOT", "data/tbscreen")
)
DEFAULT_FORMAL_ROOT = PROJECT_ROOT / "cough_denoising" / "outputs" / "formal_fnn_unet_seed76_20260612"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "8.denoise" / "MCD"
DEFAULT_T1_SOLICITED = PROJECT_ROOT / "2.Participant Splitting&Resample" / "T1_Solicited.xlsx"
DEFAULT_T1_LONGITUDINAL = PROJECT_ROOT / "2.Participant Splitting&Resample" / "T1_Longitudinal.xlsx"
DEFAULT_T1_BASELINE = PROJECT_ROOT / "1.Baseline characteristics" / "T1.xlsx"
DEFAULT_T1_SOLICITED_AUDIO_ROOT = TB_DREAM_AUDIO_ROOT / "solicited"
DEFAULT_T1_LONGITUDINAL_AUDIO_ROOT = TB_DREAM_AUDIO_ROOT / "longitudinal"
DEFAULT_T3_SOLICITED = TBSCREEN_CODEX_ROOT / "features" / "solicited_realpath_labeled.xlsx"
DEFAULT_T3_LONGITUDINAL = TBSCREEN_CODEX_ROOT / "features" / "longitudinal_realpath_labeled.xlsx"

MANIFEST_COLUMNS = ["cohort", "cough_type", "ID", "filename", "label", "raw_path"]
PER_SAMPLE_COLUMNS = [
    "cohort",
    "cough_type",
    "ID",
    "filename",
    "label",
    "denoiser",
    "mcd",
    "raw_path",
    "source_sample_rate",
    "target_sample_rate",
    "source_frames",
    "output_frames",
    "n_clean_frames",
    "n_denoised_frames",
    "dtw_path_length",
]
FAILED_COLUMNS = [
    "cohort",
    "cough_type",
    "ID",
    "filename",
    "label",
    "denoiser",
    "raw_path",
    "message",
]
DENOISER_DISPLAY = {"fnn": "FNN", "unet": "U-Net"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute original-vs-denoised DTW-MCD for T1/T3 cohort audio without saving denoised WAVs."
    )
    parser.add_argument("--model_type", choices=["fnn", "unet", "all"], default="all")
    parser.add_argument("--formal_root", type=Path, default=DEFAULT_FORMAL_ROOT)
    parser.add_argument("--config", type=Path, default=Path("cough_denoising/configs/default.yaml"))
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--t1_solicited", type=Path, default=DEFAULT_T1_SOLICITED)
    parser.add_argument("--t1_longitudinal", type=Path, default=DEFAULT_T1_LONGITUDINAL)
    parser.add_argument("--t1_baseline", type=Path, default=DEFAULT_T1_BASELINE)
    parser.add_argument("--t1_solicited_audio_root", type=Path, default=DEFAULT_T1_SOLICITED_AUDIO_ROOT)
    parser.add_argument("--t1_longitudinal_audio_root", type=Path, default=DEFAULT_T1_LONGITUDINAL_AUDIO_ROOT)
    parser.add_argument("--t3_solicited", type=Path, default=DEFAULT_T3_SOLICITED)
    parser.add_argument("--t3_longitudinal", type=Path, default=DEFAULT_T3_LONGITUDINAL)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--progress_every", type=int, default=1000)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no_resume", action="store_false", dest="resume")
    parser.set_defaults(resume=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = run_cohort_mcd(
        model_type=args.model_type,
        formal_root=args.formal_root,
        config_path=args.config,
        output_dir=args.output_dir,
        t1_solicited=args.t1_solicited,
        t1_longitudinal=args.t1_longitudinal,
        t1_baseline=args.t1_baseline,
        t1_solicited_audio_root=args.t1_solicited_audio_root,
        t1_longitudinal_audio_root=args.t1_longitudinal_audio_root,
        t3_solicited=args.t3_solicited,
        t3_longitudinal=args.t3_longitudinal,
        device_name=args.device,
        limit=args.limit,
        progress_every=args.progress_every,
        resume=args.resume,
        overwrite=args.overwrite,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


def run_cohort_mcd(
    *,
    model_type: str,
    formal_root: Path,
    config_path: Path,
    output_dir: Path,
    t1_solicited: Path,
    t1_longitudinal: Path,
    t1_baseline: Path,
    t1_solicited_audio_root: Path,
    t1_longitudinal_audio_root: Path,
    t3_solicited: Path,
    t3_longitudinal: Path,
    device_name: str = "auto",
    limit: int | None = None,
    progress_every: int = 1000,
    resume: bool = True,
    overwrite: bool = False,
) -> dict[str, Path]:
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive when provided, got: {limit}")
    if progress_every < 0:
        raise ValueError(f"progress_every must be non-negative, got: {progress_every}")

    output_root = Path(output_dir).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = build_full_manifest(
        t1_solicited=t1_solicited,
        t1_longitudinal=t1_longitudinal,
        t1_baseline=t1_baseline,
        t1_solicited_audio_root=t1_solicited_audio_root,
        t1_longitudinal_audio_root=t1_longitudinal_audio_root,
        t3_solicited=t3_solicited,
        t3_longitudinal=t3_longitudinal,
    )
    if limit is not None:
        manifest = manifest.head(int(limit)).copy()

    model_types = ["fnn", "unet"] if model_type == "all" else [model_type]
    outputs: dict[str, Path] = {}
    for current_model_type in model_types:
        outputs.update(
            _run_one_denoiser(
                model_type=current_model_type,
                manifest=manifest,
                formal_root=formal_root,
                config_path=config_path,
                output_dir=output_root,
                device_name=device_name,
                progress_every=progress_every,
                resume=resume,
                overwrite=overwrite,
            )
        )
        outputs.update(write_summary_outputs(output_root))
    return outputs


def build_full_manifest(
    *,
    t1_solicited: Path = DEFAULT_T1_SOLICITED,
    t1_longitudinal: Path = DEFAULT_T1_LONGITUDINAL,
    t1_baseline: Path = DEFAULT_T1_BASELINE,
    t1_solicited_audio_root: Path = DEFAULT_T1_SOLICITED_AUDIO_ROOT,
    t1_longitudinal_audio_root: Path = DEFAULT_T1_LONGITUDINAL_AUDIO_ROOT,
    t3_solicited: Path = DEFAULT_T3_SOLICITED,
    t3_longitudinal: Path = DEFAULT_T3_LONGITUDINAL,
) -> pd.DataFrame:
    frames = [
        load_t1_manifest(t1_solicited, t1_baseline, "solicited", t1_solicited_audio_root),
        load_t1_manifest(t1_longitudinal, t1_baseline, "longitudinal", t1_longitudinal_audio_root),
        load_t3_manifest(t3_solicited, "solicited"),
        load_t3_manifest(t3_longitudinal, "longitudinal"),
    ]
    return pd.concat(frames, ignore_index=True)[MANIFEST_COLUMNS]


def load_t1_manifest(
    workbook_path: Path,
    baseline_path: Path,
    cough_type: str,
    audio_root: Path,
) -> pd.DataFrame:
    workbook = _read_excel(workbook_path)
    baseline = _read_excel(baseline_path)
    _require_columns(workbook, {"so_participant", "filename"}, workbook_path)
    _require_columns(baseline, {"ID", "tb_status"}, baseline_path)

    source = workbook[["so_participant", "filename"]].copy()
    source["so_participant"] = source["so_participant"].astype(str)
    source["filename"] = source["filename"].astype(str)
    labels = baseline[["ID", "tb_status"]].copy()
    labels["ID"] = labels["ID"].astype(str)
    labels["label"] = labels["tb_status"].map(_normalize_label)
    merged = source.merge(labels[["ID", "label"]], left_on="so_participant", right_on="ID", how="left", validate="many_to_one")
    if merged["label"].isna().any():
        missing = int(merged["label"].isna().sum())
        raise ValueError(f"T1 manifest has {missing} rows without baseline tb_status labels: {workbook_path}")

    return pd.DataFrame(
        {
            "cohort": "T1",
            "cough_type": str(cough_type),
            "ID": merged["so_participant"].astype(str),
            "filename": merged["filename"].astype(str),
            "label": merged["label"].astype(int),
            "raw_path": [_resolve_audio_path(value, audio_root) for value in merged["filename"]],
        }
    )


def load_t3_manifest(workbook_path: Path, cough_type: str) -> pd.DataFrame:
    source = _read_excel(workbook_path)
    _require_columns(source, {"filename", "path", "ID", "label"}, workbook_path)
    labels = source["label"].map(_normalize_label)
    if labels.isna().any():
        missing = int(labels.isna().sum())
        raise ValueError(f"T3 manifest has {missing} rows without usable labels: {workbook_path}")

    return pd.DataFrame(
        {
            "cohort": "T3",
            "cough_type": str(cough_type),
            "ID": source["ID"].astype(str),
            "filename": source["filename"].astype(str),
            "label": labels.astype(int),
            "raw_path": source["path"].astype(str),
        }
    )


def summarize_cohort_mcd(per_sample: pd.DataFrame) -> pd.DataFrame:
    required = {"cohort", "cough_type", "label", "denoiser", "mcd"}
    missing = sorted(required - set(per_sample.columns))
    if missing:
        raise ValueError(f"per_sample missing columns: {', '.join(missing)}")

    normalized = per_sample.copy()
    normalized["label"] = pd.to_numeric(normalized["label"], errors="coerce")
    group_filters = [
        ("overall", pd.Series(True, index=normalized.index)),
        ("solicited", normalized["cough_type"].astype(str) == "solicited"),
        ("longitudinal", normalized["cough_type"].astype(str) == "longitudinal"),
        ("TB", normalized["label"] == 1),
        ("non-TB", normalized["label"] == 0),
    ]
    columns = ["group", "T1 FNN", "T1 U-Net", "T3 FNN", "T3 U-Net"]
    rows: list[dict[str, str]] = []
    for group_name, mask in group_filters:
        row = {"group": group_name}
        for cohort in ["T1", "T3"]:
            for denoiser in ["FNN", "U-Net"]:
                values = normalized.loc[
                    mask
                    & (normalized["cohort"].astype(str) == cohort)
                    & (normalized["denoiser"].astype(str) == denoiser),
                    "mcd",
                ]
                row[f"{cohort} {denoiser}"] = format_mcd_cell(values)
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def completed_sample_keys(per_sample_csv: Path) -> set[tuple[str, str, str, str, str]]:
    path = Path(per_sample_csv).expanduser()
    if not path.is_file() or path.stat().st_size == 0:
        return set()
    source = pd.read_csv(path, usecols=["cohort", "cough_type", "ID", "filename", "denoiser"])
    return {
        (str(row.cohort), str(row.cough_type), str(row.ID), str(row.filename), str(row.denoiser))
        for row in source.itertuples(index=False)
    }


def sample_key(row: pd.Series | dict[str, Any], denoiser: str) -> tuple[str, str, str, str, str]:
    return (
        str(row["cohort"]),
        str(row["cough_type"]),
        str(row["ID"]),
        str(row["filename"]),
        str(denoiser),
    )


def write_summary_outputs(output_dir: Path) -> dict[str, Path]:
    output_root = Path(output_dir).expanduser()
    frames = []
    for model_type in ["fnn", "unet"]:
        per_sample_path = _per_sample_path(output_root, model_type)
        if per_sample_path.is_file() and per_sample_path.stat().st_size > 0:
            frames.append(pd.read_csv(per_sample_path))
    if frames:
        per_sample = pd.concat(frames, ignore_index=True)
        summary = summarize_cohort_mcd(per_sample)
    else:
        summary = pd.DataFrame(columns=["group", "T1 FNN", "T1 U-Net", "T3 FNN", "T3 U-Net"])
    summary_csv = output_root / "cohort_mcd_summary.csv"
    summary_xlsx = output_root / "cohort_mcd_summary.xlsx"
    summary.to_csv(summary_csv, index=False)
    summary.to_excel(summary_xlsx, index=False)
    return {"summary_csv": summary_csv, "summary_xlsx": summary_xlsx}


def _run_one_denoiser(
    *,
    model_type: str,
    manifest: pd.DataFrame,
    formal_root: Path,
    config_path: Path,
    output_dir: Path,
    device_name: str,
    progress_every: int,
    resume: bool,
    overwrite: bool,
) -> dict[str, Path]:
    if model_type not in DENOISER_DISPLAY:
        raise ValueError(f"Unsupported model_type: {model_type}")

    per_sample_path = _per_sample_path(output_dir, model_type)
    failed_path = output_dir / f"cohort_mcd_{model_type}_failed.csv"
    if overwrite:
        for path in [per_sample_path, failed_path]:
            if path.exists():
                path.unlink()
    elif per_sample_path.exists() and not resume:
        raise FileExistsError(f"Per-sample output exists. Use --overwrite or resume mode: {per_sample_path}")

    completed = completed_sample_keys(per_sample_path) if resume else set()
    denoiser = DENOISER_DISPLAY[model_type]
    config = _resolve_config(config_path)
    target_sample_rate = int(config["sample_rate"])
    checkpoint_path = _checkpoint_path(formal_root, model_type)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    device = _resolve_device(device_name)
    model = _load_model(model_type, load_checkpoint(checkpoint_path, map_location="cpu"), config, device)

    per_sample_handle, per_sample_writer = _open_csv_for_append(per_sample_path, PER_SAMPLE_COLUMNS)
    failed_handle, failed_writer = _open_csv_for_append(failed_path, FAILED_COLUMNS)
    processed = skipped = failed = 0
    try:
        for index, row in enumerate(manifest.to_dict("records"), start=1):
            key = sample_key(row, denoiser)
            if key in completed:
                skipped += 1
                continue
            try:
                waveform, source_sample_rate, source_frames = load_audio_mono_resampled(Path(row["raw_path"]), target_sample_rate)
                if model_type == "fnn":
                    denoised = denoise_with_fnn(waveform, model, config)
                else:
                    denoised = denoise_with_unet(waveform, model, config)
                metrics = compute_mcd(waveform, denoised, target_sample_rate)
                per_sample_writer.writerow(
                    {
                        **{name: row[name] for name in MANIFEST_COLUMNS},
                        "denoiser": denoiser,
                        "mcd": metrics["mcd"],
                        "source_sample_rate": source_sample_rate,
                        "target_sample_rate": target_sample_rate,
                        "source_frames": source_frames,
                        "output_frames": int(denoised.numel()),
                        "n_clean_frames": metrics["n_clean_frames"],
                        "n_denoised_frames": metrics["n_estimate_frames"],
                        "dtw_path_length": metrics["dtw_path_length"],
                    }
                )
                per_sample_handle.flush()
                completed.add(key)
                processed += 1
                del waveform, denoised
            except Exception as exc:
                failed_writer.writerow(
                    {
                        **{name: row[name] for name in MANIFEST_COLUMNS},
                        "denoiser": denoiser,
                        "message": str(exc),
                    }
                )
                failed_handle.flush()
                failed += 1
            if progress_every and index % progress_every == 0:
                print(
                    f"model_type={model_type} progress={index}/{len(manifest)} "
                    f"processed={processed} skipped={skipped} failed={failed}",
                    flush=True,
                )
                _empty_device_cache(device)
    finally:
        per_sample_handle.close()
        failed_handle.close()
    print(
        f"model_type={model_type} input_rows={len(manifest)} "
        f"processed={processed} skipped={skipped} failed={failed}"
    )
    return {f"{model_type}_per_sample": per_sample_path, f"{model_type}_failed": failed_path}


def _read_excel(path: Path) -> pd.DataFrame:
    workbook_path = Path(path).expanduser()
    if not workbook_path.is_file():
        raise FileNotFoundError(f"Workbook not found: {workbook_path}")
    return pd.read_excel(workbook_path)


def _require_columns(df: pd.DataFrame, required: set[str], path: Path) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} missing columns: {', '.join(missing)}")


def _normalize_label(value: Any) -> int | None:
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and float(value).is_integer():
        if int(value) in {0, 1}:
            return int(value)
    text = str(value).strip().lower().replace("_", "-")
    text = " ".join(text.split())
    if text in {"0", "non-tb", "non tb", "nontb", "negative", "control", "no tb"}:
        return 0
    if text in {"1", "tb", "positive", "case", "yes tb"}:
        return 1
    raise ValueError(f"Unsupported TB label value: {value!r}")


def _resolve_audio_path(filename: str, audio_root: Path) -> str:
    candidate = Path(str(filename)).expanduser()
    if candidate.is_absolute():
        return str(candidate)
    return str(Path(audio_root).expanduser() / candidate)


def _checkpoint_path(formal_root: Path, model_type: str) -> Path:
    checkpoint_name = "best_fnn.pt" if model_type == "fnn" else "best_unet.pt"
    return Path(formal_root).expanduser() / "checkpoints" / checkpoint_name


def _per_sample_path(output_dir: Path, model_type: str) -> Path:
    return Path(output_dir).expanduser() / f"cohort_mcd_{model_type}_per_sample.csv"


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return get_device()
    return torch.device(device_name)


def _empty_device_cache(device: torch.device) -> None:
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _open_csv_for_append(path: Path, fieldnames: list[str]) -> tuple[Any, csv.DictWriter]:
    csv_path = Path(path).expanduser()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not csv_path.exists() or csv_path.stat().st_size == 0
    handle = csv_path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    if needs_header:
        writer.writeheader()
        handle.flush()
    return handle, writer


if __name__ == "__main__":
    main()
