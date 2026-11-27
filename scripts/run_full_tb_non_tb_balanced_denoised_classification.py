#!/usr/bin/env python
"""Run class-weight-balanced TB/non-TB classification on denoised features."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DENOISED_FEATURE_ROOT = PROJECT_ROOT / "8.denoise" / "denoised feature"
DENOISE_METHODS = ["FNN", "U-Net"]
TASKS = [
    "solicited_tb_non_tb_8",
    "longitudinal_tb_non_tb_8",
]
FEATURES = ["handcrafted", "wav2vec", "hubert", "whisper"]
MODELS = ["lr", "linear_svm", "lightgbm", "mlp"]
MODEL_OUTPUT_NAMES = [
    "logistic_regression",
    "linear_svm",
    "lightgbm",
    "mlp",
]
REQUIRED_FOLD_OUTPUTS = [
    "metadata.json",
    "metrics.csv",
    "model.joblib",
    "test_predictions.csv",
    "val_predictions.csv",
]
_OUTPUT_LABELS = {
    "FNN": "FNN",
    "U-Net": "UNet",
}
_FEATURE_DIRS = {
    "handcrafted": "Handcrafted",
    "wav2vec": "wav2vec",
    "hubert": "HuBERT",
    "whisper": "Whisper",
}
_FEATURE_FILE_STEMS = {
    "handcrafted": "handcrafted_features.csv",
    "wav2vec": "wav2vec.xlsx",
    "hubert": "hubert.xlsx",
    "whisper": "whisper.xlsx",
}


def _validate_denoise_method(denoise_method: str) -> None:
    if denoise_method not in DENOISE_METHODS:
        raise ValueError(
            "Unsupported denoise method: "
            f"{denoise_method}. Expected one of: {', '.join(DENOISE_METHODS)}"
        )


def output_root_for(denoise_method: str) -> Path:
    _validate_denoise_method(denoise_method)
    return (
        PROJECT_ROOT
        / "7.TB classification"
        / (
            "tb_non_tb_classification_class_weight_balanced_"
            f"{_OUTPUT_LABELS[denoise_method]}_denoised"
        )
    )


def log_dir_for(denoise_method: str) -> Path:
    return Path(f"{output_root_for(denoise_method)}_full_run_logs")


def feature_metadata_by_type(denoise_method: str) -> dict[str, list[Path]]:
    _validate_denoise_method(denoise_method)
    root = DENOISED_FEATURE_ROOT / denoise_method
    return {
        feature: [
            root / directory / f"solicited_{stem}",
            root / directory / f"longitudinal_{stem}",
        ]
        for feature, directory in _FEATURE_DIRS.items()
        for stem in [_FEATURE_FILE_STEMS[feature]]
    }


def command_for(
    denoise_method: str,
    task: str,
    feature: str,
    overwrite: bool,
) -> list[str]:
    metadata = feature_metadata_by_type(denoise_method)
    command = [
        sys.executable,
        "scripts/run_tb_non_tb_classification_pipeline.py",
        "--task",
        task,
        "--feature-type",
        feature,
        "--models",
        *MODELS,
        "--output-root",
        str(output_root_for(denoise_method)),
        "--class-weighting",
        "balanced",
        "--feature-metadata",
        *[str(path) for path in metadata[feature]],
    ]
    if task == "longitudinal_tb_non_tb_8":
        command.extend(["--longitudinal-reps", "1", "2", "3", "4", "5"])
    if overwrite:
        command.append("--overwrite")
    return command


def completed_job(output_root: Path, task: str, feature: str) -> bool:
    task_feature_roots = [output_root / task / feature]
    if task == "longitudinal_tb_non_tb_8":
        task_feature_roots = [
            output_root / task / f"rep_{rep:02d}" / feature for rep in range(1, 6)
        ]
    for task_feature_root in task_feature_roots:
        if not _completed_task_feature_root(task_feature_root):
            return False
    return True


def _completed_task_feature_root(task_feature_root: Path) -> bool:
    for model_name in MODEL_OUTPUT_NAMES:
        for outer_fold in range(5):
            fold_dir = task_feature_root / model_name / f"outer_fold_{outer_fold}"
            if not fold_dir.is_dir():
                return False
            for filename in REQUIRED_FOLD_OUTPUTS:
                if not (fold_dir / filename).is_file():
                    return False
    return True


def _check_required_inputs(denoise_method: str) -> None:
    missing_paths = [
        path
        for paths in feature_metadata_by_type(denoise_method).values()
        for path in paths
        if not path.exists()
    ]
    if missing_paths:
        joined = "\n".join(str(path) for path in missing_paths)
        raise FileNotFoundError(
            f"Missing denoised feature metadata for {denoise_method}:\n{joined}"
        )


def run_full(denoise_method: str) -> int:
    _check_required_inputs(denoise_method)
    output_root = output_root_for(denoise_method)
    log_dir = log_dir_for(denoise_method)
    log_dir.mkdir(parents=True, exist_ok=True)
    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_log = log_dir / f"full_run_{run_id}.log"
    status_path = log_dir / f"status_{run_id}.csv"
    commands_path = log_dir / f"commands_{run_id}.txt"

    def write(line: str = "") -> None:
        with run_log.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
        print(line, flush=True)

    with status_path.open("w", newline="", encoding="utf-8") as status_file:
        writer = csv.DictWriter(
            status_file,
            fieldnames=["denoise_method", "task", "feature_type", "start", "end", "returncode"],
        )
        writer.writeheader()

    write(f"Started: {dt.datetime.now().isoformat()}")
    write(f"CWD: {PROJECT_ROOT}")
    write(f"Denoise method: {denoise_method}")
    write(f"Denoised feature root: {DENOISED_FEATURE_ROOT / denoise_method}")
    write(f"Output root: {output_root}")
    write("Class weighting: balanced")
    write(f"Tasks: {' '.join(TASKS)}")
    write(f"Features: {' '.join(FEATURES)}")
    write(f"Models: {' '.join(MODELS)}")

    for task in TASKS:
        for feature in FEATURES:
            if completed_job(output_root, task, feature):
                write("=" * 60)
                write(f"Skipping completed output: {task} {feature}")
                continue
            command = command_for(denoise_method, task, feature, overwrite=True)
            start = dt.datetime.now()
            with commands_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    " ".join(subprocess.list2cmdline([part]) for part in command)
                    + "\n"
                )
            write("=" * 60)
            write(f"Command started: {start.isoformat()}")
            write("Command: " + subprocess.list2cmdline(command))
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                write(line.rstrip("\n"))
            returncode = process.wait()
            end = dt.datetime.now()
            with status_path.open("a", newline="", encoding="utf-8") as status_file:
                writer = csv.DictWriter(
                    status_file,
                    fieldnames=[
                        "denoise_method",
                        "task",
                        "feature_type",
                        "start",
                        "end",
                        "returncode",
                    ],
                )
                writer.writerow(
                    {
                        "denoise_method": denoise_method,
                        "task": task,
                        "feature_type": feature,
                        "start": start.isoformat(),
                        "end": end.isoformat(),
                        "returncode": returncode,
                    }
                )
            write(f"Command finished: {end.isoformat()} returncode={returncode}")
            if returncode != 0:
                write("Stopping full run after failed command.")
                return returncode

    write("=" * 60)
    write(f"Full run completed: {dt.datetime.now().isoformat()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run balanced TB/non-TB classification on denoised features.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--denoise-methods",
        nargs="+",
        choices=DENOISE_METHODS,
        default=DENOISE_METHODS,
        help="Denoised feature sets to run.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for denoise_method in args.denoise_methods:
        returncode = run_full(denoise_method)
        if returncode != 0:
            return returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
