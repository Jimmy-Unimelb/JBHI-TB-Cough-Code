#!/usr/bin/env python
"""Shared full-run launcher for train-only augmented TB/non-TB classification."""

from __future__ import annotations

import csv
import datetime as dt
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_FEATURE_ROOT = PROJECT_ROOT / "features"
TASKS = [
    "solicited_tb_non_tb_8",
    "longitudinal_tb_non_tb_8",
]
FEATURES = ["handcrafted", "wav2vec", "hubert", "whisper"]
MODELS = ["lr", "linear_svm", "mlp"]
ORIGINAL_FEATURE_METADATA_BY_TYPE = {
    "handcrafted": [
        ORIGINAL_FEATURE_ROOT / "Handcrafted" / "solicited_handcrafted_features.csv",
        ORIGINAL_FEATURE_ROOT / "Handcrafted" / "longitudinal_handcrafted_features.csv",
    ],
    "wav2vec": [
        ORIGINAL_FEATURE_ROOT / "wav2vec" / "solicited_wav2vec.xlsx",
        ORIGINAL_FEATURE_ROOT / "wav2vec" / "longitudinal_wav2vec.xlsx",
    ],
    "hubert": [
        ORIGINAL_FEATURE_ROOT / "HuBERT" / "solicited_hubert.xlsx",
        ORIGINAL_FEATURE_ROOT / "HuBERT" / "longitudinal_hubert.xlsx",
    ],
    "whisper": [
        ORIGINAL_FEATURE_ROOT / "Whisper" / "solicited_whisper.xlsx",
        ORIGINAL_FEATURE_ROOT / "Whisper" / "longitudinal_whisper.xlsx",
    ],
}


def augmented_feature_root(augmentation_name: str) -> Path:
    return PROJECT_ROOT / "features" / "Augmented" / augmentation_name


def output_root_for(augmentation_name: str) -> Path:
    return (
        PROJECT_ROOT
        / "7.TB classification"
        / (
            "tb_non_tb_classification_class_weight_balanced_"
            f"{augmentation_name}_train_augmented"
        )
    )


def log_dir_for(augmentation_name: str) -> Path:
    return (
        PROJECT_ROOT
        / "7.TB classification"
        / (
            "tb_non_tb_classification_class_weight_balanced_"
            f"{augmentation_name}_train_augmented_full_run_logs"
        )
    )


def augmented_feature_metadata_by_type(augmentation_name: str) -> dict[str, list[Path]]:
    root = augmented_feature_root(augmentation_name)
    return {
        "handcrafted": [
            root / "Handcrafted" / "solicited_handcrafted_features.csv",
            root / "Handcrafted" / "longitudinal_handcrafted_features.csv",
        ],
        "wav2vec": [
            root / "wav2vec" / "solicited_wav2vec.xlsx",
            root / "wav2vec" / "longitudinal_wav2vec.xlsx",
        ],
        "hubert": [
            root / "HuBERT" / "solicited_hubert.xlsx",
            root / "HuBERT" / "longitudinal_hubert.xlsx",
        ],
        "whisper": [
            root / "Whisper" / "solicited_whisper.xlsx",
            root / "Whisper" / "longitudinal_whisper.xlsx",
        ],
    }


def command_for(
    augmentation_name: str,
    task: str,
    feature: str,
    overwrite: bool,
) -> list[str]:
    augmented_metadata = augmented_feature_metadata_by_type(augmentation_name)
    command = [
        sys.executable,
        "scripts/run_tb_non_tb_augmented_classification_pipeline.py",
        "--task",
        task,
        "--feature-type",
        feature,
        "--models",
        *MODELS,
        "--output-root",
        str(output_root_for(augmentation_name)),
        "--class-weighting",
        "balanced",
        "--augmentation-name",
        augmentation_name,
        "--feature-metadata",
        *[str(path) for path in ORIGINAL_FEATURE_METADATA_BY_TYPE[feature]],
        "--augmented-feature-metadata",
        *[str(path) for path in augmented_metadata[feature]],
    ]
    if task == "longitudinal_tb_non_tb_8":
        command.extend(["--longitudinal-reps", "1", "2", "3", "4", "5"])
    if overwrite:
        command.append("--overwrite")
    return command


def run_full(augmentation_name: str) -> int:
    output_root = output_root_for(augmentation_name)
    log_dir = log_dir_for(augmentation_name)
    augmented_root = augmented_feature_root(augmentation_name)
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
            fieldnames=["task", "feature_type", "start", "end", "returncode"],
        )
        writer.writeheader()

    write(f"Started: {dt.datetime.now().isoformat()}")
    write(f"CWD: {PROJECT_ROOT}")
    write(f"Output root: {output_root}")
    write(f"Original feature root: {ORIGINAL_FEATURE_ROOT}")
    write(f"Augmented feature root: {augmented_root}")
    write(f"Augmentation: {augmentation_name}")
    write("Split policy: train=original+augmented, val/test=original-only")
    write("Class weighting: balanced")
    write(f"Tasks: {' '.join(TASKS)}")
    write(f"Features: {' '.join(FEATURES)}")
    write(f"Models: {' '.join(MODELS)}")

    first = True
    for task in TASKS:
        for feature in FEATURES:
            command = command_for(augmentation_name, task, feature, overwrite=not first)
            first = False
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
                    fieldnames=["task", "feature_type", "start", "end", "returncode"],
                )
                writer.writerow(
                    {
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
