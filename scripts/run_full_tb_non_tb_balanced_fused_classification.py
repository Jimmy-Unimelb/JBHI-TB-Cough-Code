#!/usr/bin/env python
"""Run class-weight-balanced TB/non-TB fused feature classification jobs."""

from __future__ import annotations

import csv
import datetime as dt
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = (
    PROJECT_ROOT
    / "7.TB classification"
    / "tb_non_tb_classification_class_weight_balanced_fused"
)
LOG_DIR = (
    PROJECT_ROOT
    / "7.TB classification"
    / "tb_non_tb_classification_class_weight_balanced_fused_full_run_logs"
)
TASKS = [
    "solicited_tb_non_tb_8",
    "longitudinal_tb_non_tb_8",
    "longitudinal_tb_non_tb_272",
]
FEATURES = [
    "wav2vec_handcrafted",
    "hubert_handcrafted",
    "whisper_handcrafted",
]
MODELS = ["lr", "linear_svm", "lightgbm", "mlp"]


def _command_for(task: str, feature: str, overwrite: bool) -> list[str]:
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
        str(OUTPUT_ROOT),
        "--class-weighting",
        "balanced",
    ]
    if task == "longitudinal_tb_non_tb_8":
        command.extend(["--longitudinal-reps", "1", "2", "3", "4", "5"])
    if overwrite:
        command.append("--overwrite")
    return command


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_log = LOG_DIR / f"full_run_{run_id}.log"
    status_path = LOG_DIR / f"status_{run_id}.csv"
    commands_path = LOG_DIR / f"commands_{run_id}.txt"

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
    write(f"Output root: {OUTPUT_ROOT}")
    write("Class weighting: balanced")
    write(f"Tasks: {' '.join(TASKS)}")
    write(f"Features: {' '.join(FEATURES)}")
    write(f"Models: {' '.join(MODELS)}")

    first = True
    for task in TASKS:
        for feature in FEATURES:
            command = _command_for(task, feature, overwrite=not first)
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


if __name__ == "__main__":
    raise SystemExit(main())
