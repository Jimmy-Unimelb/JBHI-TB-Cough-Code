#!/usr/bin/env python
"""Run class-weight-balanced TB/non-TB longitudinal K sweeps with five reps."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import subprocess
import sys
from pathlib import Path


LOG_DIR = Path("outputs/longitudinal_k_sweep_logs")
OUT_ROOT = Path("outputs/tb_non_tb_classification")
SPLIT_DIR = Path("2.Participant Splitting&Resample")
K_VALUES = (50, 100, 150, 200, 250, 272)
REPS = (1, 2, 3, 4, 5)
FEATURES = ("handcrafted", "wav2vec", "hubert", "whisper")
MODELS = ("lr", "linear_svm", "lightgbm", "mlp")
EXPECTED_SELECTED_MODELS_PER_REP_FEATURE = 20


def task_name(k: int) -> str:
    return f"longitudinal_tb_non_tb_{k}"


def sample_path(k: int, rep: int, split_dir: Path = SPLIT_DIR) -> Path:
    return split_dir / f"lo_paired_{k}_rep{rep:02d}.xlsx"


def feature_root(k: int, rep: int, feature: str, output_root: Path = OUT_ROOT) -> Path:
    return output_root / task_name(k) / f"rep_{rep:02d}" / feature


def completed(k: int, feature: str, output_root: Path = OUT_ROOT) -> bool:
    checks = (
        "metrics.csv",
        "test_predictions.csv",
        "val_predictions.csv",
        "metadata.json",
    )
    for rep in REPS:
        root = feature_root(k, rep, feature, output_root)
        if not root.is_dir():
            return False
        if not all(
            len(list(root.glob(f"*/outer_fold_*/{filename}")))
            == EXPECTED_SELECTED_MODELS_PER_REP_FEATURE
            for filename in checks
        ):
            return False
    return True


def command_for(
    k: int,
    feature: str,
    *,
    split_dir: Path = SPLIT_DIR,
    output_root: Path = OUT_ROOT,
    participant_folds: Path | None = None,
) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve().with_name("run_tb_non_tb_classification_pipeline.py")),
        "--task",
        task_name(k),
        "--feature-type",
        feature,
        "--models",
        *MODELS,
        "--longitudinal-reps",
        *[str(rep) for rep in REPS],
        "--longitudinal-inputs",
        *[str(sample_path(k, rep, split_dir)) for rep in REPS],
        "--output-root",
        str(output_root),
        "--class-weighting",
        "balanced",
        "--overwrite",
    ]
    if participant_folds is not None:
        command.extend(["--participant-folds", str(participant_folds)])
    return command


def append_status(
    writer: csv.DictWriter,
    *,
    k: int,
    feature: str,
    start: str,
    end: str,
    returncode: int,
    status: str,
) -> None:
    writer.writerow(
        {
            "k": k,
            "task": task_name(k),
            "feature_type": feature,
            "start": start,
            "end": end,
            "returncode": returncode,
            "status": status,
        }
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--participant-folds", type=Path,
                        help="C1 fold CSV, defaulting to T1_participant_folds.csv under --split-dir")
    parser.add_argument("--output-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args(argv)
    participant_folds = args.participant_folds or args.split_dir / "T1_participant_folds.csv"
    required_paths = [participant_folds, *[
        sample_path(k, rep, args.split_dir) for k in K_VALUES for rep in REPS
    ]]
    for path in required_paths:
        if not path.is_file():
            parser.error(f"Missing required sweep input: {path}")

    args.log_dir.mkdir(parents=True, exist_ok=True)
    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_log = args.log_dir / f"longitudinal_k_sweep_{run_id}.log"
    status_path = args.log_dir / f"status_{run_id}.csv"
    commands_path = args.log_dir / f"commands_{run_id}.txt"

    def write(line: str = "") -> None:
        with run_log.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        print(line, flush=True)

    with status_path.open("w", newline="", encoding="utf-8") as status_file:
        writer = csv.DictWriter(
            status_file,
            fieldnames=[
                "k",
                "task",
                "feature_type",
                "start",
                "end",
                "returncode",
                "status",
            ],
        )
        writer.writeheader()

    write(f"Started: {dt.datetime.now().isoformat()}")
    write(f"CWD: {Path.cwd()}")
    write(f"Output root: {args.output_root}")
    write("Class weighting: balanced")
    write(f"K values: {' '.join(str(k) for k in K_VALUES)}")
    write(f"Features: {' '.join(FEATURES)}")
    write(f"Models: {' '.join(MODELS)}")

    with status_path.open("a", newline="", encoding="utf-8") as status_file:
        writer = csv.DictWriter(
            status_file,
            fieldnames=[
                "k",
                "task",
                "feature_type",
                "start",
                "end",
                "returncode",
                "status",
            ],
        )
        for k in K_VALUES:
            for feature in FEATURES:
                if completed(k, feature, args.output_root):
                    now = dt.datetime.now().isoformat()
                    write("=" * 60)
                    write(f"Skipping complete job: K={k} feature={feature}")
                    append_status(
                        writer,
                        k=k,
                        feature=feature,
                        start=now,
                        end=now,
                        returncode=0,
                        status="skipped_complete",
                    )
                    status_file.flush()
                    continue

                cmd = command_for(
                    k, feature,
                    split_dir=args.split_dir,
                    output_root=args.output_root,
                    participant_folds=participant_folds,
                )
                with commands_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        " ".join(subprocess.list2cmdline([part]) for part in cmd)
                        + "\n"
                    )
                start = dt.datetime.now()
                write("=" * 60)
                write(f"Command started: {start.isoformat()}")
                write(f"K: {k}")
                write(f"Feature: {feature}")
                write("Command: " + subprocess.list2cmdline(cmd))
                process = subprocess.Popen(
                    cmd,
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
                append_status(
                    writer,
                    k=k,
                    feature=feature,
                    start=start.isoformat(),
                    end=end.isoformat(),
                    returncode=returncode,
                    status="finished",
                )
                status_file.flush()
                write(f"Command finished: {end.isoformat()} returncode={returncode}")
                if returncode != 0:
                    write("Stopping sweep after failed command.")
                    return returncode

    write("=" * 60)
    write(f"Sweep completed: {dt.datetime.now().isoformat()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
