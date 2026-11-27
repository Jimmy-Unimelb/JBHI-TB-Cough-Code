#!/usr/bin/env python
"""Run class-weight-balanced TB/non-TB clinical feature fusion jobs."""

from __future__ import annotations

import csv
import datetime as dt
import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLINICAL_RUNS = {
    "full": PROJECT_ROOT
    / "7.TB classification"
    / "tb_non_tb_classification_class_weight_balanced_clinical_full",
    "external": PROJECT_ROOT
    / "7.TB classification"
    / "tb_non_tb_classification_class_weight_balanced_clinical_external",
}
DEFAULT_LOG_DIR = (
    PROJECT_ROOT
    / "7.TB classification"
    / "tb_non_tb_classification_class_weight_balanced_clinical_full_run_logs"
)
EXTERNAL_ONLY_LOG_DIR = (
    PROJECT_ROOT
    / "7.TB classification"
    / "tb_non_tb_classification_class_weight_balanced_clinical_external_run_logs"
)
TASKS = ["solicited_tb_non_tb_8", "longitudinal_tb_non_tb_8"]
FEATURES = [
    "handcrafted_clinical",
    "wav2vec_clinical",
    "hubert_clinical",
    "whisper_clinical",
]
MODELS = ["lr", "linear_svm", "lightgbm", "mlp"]


def _read_completed(status_path: Path) -> tuple[list[dict[str, str]], set[tuple[str, str, str]]]:
    rows: list[dict[str, str]] = []
    completed: set[tuple[str, str, str]] = set()
    with status_path.open(newline="", encoding="utf-8") as status_file:
        reader = csv.DictReader(status_file)
        for row in reader:
            rows.append(row)
            if row.get("returncode") == "0":
                completed.add(
                    (
                        row["clinical_feature_set"],
                        row["task"],
                        row["feature_type"],
                    )
                )
    return rows, completed


def _backup_incomplete_output(
    clinical_feature_set: str,
    task: str,
    feature: str,
    run_id: str,
) -> Path | None:
    output_root = CLINICAL_RUNS[clinical_feature_set]
    backup_root = output_root.parent / f"{output_root.name}_partial_backups" / run_id
    moved_any = False

    if task == "longitudinal_tb_non_tb_8":
        for rep in range(1, 6):
            source = output_root / task / f"rep_{rep:02d}" / feature
            if not source.exists():
                continue
            destination = backup_root / task / f"rep_{rep:02d}" / feature
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.rename(destination)
            moved_any = True
    else:
        source = output_root / task / feature
        if source.exists():
            destination = backup_root / task / feature
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.rename(destination)
            moved_any = True

    return backup_root if moved_any else None


def _command_for(
    clinical_feature_set: str,
    task: str,
    feature: str,
    overwrite: bool,
) -> list[str]:
    command = [
        sys.executable,
        "scripts/run_tb_non_tb_clinical_classification_pipeline.py",
        "--task",
        task,
        "--feature-type",
        feature,
        "--models",
        *MODELS,
        "--output-root",
        str(CLINICAL_RUNS[clinical_feature_set]),
        "--class-weighting",
        "balanced",
        "--clinical-feature-set",
        clinical_feature_set,
    ]
    if task == "longitudinal_tb_non_tb_8":
        command.extend(["--longitudinal-reps", "1", "2", "3", "4", "5"])
    if overwrite:
        command.append("--overwrite")
    return command


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume-status",
        type=Path,
        help="Existing cumulative status CSV to seed a resumed run.",
    )
    parser.add_argument(
        "--resume-clean-current",
        action="store_true",
        help="Move the first incomplete command output aside before rerunning it.",
    )
    parser.add_argument(
        "--clinical-feature-sets",
        nargs="+",
        choices=tuple(CLINICAL_RUNS),
        default=list(CLINICAL_RUNS),
        help="Clinical feature set output roots to run.",
    )
    args = parser.parse_args()

    log_dir = (
        EXTERNAL_ONLY_LOG_DIR
        if args.clinical_feature_sets == ["external"]
        else DEFAULT_LOG_DIR
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_log = log_dir / f"full_run_{run_id}.log"
    status_path = log_dir / f"status_{run_id}.csv"
    commands_path = log_dir / f"commands_{run_id}.txt"
    seed_rows: list[dict[str, str]] = []
    completed: set[tuple[str, str, str]] = set()

    if args.resume_status:
        seed_rows, completed = _read_completed(args.resume_status)

    def write(line: str = "") -> None:
        with run_log.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
        print(line, flush=True)

    status_fields = [
        "clinical_feature_set",
        "task",
        "feature_type",
        "start",
        "end",
        "returncode",
    ]
    with status_path.open("w", newline="", encoding="utf-8") as status_file:
        writer = csv.DictWriter(status_file, fieldnames=status_fields)
        writer.writeheader()
        writer.writerows(seed_rows)

    write(f"Started: {dt.datetime.now().isoformat()}")
    if args.resume_status:
        write(f"Resume status: {args.resume_status}")
        write(f"Seeded completed commands: {len(completed)}")
    write(f"CWD: {PROJECT_ROOT}")
    write("Class weighting: balanced")
    write(f"Clinical feature sets: {' '.join(args.clinical_feature_sets)}")
    for clinical_feature_set in args.clinical_feature_sets:
        output_root = CLINICAL_RUNS[clinical_feature_set]
        write(f"Output root ({clinical_feature_set}): {output_root}")
    write(f"Tasks: {' '.join(TASKS)}")
    write(f"Features: {' '.join(FEATURES)}")
    write(f"Models: {' '.join(MODELS)}")

    for clinical_feature_set in args.clinical_feature_sets:
        first_for_output_root = True
        for task in TASKS:
            for feature in FEATURES:
                command_key = (clinical_feature_set, task, feature)
                if command_key in completed:
                    first_for_output_root = False
                    write("=" * 60)
                    write(
                        "Skipping completed command: "
                        f"{clinical_feature_set} / {task} / {feature}"
                    )
                    continue
                if args.resume_clean_current:
                    backup_root = _backup_incomplete_output(
                        clinical_feature_set,
                        task,
                        feature,
                        run_id,
                    )
                    if backup_root:
                        write(
                            "Moved incomplete output before resume to: "
                            f"{backup_root}"
                        )
                    args.resume_clean_current = False
                command = _command_for(
                    clinical_feature_set,
                    task,
                    feature,
                    overwrite=not first_for_output_root,
                )
                first_for_output_root = False
                start = dt.datetime.now()
                with commands_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        " ".join(subprocess.list2cmdline([part]) for part in command)
                        + "\n"
                    )
                write("=" * 60)
                write(f"Command started: {start.isoformat()}")
                write(f"Clinical feature set: {clinical_feature_set}")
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
                with status_path.open(
                    "a",
                    newline="",
                    encoding="utf-8",
                ) as status_file:
                    writer = csv.DictWriter(status_file, fieldnames=status_fields)
                    writer.writerow(
                        {
                            "clinical_feature_set": clinical_feature_set,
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
