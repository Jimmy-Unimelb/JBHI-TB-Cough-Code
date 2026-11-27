#!/usr/bin/env python
"""Create transfer ROC curves for selected TB/non-TB MLP models."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.tb_transfer_roc import (  # noqa: E402
    FOLDS,
    build_roc_tables,
    combine_fold_aware_predictions,
    combine_mean_ensemble_predictions,
    plot_transfer_roc,
)
from src.models.mlp import predict_mlp_probability  # noqa: E402


TBSCREEN_ROOT = Path(
    os.environ.get("TBSCREEN_CODEX_ROOT", "data/tbscreen")
)
DEFAULT_OUTPUT_DIR = Path(
    os.environ.get(
        "TB_DREAM_FIGURE_OUTPUT_DIR",
        "outputs/figures/tb_transfer_roc",
    )
)
DEFAULT_RUN_ROOT = (
    PROJECT_ROOT
    / "7.TB classification"
    / "tb_non_tb_classification_class_weight_balanced"
)
DEFAULT_FOLD_TABLE = (
    PROJECT_ROOT / "2.Participant Splitting&Resample" / "T1_participant_folds.csv"
)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    root: Path
    feature_type: str
    source_cough_type: str


@dataclass(frozen=True)
class TargetSpec:
    key: str
    label: str
    path: Path
    project_root: Path
    feature_type: str
    cohort: str
    cough_type: str


@dataclass(frozen=True)
class TransferSpec:
    model_key: str
    target_key: str
    mode: str


def _model_specs(run_root: Path) -> dict[str, ModelSpec]:
    return {
        "S_HC": ModelSpec(
            key="S_HC",
            label="S-HC MLP",
            root=run_root / "solicited_tb_non_tb_8" / "handcrafted" / "mlp",
            feature_type="handcrafted",
            source_cough_type="solicited",
        ),
        "S_W2V": ModelSpec(
            key="S_W2V",
            label="S-wav2vec MLP",
            root=run_root / "solicited_tb_non_tb_8" / "wav2vec" / "mlp",
            feature_type="wav2vec",
            source_cough_type="solicited",
        ),
        "L01_HC": ModelSpec(
            key="L01_HC",
            label="L-rep01-HC MLP",
            root=(
                run_root
                / "longitudinal_tb_non_tb_8"
                / "rep_01"
                / "handcrafted"
                / "mlp"
            ),
            feature_type="handcrafted",
            source_cough_type="longitudinal",
        ),
        "L04_W2V": ModelSpec(
            key="L04_W2V",
            label="L-rep04-wav2vec MLP",
            root=(
                run_root
                / "longitudinal_tb_non_tb_8"
                / "rep_04"
                / "wav2vec"
                / "mlp"
            ),
            feature_type="wav2vec",
            source_cough_type="longitudinal",
        ),
    }


def _target_specs() -> dict[str, TargetSpec]:
    return {
        "DREAM_S_HC": TargetSpec(
            key="DREAM_S_HC",
            label="DREAM-S",
            path=PROJECT_ROOT / "features/Handcrafted/solicited_handcrafted_features.csv",
            project_root=PROJECT_ROOT,
            feature_type="handcrafted",
            cohort="TB DREAM",
            cough_type="solicited",
        ),
        "DREAM_L_HC": TargetSpec(
            key="DREAM_L_HC",
            label="DREAM-L",
            path=PROJECT_ROOT / "features/Handcrafted/longitudinal_handcrafted_features.csv",
            project_root=PROJECT_ROOT,
            feature_type="handcrafted",
            cohort="TB DREAM",
            cough_type="longitudinal",
        ),
        "TBSCREEN_S_HC": TargetSpec(
            key="TBSCREEN_S_HC",
            label="TBScreen-S",
            path=TBSCREEN_ROOT / "features/Handcrafted/solicited_handcrafted_features.csv",
            project_root=TBSCREEN_ROOT,
            feature_type="handcrafted",
            cohort="TBScreen",
            cough_type="solicited",
        ),
        "TBSCREEN_L_HC": TargetSpec(
            key="TBSCREEN_L_HC",
            label="TBScreen-L",
            path=TBSCREEN_ROOT / "features/Handcrafted/longitudinal_handcrafted_features.csv",
            project_root=TBSCREEN_ROOT,
            feature_type="handcrafted",
            cohort="TBScreen",
            cough_type="longitudinal",
        ),
        "DREAM_S_W2V": TargetSpec(
            key="DREAM_S_W2V",
            label="DREAM-S",
            path=PROJECT_ROOT / "features/wav2vec/solicited_wav2vec.xlsx",
            project_root=PROJECT_ROOT,
            feature_type="wav2vec",
            cohort="TB DREAM",
            cough_type="solicited",
        ),
        "DREAM_L_W2V": TargetSpec(
            key="DREAM_L_W2V",
            label="DREAM-L",
            path=PROJECT_ROOT / "features/wav2vec/longitudinal_wav2vec.xlsx",
            project_root=PROJECT_ROOT,
            feature_type="wav2vec",
            cohort="TB DREAM",
            cough_type="longitudinal",
        ),
        "TBSCREEN_S_W2V": TargetSpec(
            key="TBSCREEN_S_W2V",
            label="TBScreen-S",
            path=TBSCREEN_ROOT / "features/wav2vec/solicited_wav2vec.xlsx",
            project_root=TBSCREEN_ROOT,
            feature_type="wav2vec",
            cohort="TBScreen",
            cough_type="solicited",
        ),
        "TBSCREEN_L_W2V": TargetSpec(
            key="TBSCREEN_L_W2V",
            label="TBScreen-L",
            path=TBSCREEN_ROOT / "features/wav2vec/longitudinal_wav2vec.xlsx",
            project_root=TBSCREEN_ROOT,
            feature_type="wav2vec",
            cohort="TBScreen",
            cough_type="longitudinal",
        ),
    }


def _transfer_specs() -> list[TransferSpec]:
    return [
        TransferSpec("S_HC", "DREAM_L_HC", "fold_aware"),
        TransferSpec("S_HC", "TBSCREEN_S_HC", "mean_5fold"),
        TransferSpec("S_HC", "TBSCREEN_L_HC", "mean_5fold"),
        TransferSpec("S_W2V", "DREAM_L_W2V", "fold_aware"),
        TransferSpec("S_W2V", "TBSCREEN_S_W2V", "mean_5fold"),
        TransferSpec("S_W2V", "TBSCREEN_L_W2V", "mean_5fold"),
        TransferSpec("L01_HC", "DREAM_S_HC", "fold_aware"),
        TransferSpec("L01_HC", "TBSCREEN_S_HC", "mean_5fold"),
        TransferSpec("L01_HC", "TBSCREEN_L_HC", "mean_5fold"),
        TransferSpec("L04_W2V", "DREAM_S_W2V", "fold_aware"),
        TransferSpec("L04_W2V", "TBSCREEN_S_W2V", "mean_5fold"),
        TransferSpec("L04_W2V", "TBSCREEN_L_W2V", "mean_5fold"),
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot 12 selected TB/non-TB MLP transfer ROC curves.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--fold-table", type=Path, default=DEFAULT_FOLD_TABLE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--output-prefix",
        default="tb_non_tb_transfer_mlp",
        help="Prefix for CSV and figure outputs.",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["png", "svg", "pdf"],
        choices=["png", "svg", "pdf"],
        help="Figure formats to write.",
    )
    parser.add_argument(
        "--row-limit",
        type=int,
        default=None,
        help="Optional deterministic per-target row limit for validation runs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8192,
        help="Rows per prediction batch.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute predictions and print summaries without writing outputs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow existing output files to be overwritten.",
    )
    return parser


def _read_feature_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Feature file not found: {path}")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported feature file type: {path}")


def _limit_rows(table: pd.DataFrame, row_limit: int | None) -> pd.DataFrame:
    if row_limit is None or len(table) <= row_limit:
        return table.reset_index(drop=True)
    if "label" not in table.columns:
        return table.sample(n=row_limit, random_state=76).reset_index(drop=True)
    parts = []
    sampled_indices = []
    labels = sorted(table["label"].dropna().unique().tolist())
    per_label = max(1, row_limit // max(1, len(labels)))
    for label in labels:
        group = table.loc[table["label"].eq(label)]
        n_rows = min(len(group), per_label)
        sample = group.sample(n=n_rows, random_state=76)
        parts.append(sample)
        sampled_indices.extend(sample.index.tolist())
    sampled = pd.concat(parts, ignore_index=True)
    if len(sampled) < row_limit:
        remaining = table.drop(sampled_indices, errors="ignore")
        if len(remaining) > 0:
            sampled = pd.concat(
                [
                    sampled,
                    remaining.sample(
                        n=min(row_limit - len(sampled), len(remaining)),
                        random_state=76,
                    ),
                ],
                ignore_index=True,
            )
    return sampled.reset_index(drop=True)


def _load_target_table(
    target: TargetSpec,
    *,
    fold_table: pd.DataFrame,
    needs_fold: bool,
    row_limit: int | None,
) -> pd.DataFrame:
    table = _read_feature_table(target.path)
    table = _limit_rows(table, row_limit)
    if needs_fold:
        table = table.merge(fold_table, on="ID", how="left", validate="many_to_one")
    return table.reset_index(drop=True)


def _resolve_embedding_path(path_value: object, *, project_root: Path) -> Path:
    if not isinstance(path_value, (str, Path)) or not str(path_value).strip():
        raise ValueError("Missing embedding_path value")
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path


def _load_artifacts(model: ModelSpec) -> dict[int, tuple[object, object, list[str]]]:
    artifacts = {}
    for fold in FOLDS:
        fold_root = model.root / f"outer_fold_{fold}"
        model_path = fold_root / "model.joblib"
        scaler_path = fold_root / "scaler.joblib"
        metadata_path = fold_root / "metadata.json"
        for path in [model_path, scaler_path, metadata_path]:
            if not path.is_file():
                raise FileNotFoundError(f"Required model artifact not found: {path}")
        metadata = json.loads(metadata_path.read_text())
        scaler_metadata = metadata["scaler_policy"]["scaler_metadata"]
        feature_names = list(scaler_metadata["feature_names"])
        artifacts[fold] = (
            joblib.load(model_path),
            joblib.load(scaler_path),
            feature_names,
        )
    return artifacts


def _batch_matrix(
    batch: pd.DataFrame,
    *,
    target: TargetSpec,
    feature_names: Sequence[str],
) -> np.ndarray:
    if target.feature_type == "handcrafted":
        missing = [name for name in feature_names if name not in batch.columns]
        if missing:
            raise ValueError(f"Handcrafted target is missing features: {missing[:5]}")
        X = batch[list(feature_names)].apply(pd.to_numeric, errors="coerce").to_numpy(
            dtype=float
        )
    elif target.feature_type == "wav2vec":
        vectors = []
        for path_value in batch["embedding_path"]:
            path = _resolve_embedding_path(path_value, project_root=target.project_root)
            if not path.is_file():
                raise FileNotFoundError(f"Embedding file not found: {path}")
            vector = np.load(path)
            vectors.append(np.asarray(vector, dtype=float))
        X = np.vstack(vectors)
    else:
        raise ValueError(f"Unsupported feature type: {target.feature_type}")
    if X.shape[1] != len(feature_names):
        raise ValueError(
            f"Feature dimension mismatch for {target.key}: "
            f"{X.shape[1]} != {len(feature_names)}"
        )
    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite feature values in target: {target.key}")
    return X


def _predict_model(model_artifact: object, X: np.ndarray) -> np.ndarray:
    if hasattr(model_artifact, "model"):
        return predict_mlp_probability(model_artifact.model, X)
    if hasattr(model_artifact, "predict_proba"):
        return model_artifact.predict_proba(X)[:, 1]
    if hasattr(model_artifact, "decision_function"):
        scores = model_artifact.decision_function(X)
        return 1.0 / (1.0 + np.exp(-scores))
    raise TypeError(f"Unsupported model artifact type: {type(model_artifact)}")


def _predict_folds(
    table: pd.DataFrame,
    *,
    target: TargetSpec,
    artifacts: dict[int, tuple[object, object, list[str]]],
    batch_size: int,
) -> dict[int, np.ndarray]:
    predictions = {fold: np.empty(len(table), dtype=float) for fold in FOLDS}
    for start in range(0, len(table), batch_size):
        stop = min(start + batch_size, len(table))
        batch = table.iloc[start:stop]
        first_feature_names = artifacts[FOLDS[0]][2]
        X = _batch_matrix(batch, target=target, feature_names=first_feature_names)
        for fold in FOLDS:
            model_artifact, scaler, feature_names = artifacts[fold]
            if list(feature_names) != list(first_feature_names):
                raise ValueError(
                    f"Feature names differ across folds for target {target.key}"
                )
            predictions[fold][start:stop] = _predict_model(
                model_artifact,
                scaler.transform(X),
            )
    return predictions


def _add_display_columns(
    predictions: pd.DataFrame,
    *,
    model: ModelSpec,
    target: TargetSpec,
    mode: str,
) -> pd.DataFrame:
    enriched = predictions.copy()
    enriched["source_model_label"] = model.label
    enriched["source_feature_type"] = model.feature_type
    enriched["source_cough_type"] = model.source_cough_type
    enriched["target_label"] = target.label
    enriched["target_cohort"] = target.cohort
    enriched["target_cough_type"] = target.cough_type
    enriched["transfer_mode"] = mode
    return enriched


def run_transfer_roc(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    models = _model_specs(args.run_root)
    targets = _target_specs()
    fold_table = pd.read_csv(args.fold_table)
    if sorted(fold_table.columns.tolist()) != ["ID", "fold"]:
        raise ValueError("--fold-table must contain exactly ID and fold columns")

    target_cache = {}
    artifact_cache = {}
    prediction_frames = []
    for spec in _transfer_specs():
        model = models[spec.model_key]
        target = targets[spec.target_key]
        if model.feature_type != target.feature_type:
            raise ValueError(f"Feature type mismatch: {model.key} -> {target.key}")
        cache_key = (target.key, spec.mode == "fold_aware")
        if cache_key not in target_cache:
            target_cache[cache_key] = _load_target_table(
                target,
                fold_table=fold_table,
                needs_fold=spec.mode == "fold_aware",
                row_limit=args.row_limit,
            )
        if model.key not in artifact_cache:
            artifact_cache[model.key] = _load_artifacts(model)
        table = target_cache[cache_key]
        fold_predictions = _predict_folds(
            table,
            target=target,
            artifacts=artifact_cache[model.key],
            batch_size=args.batch_size,
        )
        source_series = model.key
        if spec.mode == "fold_aware":
            combined = combine_fold_aware_predictions(
                table,
                fold_predictions,
                source_series=source_series,
                target_dataset=target.key,
            )
        elif spec.mode == "mean_5fold":
            combined = combine_mean_ensemble_predictions(
                table,
                fold_predictions,
                source_series=source_series,
                target_dataset=target.key,
            )
        else:
            raise ValueError(f"Unsupported transfer mode: {spec.mode}")
        prediction_frames.append(
            _add_display_columns(
                combined,
                model=model,
                target=target,
                mode=spec.mode,
            )
        )
    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary, roc_source = build_roc_tables(predictions)
    display_columns = [
        "source_model_label",
        "source_feature_type",
        "source_cough_type",
        "target_label",
        "target_cohort",
        "target_cough_type",
        "transfer_mode",
    ]
    display = predictions[
        ["source_series", "target_dataset", *display_columns]
    ].drop_duplicates()
    summary = summary.merge(display, on=["source_series", "target_dataset"], how="left")
    roc_source = roc_source.merge(
        display,
        on=["source_series", "target_dataset"],
        how="left",
    )
    return predictions, summary, roc_source


def _write_outputs(
    *,
    predictions: pd.DataFrame,
    summary: pd.DataFrame,
    roc_source: pd.DataFrame,
    args: argparse.Namespace,
) -> list[Path]:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        output_dir / f"{args.output_prefix}_predictions.csv",
        output_dir / f"{args.output_prefix}_roc_curve_summary.csv",
        output_dir / f"{args.output_prefix}_roc_curve_source.csv",
    ]
    figure_paths = [
        output_dir / f"{args.output_prefix}_roc_curves.{fmt}"
        for fmt in args.formats
    ]
    existing = [path for path in [*paths, *figure_paths] if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Output files already exist; pass --overwrite to replace: "
            + ", ".join(str(path) for path in existing)
        )
    predictions.to_csv(paths[0], index=False)
    summary.to_csv(paths[1], index=False)
    roc_source.to_csv(paths[2], index=False)
    written_figures = plot_transfer_roc(
        roc_source,
        summary,
        output_dir / f"{args.output_prefix}_roc_curves",
        formats=args.formats,
    )
    return [*paths, *written_figures]


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        predictions, summary, roc_source = run_transfer_roc(args)
        print("Transfer ROC series:", len(summary))
        print(summary.to_string(index=False))
        print("Prediction rows:", len(predictions))
        print("ROC source rows:", len(roc_source))
        if not args.dry_run:
            written = _write_outputs(
                predictions=predictions,
                summary=summary,
                roc_source=roc_source,
                args=args,
            )
            print("Written outputs:")
            for path in written:
                print(path)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
