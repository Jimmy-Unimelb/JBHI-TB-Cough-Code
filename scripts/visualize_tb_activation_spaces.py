#!/usr/bin/env python3
"""Select held-out HC-MLP cough activations and render the Figure 8 t-SNE panels."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import feature_visualization as vis


def select_fold(run_root: Path, mode: str) -> Path:
    """Choose the best event-AUC replicate and then its best outer fold."""
    task = run_root / f"{mode}_tb_non_tb_8"
    roots = sorted(task.glob("rep_*/handcrafted/mlp")) if mode == "longitudinal" else [task / "handcrafted/mlp"]
    if len(roots) != (5 if mode == "longitudinal" else 1):
        raise ValueError(f"Unexpected number of {mode} replicates under {task}")

    replicates = []
    for model_root in roots:
        replicate = int(model_root.parent.parent.name.removeprefix("rep_")) if mode == "longitudinal" else 0
        predictions = sorted(model_root.glob("outer_fold_*/test_predictions.csv"))
        if len(predictions) != 5:
            raise ValueError(f"Expected five outer folds under {model_root}")

        frames, folds = [], []
        for path in predictions:
            fold = int(path.parent.name.removeprefix("outer_fold_"))
            frame = pd.read_csv(path, dtype={"ID": str})
            if not frame["split"].eq("test").all():
                raise ValueError("Expected only outer-test predictions")
            score = roc_auc_score(frame["y_true"], frame["p_hat"])
            frames.append(frame)
            folds.append((score, fold, path.parent))

        pooled = pd.concat(frames, ignore_index=True)
        if pooled.duplicated(["ID", "event_stem"]).any() or pooled.groupby("ID").outer_test_fold.nunique().max() != 1:
            raise ValueError("Duplicate events or participants shared across test folds")
        pooled_score = roc_auc_score(pooled["y_true"], pooled["p_hat"])
        replicates.append((pooled_score, replicate, folds))

    _, _, best_folds = min(replicates, key=lambda row: (-row[0], row[1]))
    return min(best_folds, key=lambda row: (-row[0], row[1]))[2]


def read_test_activations(fold: Path) -> tuple[np.ndarray, pd.DataFrame]:
    with np.load(fold / "activations_test.npz", allow_pickle=False) as data:
        activations = data["activations"]
    metadata = pd.read_csv(fold / "activations_test_metadata.csv", dtype={"ID": str})
    predictions = pd.read_csv(fold / "test_predictions.csv", dtype={"ID": str})
    keys = ["ID", "event_stem", "y_true"]
    if activations.shape != (len(metadata), 64) or not np.isfinite(activations).all():
        raise ValueError("Expected a finite 64-dimensional activation per event")
    if not metadata[keys].equals(predictions[keys]) or not metadata["split"].eq("test").all():
        raise ValueError("Activation metadata does not align with outer-test predictions")
    if not np.allclose(metadata["p_hat"], predictions["p_hat"], rtol=0, atol=1e-12):
        raise ValueError("Activation and prediction probabilities differ")
    return activations, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    vis.COUGH_MODE_COLORS.update({"0": "#2F6FB3", "1": "#C94741"})
    vis.COUGH_MODE_DISPLAY_LABELS.update({"0": "non-TB", "1": "TB"})
    for mode in ("solicited", "longitudinal"):
        fold = select_fold(args.run_root, mode)
        activations, metadata = read_test_activations(fold)
        coordinates, _ = vis.run_projection(activations, feature_kind="activation", method="tsne")
        output_base = args.output_dir / mode / "tsne"
        for path in vis.plot_projection(
            coordinates, metadata, output_base=output_base,
            feature_name="activation_handcrafted_mlp", method="tsne", color_by="tb_status",
        ):
            print(path)


if __name__ == "__main__":
    main()
