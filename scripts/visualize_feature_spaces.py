"""Visualize selected cough feature spaces and MLP activations.

The default configuration uses the active/passive classification sampling set:
542 participants, at most 8 active and 8 passive coughs per participant.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.feature_visualization import (
    DEFAULT_COLOR_BY,
    DEFAULT_SELECTED_ACTIVATION_MODEL,
    DEFAULT_SELECTED_RAW_MODELS,
    RANDOM_STATE,
    load_activation_test_folds,
    load_raw_embedding_input,
    load_raw_handcrafted_input,
    select_best_passive_reps,
    select_test_metadata,
    validate_sampling_frame,
    visualize_one_feature_type,
)


# Configuration section: edit these paths if input files move.
HANDCRAFTED_FEATURE_FILES = [
    PROJECT_ROOT / "features/Handcrafted/longitudinal_handcrafted_features.csv",
    PROJECT_ROOT / "features/Handcrafted/solicited_handcrafted_features.csv",
]
EMBEDDING_METADATA_FILES = {
    "wav2vec": [
        PROJECT_ROOT / "features/wav2vec/longitudinal_wav2vec.xlsx",
        PROJECT_ROOT / "features/wav2vec/solicited_wav2vec.xlsx",
    ],
    "hubert": [
        PROJECT_ROOT / "features/HuBERT/longitudinal_hubert.xlsx",
        PROJECT_ROOT / "features/HuBERT/solicited_hubert.xlsx",
    ],
    "whisper": [
        PROJECT_ROOT / "features/Whisper/longitudinal_whisper.xlsx",
        PROJECT_ROOT / "features/Whisper/solicited_whisper.xlsx",
    ],
}
RAW_FEATURE_TYPES = ["handcrafted", "wav2vec", "hubert", "whisper"]
ACTIVATION_FEATURE_TYPES = ["handcrafted", "wav2vec", "hubert", "whisper"]
EXPECTED_PARTICIPANTS = 542
MAX_PER_SUBJECT_MODE = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create reproducible PCA/UMAP/t-SNE visualizations for selected raw "
            "cough features and MLP penultimate activations."
        )
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="Classification run root containing rep_level_summary.csv and artifacts.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for figures, coordinates, and logs.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["pca", "umap", "tsne"],
        choices=["pca", "umap", "tsne"],
        help="Projection methods to run.",
    )
    parser.add_argument(
        "--raw-feature-types",
        nargs="+",
        default=RAW_FEATURE_TYPES,
        choices=RAW_FEATURE_TYPES,
        help="Raw feature spaces to visualize.",
    )
    parser.add_argument(
        "--activation-feature-types",
        nargs="+",
        default=ACTIVATION_FEATURE_TYPES,
        choices=ACTIVATION_FEATURE_TYPES,
        help="MLP activation feature spaces to visualize.",
    )
    parser.add_argument(
        "--color-by",
        default=DEFAULT_COLOR_BY,
        help="Metadata column used for point colours.",
    )
    parser.add_argument(
        "--subsample-per-group",
        type=int,
        default=None,
        help=(
            "Optional deterministic stratified subsampling per colour group. "
            "Default uses all selected samples."
        ),
    )
    return parser.parse_args()


def _load_selected_test_metadata(
    run_root: Path,
    *,
    feature_type: str,
    model_name: str,
    passive_rep: int,
) -> pd.DataFrame:
    predictions_path = run_root / "all_test_predictions.csv"
    if not predictions_path.exists():
        raise FileNotFoundError(f"Missing pooled predictions: {predictions_path}")
    predictions = pd.read_csv(predictions_path)
    metadata = select_test_metadata(
        predictions,
        feature_type=feature_type,
        model_name=model_name,
        passive_rep=passive_rep,
    )
    validate_sampling_frame(
        metadata,
        expected_participants=EXPECTED_PARTICIPANTS,
        max_per_subject_mode=MAX_PER_SUBJECT_MODE,
    )
    return metadata


def build_visualization_inputs(
    run_root: Path,
    *,
    raw_feature_types: list[str],
    activation_feature_types: list[str],
) -> list:
    summary_path = run_root / "rep_level_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing rep-level summary: {summary_path}")
    rep_summary = pd.read_csv(summary_path)
    selected_raw_reps = select_best_passive_reps(
        rep_summary,
        DEFAULT_SELECTED_RAW_MODELS,
    )
    selected_activation_reps = select_best_passive_reps(
        rep_summary,
        {
            feature_type: DEFAULT_SELECTED_ACTIVATION_MODEL
            for feature_type in ACTIVATION_FEATURE_TYPES
        },
    )

    items = []
    raw_metadata_by_feature = {}
    for feature_type in raw_feature_types:
        model_name = DEFAULT_SELECTED_RAW_MODELS[feature_type]
        passive_rep = selected_raw_reps[(feature_type, model_name)]
        raw_metadata_by_feature[feature_type] = _load_selected_test_metadata(
            run_root,
            feature_type=feature_type,
            model_name=model_name,
            passive_rep=passive_rep,
        )

    if "handcrafted" in raw_feature_types:
        handcrafted = load_raw_handcrafted_input(
            HANDCRAFTED_FEATURE_FILES,
            raw_metadata_by_feature["handcrafted"],
        )
        handcrafted.feature_name = "raw_handcrafted"
        handcrafted.feature_kind = "handcrafted"
        items.append(handcrafted)

    for feature_type in ["wav2vec", "hubert", "whisper"]:
        if feature_type not in raw_feature_types:
            continue
        item = load_raw_embedding_input(
            feature_type,
            EMBEDDING_METADATA_FILES[feature_type],
            raw_metadata_by_feature[feature_type],
            project_root=PROJECT_ROOT,
        )
        item.feature_name = f"raw_{feature_type}"
        item.feature_kind = "embedding"
        items.append(item)

    for feature_type, passive_rep in {
        feature_type: selected_activation_reps[
            (feature_type, DEFAULT_SELECTED_ACTIVATION_MODEL)
        ]
        for feature_type in activation_feature_types
    }.items():
        item = load_activation_test_folds(
            run_root,
            feature_type=feature_type,
            passive_rep=passive_rep,
        )
        validate_sampling_frame(
            item.metadata,
            expected_participants=EXPECTED_PARTICIPANTS,
            max_per_subject_mode=MAX_PER_SUBJECT_MODE,
        )
        items.append(item)
    return items


def main() -> None:
    args = parse_args()
    np.random.seed(RANDOM_STATE)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "visualization_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    items = build_visualization_inputs(
        args.run_root,
        raw_feature_types=args.raw_feature_types,
        activation_feature_types=args.activation_feature_types,
    )
    selected_names = {
        *(f"raw_{name}" for name in args.raw_feature_types),
        *(f"activation_{name}_mlp" for name in args.activation_feature_types),
    }
    for item in items:
        if item.feature_name not in selected_names:
            continue
        print(
            f"{item.feature_name}: original shape {item.X.shape}, "
            f"metadata rows {len(item.metadata)}"
        )
        records = visualize_one_feature_type(
            item,
            output_dir=args.output_dir,
            methods=args.methods,
            color_by=args.color_by,
            log_path=log_path,
            subsample_per_group=args.subsample_per_group,
        )
        for record in records:
            print(
                f"  {record['method']}: saved "
                f"{record['coordinate_path']} and {len(record['figure_paths'])} figures"
            )
    print(f"Log saved to {log_path}")


if __name__ == "__main__":
    main()
