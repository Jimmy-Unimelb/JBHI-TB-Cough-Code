from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import infer_tb_non_tb_fused_features as fused
from scripts.infer_tb_non_tb_fused_features import (
    CLINICAL_FEATURE_SETS,
    DEFAULT_T3_CLINICAL,
    DEFAULT_TBSCREEN_FEATURE_ROOT,
    GROUPABLE_FEATURE_TYPES,
    _matrix_feature_signature,
    apply_missing_clinical_policy,
    build_batch_work_items,
    build_fused_feature_matrix,
    build_replicate_prediction_tables,
    build_replicate_batch_work_items,
    clinical_baseline_path_for_cohort,
    collect_fused_setting_metrics_summary_paths,
    cohort_scope_for_setting,
    discover_model_roots,
    discover_replicate_model_groups,
    is_complete_model_root,
    parse_args,
    predict_model_groups_all_folds,
    replicate_virtual_model_root,
    read_clinical_features,
    run_batch_inference,
)


class ConstantProbabilityModel:
    def __init__(self, p_hat: float) -> None:
        self.p_hat = p_hat

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        positive = np.repeat(self.p_hat, len(matrix))
        return np.column_stack([1.0 - positive, positive])


class FoldArtifact:
    def __init__(self, p_hat: float, feature_names: tuple[str, ...]) -> None:
        self.model = ConstantProbabilityModel(p_hat)
        self.scaler = None
        self.feature_names = feature_names


class TbNonTbFusedFeatureInferenceTests(unittest.TestCase):
    def test_default_tbscreen_paths_are_publishable_placeholders(self) -> None:
        self.assertEqual(DEFAULT_TBSCREEN_FEATURE_ROOT, Path("data/tbscreen/features"))
        self.assertEqual(
            DEFAULT_T3_CLINICAL,
            Path("data/tbscreen/baseline_characteristics_aligned_to_T1.xlsx"),
        )

    def test_default_t3_clinical_baseline_uses_aligned_t1_schema_workbook(self) -> None:
        self.assertEqual(
            DEFAULT_T3_CLINICAL.name,
            "baseline_characteristics_aligned_to_T1.xlsx",
        )

    def test_external_clinical_feature_set_does_not_reference_extrapulmonary_prior_tb(self) -> None:
        self.assertNotIn("tb_prior_Extrapul", CLINICAL_FEATURE_SETS["external"])
        self.assertIn("tb_prior_Extrapul", CLINICAL_FEATURE_SETS["full"])

    def test_parse_args_defaults_to_not_saving_event_predictions(self) -> None:
        args = parse_args(["--model-root", "/tmp/model"])

        self.assertFalse(args.save_event_predictions)

    def test_cohort_scope_matches_setting_root_contract(self) -> None:
        self.assertEqual(
            cohort_scope_for_setting(
                Path(
                    "7.TB classification/"
                    "tb_non_tb_classification_class_weight_balanced_clinical_external"
                )
            ),
            ("T1", "T2", "T3"),
        )
        self.assertEqual(
            cohort_scope_for_setting(
                Path(
                    "7.TB classification/"
                    "tb_non_tb_classification_class_weight_balanced_clinical_full"
                )
            ),
            ("T1", "T2"),
        )
        self.assertEqual(
            cohort_scope_for_setting(
                Path(
                    "7.TB classification/"
                    "tb_non_tb_classification_class_weight_balanced_fused"
                )
            ),
            ("T1", "T2", "T3"),
        )

    def test_clinical_baseline_path_is_cohort_specific(self) -> None:
        self.assertEqual(
            clinical_baseline_path_for_cohort(
                "T1",
                clinical_baseline=Path("T1.xlsx"),
                t2_clinical_baseline=Path("T2.xlsx"),
                t3_clinical_baseline=Path("T3.csv"),
            ),
            Path("T1.xlsx"),
        )
        self.assertEqual(
            clinical_baseline_path_for_cohort(
                "T2",
                clinical_baseline=Path("T1.xlsx"),
                t2_clinical_baseline=Path("T2.xlsx"),
                t3_clinical_baseline=Path("T3.csv"),
            ),
            Path("T2.xlsx"),
        )
        self.assertEqual(
            clinical_baseline_path_for_cohort(
                "T3",
                clinical_baseline=Path("T1.xlsx"),
                t2_clinical_baseline=Path("T2.xlsx"),
                t3_clinical_baseline=Path("T3.csv"),
            ),
            Path("T3.csv"),
        )

    def test_read_clinical_features_encodes_and_prefixes_external_columns(self) -> None:
        source = pd.DataFrame(
            {
                "ID": ["A", "B"],
                "sex": ["Male", "Female"],
                "age": [20, 30],
                "reported_cough_dur": [1, 2],
                "tb_prior": ["No", "Yes"],
                "hemoptysis": ["No", "Yes"],
                "weight_loss": ["Yes", "No"],
                "smoke_lweek": ["No", "Yes"],
                "fever": ["No", "Yes"],
                "night_sweats": ["Yes", "No"],
            }
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "clinical.csv"
            source.to_csv(path, index=False)

            clinical = read_clinical_features(path, "external")

        expected_columns = [
            "ID",
            *[f"clinical__{column}" for column in CLINICAL_FEATURE_SETS["external"]],
        ]
        self.assertEqual(clinical.columns.tolist(), expected_columns)
        self.assertEqual(clinical.loc[0, "clinical__sex"], -1)
        self.assertEqual(clinical.loc[1, "clinical__sex"], 1)
        self.assertNotIn("clinical__tb_prior_Extrapul", clinical.columns)

    def test_read_clinical_features_rejects_missing_values(self) -> None:
        source = pd.DataFrame(
            {
                "ID": ["A"],
                "sex": ["Male"],
                "age": [20],
                "reported_cough_dur": [np.nan],
                "tb_prior": ["No"],
                "hemoptysis": ["No"],
                "weight_loss": ["Yes"],
                "smoke_lweek": ["No"],
                "fever": ["No"],
                "night_sweats": ["Yes"],
            }
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "clinical.csv"
            source.to_csv(path, index=False)

            with self.assertRaisesRegex(ValueError, "missing or non-numeric"):
                read_clinical_features(path, "external")

    def test_read_clinical_features_can_preserve_missing_values_for_drop_policy(self) -> None:
        source = pd.DataFrame(
            {
                "ID": ["A"],
                "sex": ["Male"],
                "age": [20],
                "reported_cough_dur": [np.nan],
                "tb_prior": ["No"],
                "hemoptysis": ["No"],
                "weight_loss": ["Yes"],
                "smoke_lweek": ["No"],
                "fever": ["No"],
                "night_sweats": ["Yes"],
            }
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "clinical.csv"
            source.to_csv(path, index=False)

            clinical = read_clinical_features(path, "external", allow_missing=True)

        self.assertTrue(pd.isna(clinical.loc[0, "clinical__reported_cough_dur"]))

    def test_apply_missing_clinical_policy_drop_records_missing_ids(self) -> None:
        target = pd.DataFrame(
            {
                "ID": ["A", "B", "B"],
                "clinical__sex": [1.0, np.nan, np.nan],
                "clinical__age": [20.0, 30.0, 30.0],
            }
        )
        missing_rows = []

        kept = apply_missing_clinical_policy(
            target,
            clinical_columns=["clinical__sex", "clinical__age"],
            cohort="T3",
            cough_mode="solicited",
            policy="drop",
            missing_rows=missing_rows,
        )

        self.assertEqual(kept["ID"].tolist(), ["A"])
        self.assertEqual(
            missing_rows,
            [
                {
                    "cohort": "T3",
                    "cough_mode": "solicited",
                    "ID": "B",
                    "issue": "missing_clinical_features_dropped",
                }
            ],
        )

    def test_read_clinical_features_filters_required_ids_before_duplicate_check(self) -> None:
        source = pd.DataFrame(
            {
                "ID": ["A", "B", "B"],
                "sex": ["Male", "Male", "Female"],
                "age": [20, 30, 31],
                "reported_cough_dur": [1, 2, 3],
                "tb_prior": ["No", "No", "Yes"],
                "hemoptysis": ["No", "No", "Yes"],
                "weight_loss": ["Yes", "No", "Yes"],
                "smoke_lweek": ["No", "No", "Yes"],
                "fever": ["No", "No", "Yes"],
                "night_sweats": ["Yes", "No", "Yes"],
            }
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "clinical.csv"
            source.to_csv(path, index=False)

            clinical = read_clinical_features(path, "external", required_ids=["A"])

        self.assertEqual(clinical["ID"].tolist(), ["A"])

    def test_build_handcrafted_clinical_matrix_uses_saved_feature_order(self) -> None:
        batch = pd.DataFrame(
            {
                "zcr_mean": [0.1, 0.2],
                "zcr_std": [0.3, 0.4],
                "clinical__sex": [-1, 1],
                "clinical__age": [20, 30],
            }
        )
        feature_names = (
            "zcr_mean",
            "zcr_std",
            "clinical__sex",
            "clinical__age",
        )

        matrix = build_fused_feature_matrix(
            batch,
            feature_type="handcrafted_clinical",
            feature_names=feature_names,
            feature_root=Path("/tmp/features"),
        )

        np.testing.assert_allclose(
            matrix,
            np.array([[0.1, 0.3, -1.0, 20.0], [0.2, 0.4, 1.0, 30.0]]),
        )

    def test_build_fused_embedding_handcrafted_matrix_loads_embedding_then_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            embedding_path = root / "a.npy"
            np.save(embedding_path, np.array([0.5, 0.6]))
            batch = pd.DataFrame(
                {
                    "embedding_path": [str(embedding_path)],
                    "zcr_mean": [0.1],
                    "zcr_std": [0.3],
                }
            )

            matrix = build_fused_feature_matrix(
                batch,
                feature_type="wav2vec_handcrafted",
                feature_names=("embedding_0", "embedding_1", "zcr_mean", "zcr_std"),
                feature_root=root,
            )

        np.testing.assert_allclose(matrix, np.array([[0.5, 0.6, 0.1, 0.3]]))

    def test_build_fused_embedding_handcrafted_matrix_handles_generic_lightgbm_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            embedding_path = root / "a.npy"
            np.save(embedding_path, np.array([0.5, 0.6]))
            batch = pd.DataFrame(
                {
                    "ID": ["A"],
                    "filename": ["a.wav"],
                    "embedding_path": [str(embedding_path)],
                    "zcr_mean": [0.1],
                    "zcr_std": [0.3],
                }
            )

            matrix = build_fused_feature_matrix(
                batch,
                feature_type="hubert_handcrafted",
                feature_names=("Column_0", "Column_1", "Column_2", "Column_3"),
                feature_root=root,
            )

        np.testing.assert_allclose(matrix, np.array([[0.5, 0.6, 0.1, 0.3]]))

    def test_generic_matrix_signature_matches_explicit_embedding_table_order(self) -> None:
        batch = pd.DataFrame(
            {
                "ID": ["A"],
                "filename": ["a.wav"],
                "embedding_path": ["a.npy"],
                "zcr_mean": [0.1],
                "zcr_std": [0.3],
            }
        )

        self.assertEqual(
            _matrix_feature_signature(
                batch,
                feature_type="hubert_handcrafted",
                feature_names=("Column_0", "Column_1", "Column_2", "Column_3"),
            ),
            ("embedding_0", "embedding_1", "zcr_mean", "zcr_std"),
        )

    def test_groupable_feature_types_include_all_fused_feature_layouts(self) -> None:
        self.assertEqual(GROUPABLE_FEATURE_TYPES, set(fused.FEATURE_DISPLAY))

    def test_build_batch_work_items_groups_four_models_by_feature_type(self) -> None:
        root = Path("/tmp/solicited_tb_non_tb_8")
        model_roots = [
            root / "hubert_handcrafted" / "lightgbm",
            root / "hubert_handcrafted" / "linear_svm",
            root / "hubert_handcrafted" / "logistic_regression",
            root / "hubert_handcrafted" / "mlp",
            root / "wav2vec_handcrafted" / "lightgbm",
            root / "wav2vec_handcrafted" / "linear_svm",
        ]

        self.assertEqual(
            build_batch_work_items(model_roots),
            [model_roots[:4], model_roots[4:]],
        )

    def test_build_replicate_batch_work_items_groups_logical_models_by_feature_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            task_root = Path(tmp_dir) / "longitudinal_tb_non_tb_8"

            def model_group(feature_type: str, model_name: str) -> list[Path]:
                roots = [
                    task_root / f"rep_{rep:02d}" / feature_type / model_name
                    for rep in range(1, 6)
                ]
                for root in roots:
                    root.mkdir(parents=True)
                return roots

            groups = [
                model_group("hubert_handcrafted", "lightgbm"),
                model_group("hubert_handcrafted", "linear_svm"),
                model_group("wav2vec_handcrafted", "lightgbm"),
            ]

            self.assertEqual(
                build_replicate_batch_work_items(groups),
                [groups[:2], [groups[2]]],
            )

    def test_replicate_final_predictions_use_held_out_fold_for_fold_matched_rows(self) -> None:
        target = pd.DataFrame(
            {
                "ID": ["A", "B", "C"],
                "filename": ["a.wav", "b.wav", "c.wav"],
                "path": ["a.wav", "b.wav", "c.wav"],
                "label": [0, 1, 1],
                "y_true": [0, 1, 1],
                "fold": [0, 2, np.nan],
            }
        )
        rep_fold_predictions = {
            1: {
                0: np.array([0.10, 0.20, 0.30]),
                1: np.array([0.40, 0.50, 0.60]),
                2: np.array([0.70, 0.80, 0.90]),
                3: np.array([0.15, 0.25, 0.35]),
                4: np.array([0.45, 0.55, 0.65]),
            },
            2: {
                0: np.array([0.20, 0.30, 0.40]),
                1: np.array([0.50, 0.60, 0.70]),
                2: np.array([0.80, 0.90, 1.00]),
                3: np.array([0.25, 0.35, 0.45]),
                4: np.array([0.55, 0.65, 0.75]),
            },
        }

        _, final_table = build_replicate_prediction_tables(
            target,
            rep_fold_predictions,
            task_name="longitudinal_tb_non_tb_8",
            feature_type="handcrafted_clinical",
            model_name="logistic_regression",
            cohort="T2",
            cough_mode="solicited",
        )

        self.assertEqual(final_table["prediction_rule"].tolist(), [
            "fold_matched",
            "fold_matched",
            "mean_5fold",
        ])
        self.assertEqual(final_table["prediction_fold"].tolist(), [0, 2, -1])
        np.testing.assert_allclose(
            final_table["p_hat"].to_numpy(dtype=float),
            [
                np.mean([0.10, 0.20]),
                np.mean([0.80, 0.90]),
                np.mean([0.30, 0.60, 0.90, 0.35, 0.65, 0.40, 0.70, 1.00, 0.45, 0.75]),
            ],
        )

    def test_predict_model_groups_all_folds_builds_one_matrix_per_chunk_for_multiple_models(self) -> None:
        target = pd.DataFrame(
            {
                "ID": ["A", "B"],
                "filename": ["a.wav", "b.wav"],
                "zcr_mean": [0.1, 0.2],
                "zcr_std": [0.3, 0.4],
                "clinical__sex": [-1, 1],
            }
        )
        artifact_groups = {
            "lightgbm": {
                fold: FoldArtifact(
                    0.2,
                    ("Column_0", "Column_1", "Column_2"),
                )
                for fold in range(5)
            },
            "linear_svm": {
                fold: FoldArtifact(
                    0.8,
                    ("zcr_mean", "zcr_std", "clinical__sex"),
                )
                for fold in range(5)
            },
        }
        calls = []
        original = fused.build_fused_feature_matrix

        def counting_build_matrix(*args, **kwargs):
            calls.append(kwargs["feature_names"])
            return original(*args, **kwargs)

        fused.build_fused_feature_matrix = counting_build_matrix
        try:
            predictions = predict_model_groups_all_folds(
                target,
                artifact_groups=artifact_groups,
                feature_type="handcrafted_clinical",
                feature_root=Path("/tmp/features"),
                batch_size=10,
            )
        finally:
            fused.build_fused_feature_matrix = original

        self.assertEqual(len(calls), 1)
        for fold in range(5):
            np.testing.assert_allclose(predictions["lightgbm"][fold], [0.2, 0.2])
            np.testing.assert_allclose(predictions["linear_svm"][fold], [0.8, 0.8])

    def test_discover_model_roots_finds_complete_non_replicate_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            task_root = Path(tmp_dir) / "solicited_tb_non_tb_8"
            complete = task_root / "handcrafted_clinical" / "logistic_regression"
            incomplete = task_root / "wav2vec_clinical" / "mlp"
            for fold in range(5):
                fold_dir = complete / f"outer_fold_{fold}"
                fold_dir.mkdir(parents=True)
                (fold_dir / "model.joblib").write_text("placeholder")
                (fold_dir / "metadata.json").write_text("{}")
            (incomplete / "outer_fold_0").mkdir(parents=True)
            (incomplete / "outer_fold_0" / "model.joblib").write_text("placeholder")

            self.assertTrue(is_complete_model_root(complete))
            self.assertEqual(discover_model_roots(task_root), [complete.resolve()])

    def test_discover_replicate_model_groups_returns_five_rep_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            task_root = Path(tmp_dir) / "longitudinal_tb_non_tb_8"
            expected_group = []
            for rep in range(1, 6):
                model_root = (
                    task_root
                    / f"rep_{rep:02d}"
                    / "handcrafted_clinical"
                    / "logistic_regression"
                )
                expected_group.append(model_root.resolve())
                for fold in range(5):
                    fold_dir = model_root / f"outer_fold_{fold}"
                    fold_dir.mkdir(parents=True)
                    (fold_dir / "model.joblib").write_text("placeholder")
                    (fold_dir / "metadata.json").write_text("{}")

            groups = discover_replicate_model_groups(task_root)

            self.assertEqual(groups, [expected_group])
            self.assertEqual(
                replicate_virtual_model_root(groups[0]),
                (task_root / "handcrafted_clinical" / "logistic_regression").resolve(),
            )

    def test_run_batch_inference_dispatches_grouped_models_by_feature_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            task_root = Path(tmp_dir) / "solicited_tb_non_tb_8"
            model_roots = [
                (task_root / "hubert_handcrafted" / "lightgbm").resolve(),
                (task_root / "hubert_handcrafted" / "linear_svm").resolve(),
            ]
            for model_root in model_roots:
                for fold in range(5):
                    fold_dir = model_root / f"outer_fold_{fold}"
                    fold_dir.mkdir(parents=True)
                    (fold_dir / "model.joblib").write_text("placeholder")
                    (fold_dir / "metadata.json").write_text("{}")

            grouped_calls = []
            original_grouped = fused.run_grouped_inference
            original_single = fused.run_inference

            def record_grouped(args, *, model_roots, output_dirs, **kwargs):
                grouped_calls.append(list(model_roots))
                return {}

            def fail_single(*args, **kwargs):
                raise AssertionError("single-model inference should not be used")

            fused.run_grouped_inference = record_grouped
            fused.run_inference = fail_single
            try:
                run_batch_inference(
                    parse_args(
                        [
                            "--task-root",
                            str(task_root),
                            "--batch-run-id",
                            "grouped_test",
                        ]
                    )
                )
            finally:
                fused.run_grouped_inference = original_grouped
                fused.run_inference = original_single

        self.assertEqual(grouped_calls, [model_roots])

    def test_limited_batch_does_not_update_setting_level_metrics_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            task_root = Path(tmp_dir) / "solicited_tb_non_tb_8"
            model_roots = [
                (task_root / "hubert_handcrafted" / "lightgbm").resolve(),
                (task_root / "hubert_handcrafted" / "linear_svm").resolve(),
            ]
            for model_root in model_roots:
                for fold in range(5):
                    fold_dir = model_root / f"outer_fold_{fold}"
                    fold_dir.mkdir(parents=True)
                    (fold_dir / "model.joblib").write_text("placeholder")
                    (fold_dir / "metadata.json").write_text("{}")

            original_grouped = fused.run_grouped_inference
            original_collect = fused.collect_fused_setting_metrics_summary_paths
            original_aggregate = fused.audio.aggregate_metrics_summaries

            def record_grouped(args, *, model_roots, output_dirs, **kwargs):
                return {}

            def fake_collect(setting_root):
                return [Path(tmp_dir) / "metrics_summary.xlsx"]

            def fail_aggregate(**kwargs):
                raise AssertionError("limited batch should not aggregate setting metrics")

            fused.run_grouped_inference = record_grouped
            fused.collect_fused_setting_metrics_summary_paths = fake_collect
            fused.audio.aggregate_metrics_summaries = fail_aggregate
            try:
                run_batch_inference(
                    parse_args(
                        [
                            "--task-root",
                            str(task_root),
                            "--batch-run-id",
                            "limited_grouped_test",
                            "--cohorts",
                            "T1",
                        ]
                    )
                )
            finally:
                fused.run_grouped_inference = original_grouped
                fused.collect_fused_setting_metrics_summary_paths = original_collect
                fused.audio.aggregate_metrics_summaries = original_aggregate

    def test_run_batch_inference_dispatches_grouped_replicate_models_by_feature_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            task_root = Path(tmp_dir) / "longitudinal_tb_non_tb_8"

            def complete_group(model_name: str) -> list[Path]:
                roots = []
                for rep in range(1, 6):
                    model_root = (
                        task_root
                        / f"rep_{rep:02d}"
                        / "hubert_handcrafted"
                        / model_name
                    )
                    roots.append(model_root.resolve())
                    for fold in range(5):
                        fold_dir = model_root / f"outer_fold_{fold}"
                        fold_dir.mkdir(parents=True)
                        (fold_dir / "model.joblib").write_text("placeholder")
                        (fold_dir / "metadata.json").write_text("{}")
                return roots

            expected_groups = [
                complete_group("lightgbm"),
                complete_group("linear_svm"),
            ]
            grouped_calls = []
            original_grouped = fused.run_grouped_replicate_inference
            original_single = fused.run_replicate_inference

            def record_grouped(args, *, model_groups, output_dirs, **kwargs):
                grouped_calls.append([list(group) for group in model_groups])
                return {}

            def fail_single(*args, **kwargs):
                raise AssertionError("single-replicate inference should not be used")

            fused.run_grouped_replicate_inference = record_grouped
            fused.run_replicate_inference = fail_single
            try:
                run_batch_inference(
                    parse_args(
                        [
                            "--task-root",
                            str(task_root),
                            "--batch-run-id",
                            "grouped_rep_test",
                        ]
                    )
                )
            finally:
                fused.run_grouped_replicate_inference = original_grouped
                fused.run_replicate_inference = original_single

        self.assertEqual(grouped_calls, [expected_groups])

    def test_collect_fused_setting_metrics_summary_paths_reads_complete_batch_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            setting_root = Path(tmp_dir) / "tb_non_tb_classification_class_weight_balanced_fused"
            task_root = setting_root / "solicited_tb_non_tb_8"
            output_dir = task_root / "hubert_handcrafted" / "lightgbm" / "inference" / "fused_features_test"
            output_dir.mkdir(parents=True)
            metrics_path = output_dir / "metrics_summary.xlsx"
            metrics_path.write_text("placeholder")
            summary_dir = task_root / "inference" / "fused_features_batch_test"
            summary_dir.mkdir(parents=True)
            pd.DataFrame(
                [
                    {
                        "status": "complete",
                        "output_dir": str(output_dir),
                    }
                ]
            ).to_csv(summary_dir / "batch_summary.csv", index=False)

            self.assertEqual(
                collect_fused_setting_metrics_summary_paths(setting_root),
                [metrics_path.resolve()],
            )


if __name__ == "__main__":
    unittest.main()
