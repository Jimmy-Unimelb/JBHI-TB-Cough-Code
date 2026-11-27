from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from openpyxl import Workbook, load_workbook
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.classification_metrics import pick_threshold_by_specificity
from scripts.infer_tb_non_tb_audio_only import (
    DEFAULT_TBSCREEN_FEATURE_ROOT,
    _resolve_embedding_path,
    aggregate_metrics_summaries,
    build_final_counts,
    build_feature_matrix,
    build_batch_work_items,
    build_prediction_tables,
    copy_metrics_template,
    collect_setting_metrics_summary_paths,
    discover_model_roots,
    FoldArtifact,
    build_replicate_prediction_tables,
    discover_replicate_model_groups,
    pick_threshold_by_specificity_fast,
    predict_model_groups_all_folds,
    predict_replicate_model_groups_all_folds,
    predict_replicates_all_folds,
    replicate_model_roots_from_model_root,
    replicate_virtual_model_root,
    resolve_model_spec,
    run_batch_inference,
    run_inference,
    normalize_metrics_summary_workbook,
)


class TbNonTbAudioInferenceTests(unittest.TestCase):
    def test_default_tbscreen_feature_root_is_publishable_placeholder(self) -> None:
        self.assertEqual(DEFAULT_TBSCREEN_FEATURE_ROOT, Path("data/tbscreen/features"))

    class _ProbabilityModel:
        def __init__(self, offset: float) -> None:
            self.offset = offset

        def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
            positive = matrix[:, 0] + self.offset
            return np.column_stack([1.0 - positive, positive])

    def test_build_prediction_tables_uses_matched_fold_and_mean_for_unassigned_ids(
        self,
    ) -> None:
        target = pd.DataFrame(
            {
                "ID": ["A", "B", "C"],
                "filename": ["a.wav", "b.wav", "c.wav"],
                "path": ["/tmp/a.wav", "/tmp/b.wav", "/tmp/c.wav"],
                "label": [0, 1, 0],
                "fold": [0, 1, np.nan],
            }
        )
        fold_predictions = {
            0: np.array([0.10, 0.20, 0.30]),
            1: np.array([0.40, 0.50, 0.60]),
            2: np.array([0.70, 0.80, 0.90]),
            3: np.array([0.11, 0.12, 0.13]),
            4: np.array([0.21, 0.22, 0.23]),
        }

        fold_table, final_table = build_prediction_tables(
            target,
            fold_predictions,
            task_name="solicited_tb_non_tb_8",
            feature_type="handcrafted",
            model_name="logistic_regression",
            cohort="T2",
            cough_mode="solicited",
            selected_inner_val_folds={fold: fold + 10 for fold in range(5)},
        )

        self.assertEqual(final_table["prediction_rule"].tolist(), ["fold_matched", "fold_matched", "mean_5fold"])
        self.assertEqual(final_table["prediction_fold"].tolist(), [0, 1, -1])
        np.testing.assert_allclose(
            final_table["p_hat"].to_numpy(),
            [0.10, 0.50, np.mean([0.30, 0.60, 0.90, 0.13, 0.23])],
        )

        fold_counts = (
            fold_table.groupby("outer_test_fold")["event_key"].nunique().to_dict()
        )
        self.assertEqual(fold_counts, {0: 2, 1: 2, 2: 1, 3: 1, 4: 1})
        self.assertEqual(
            fold_table.loc[fold_table["ID"].eq("C"), "prediction_rule"].unique().tolist(),
            ["mean_5fold_component"],
        )

    def test_build_replicate_prediction_tables_uses_held_out_fold_for_matched_rows(
        self,
    ) -> None:
        target = pd.DataFrame(
            {
                "ID": ["A", "B", "C"],
                "filename": ["a.wav", "b.wav", "c.wav"],
                "path": ["/tmp/a.wav", "/tmp/b.wav", "/tmp/c.wav"],
                "label": [0, 1, 0],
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

        fold_table, final_table = build_replicate_prediction_tables(
            target,
            rep_fold_predictions,
            task_name="longitudinal_tb_non_tb_8",
            feature_type="handcrafted",
            model_name="logistic_regression",
            cohort="T2",
            cough_mode="longitudinal",
        )

        fold_zero = fold_table.loc[fold_table["outer_test_fold"].eq(0)]
        np.testing.assert_allclose(fold_zero["p_hat"].to_numpy(), [0.15, 0.35])
        self.assertEqual(fold_zero["replicate_rule"].unique().tolist(), ["mean_2rep_same_fold"])
        self.assertEqual(
            final_table["prediction_rule"].tolist(),
            ["fold_matched", "fold_matched", "mean_5fold"],
        )
        self.assertEqual(final_table["prediction_fold"].tolist(), [0, 2, -1])
        np.testing.assert_allclose(
            final_table["p_hat"].to_numpy(),
            [
                np.mean([0.10, 0.20]),
                np.mean([0.80, 0.90]),
                np.mean([0.30, 0.60, 0.90, 0.35, 0.65, 0.40, 0.70, 1.00, 0.45, 0.75]),
            ],
        )
        self.assertEqual(
            final_table["replicate_rule"].tolist(),
            ["mean_2rep_same_fold", "mean_2rep_same_fold", "mean_2rep_5fold"],
        )

    def test_copy_metrics_template_without_private_workbook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "metrics_summary.xlsx"
            copy_metrics_template(None, path, setting_name="synthetic")
            workbook = load_workbook(path, read_only=True)
            try:
                sheet = workbook.active
                self.assertEqual(sheet["F1"].value, "solicited")
                self.assertEqual(sheet["K1"].value, "longitudinal")
                expected = ("synthetic", "longitudinal_tb_non_tb_272",
                            "Whisper + clinical", "MLP", "T3")
                rows = sheet.iter_rows(min_row=3, max_col=5, values_only=True)
                self.assertIn(expected, rows)
            finally:
                workbook.close()

    def test_copy_metrics_template_corrects_longitudinal_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            template_path = tmp_path / "format.xlsx"
            output_path = tmp_path / "metrics_summary.xlsx"

            workbook = Workbook()
            sheet = workbook.active
            sheet.merge_cells("F1:J1")
            sheet.merge_cells("K1:O1")
            sheet["F1"] = "solicited"
            sheet["K1"] = "solicited"
            sheet["A2"] = "setting"
            sheet["A3"] = "weight_balanced"
            sheet["E3"] = "T1"
            workbook.save(template_path)

            copy_metrics_template(
                template_path,
                output_path,
                setting_name="tb_non_tb_classification_class_weight_balanced_FNN_denoised",
            )

            updated = load_workbook(output_path)
            sheet = updated.active
            self.assertEqual(sheet["F1"].value, "solicited")
            self.assertEqual(sheet["K1"].value, "longitudinal")
            self.assertEqual(
                sheet["A3"].value,
                "tb_non_tb_classification_class_weight_balanced_FNN_denoised",
            )

    def test_normalize_metrics_summary_workbook_fills_key_columns_and_unmerges_them(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "metrics_summary.xlsx"
            workbook = Workbook()
            sheet = workbook.active
            sheet.merge_cells("F1:J1")
            sheet.merge_cells("B3:B5")
            sheet.merge_cells("C3:C5")
            sheet.merge_cells("D3:D5")
            sheet["B3"] = "solicited_tb_non_tb_8"
            sheet["C3"] = "Handcrafted"
            sheet["D3"] = "LightGBM"
            sheet["E3"] = "T1"
            sheet["E4"] = "T2"
            sheet["E5"] = "T3"
            workbook.save(path)

            normalize_metrics_summary_workbook(
                path,
                setting_name="tb_non_tb_classification_class_weight_balanced",
            )

            updated = load_workbook(path)
            sheet = updated.active
            self.assertIn("F1:J1", [str(cell_range) for cell_range in sheet.merged_cells.ranges])
            self.assertNotIn("B3:B5", [str(cell_range) for cell_range in sheet.merged_cells.ranges])
            self.assertEqual([sheet.cell(row=row, column=1).value for row in range(3, 6)], ["tb_non_tb_classification_class_weight_balanced"] * 3)
            self.assertEqual([sheet.cell(row=row, column=2).value for row in range(3, 6)], ["solicited_tb_non_tb_8"] * 3)
            self.assertEqual([sheet.cell(row=row, column=3).value for row in range(3, 6)], ["Handcrafted"] * 3)
            self.assertEqual([sheet.cell(row=row, column=4).value for row in range(3, 6)], ["LightGBM"] * 3)

    def test_resolve_model_spec_handles_replicate_model_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_root = (
                Path(tmp_dir)
                / "setting"
                / "longitudinal_tb_non_tb_8"
                / "rep_01"
                / "handcrafted"
                / "logistic_regression"
            )
            model_root.mkdir(parents=True)

            spec = resolve_model_spec(model_root)

            self.assertEqual(spec.setting_root, (Path(tmp_dir) / "setting").resolve())
            self.assertEqual(spec.task_name, "longitudinal_tb_non_tb_8")
            self.assertEqual(spec.feature_type, "handcrafted")
            self.assertEqual(spec.model_name, "logistic_regression")
            self.assertEqual(spec.rep_name, "rep_01")

    def test_build_final_counts_is_json_serializable(self) -> None:
        table = pd.DataFrame(
            {
                "cohort": ["T1", "T1", "T2"],
                "cough_mode": ["solicited", "longitudinal", "solicited"],
            }
        )

        self.assertEqual(
            build_final_counts(table),
            [
                {"cohort": "T1", "cough_mode": "longitudinal", "n_events": 1},
                {"cohort": "T1", "cough_mode": "solicited", "n_events": 1},
                {"cohort": "T2", "cough_mode": "solicited", "n_events": 1},
            ],
        )

    def test_discover_model_roots_filters_excluded_complete_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            task_root = Path(tmp_dir) / "solicited_tb_non_tb_8"
            included = task_root / "handcrafted" / "lightgbm"
            excluded = task_root / "handcrafted" / "logistic_regression"
            incomplete = task_root / "wav2vec" / "mlp"
            for model_root in [included, excluded]:
                for fold in range(5):
                    fold_root = model_root / f"outer_fold_{fold}"
                    fold_root.mkdir(parents=True)
                    (fold_root / "model.joblib").write_text("placeholder")
                    (fold_root / "metadata.json").write_text("{}")
            incomplete.mkdir(parents=True)
            (incomplete / "outer_fold_0").mkdir()
            (incomplete / "outer_fold_0" / "model.joblib").write_text("placeholder")

            discovered = discover_model_roots(
                task_root,
                exclude_model_roots=[excluded],
            )

            self.assertEqual(discovered, [included.resolve()])

    def test_replicate_model_roots_from_model_root_returns_complete_sorted_reps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            task_root = Path(tmp_dir) / "longitudinal_tb_non_tb_8"
            model_roots = []
            for rep in range(1, 6):
                model_root = task_root / f"rep_{rep:02d}" / "handcrafted" / "logistic_regression"
                model_roots.append(model_root)
                for fold in range(5):
                    fold_root = model_root / f"outer_fold_{fold}"
                    fold_root.mkdir(parents=True)
                    (fold_root / "model.joblib").write_text("placeholder")
                    (fold_root / "metadata.json").write_text("{}")

            discovered = replicate_model_roots_from_model_root(model_roots[2])

            self.assertEqual(discovered, [path.resolve() for path in model_roots])
            self.assertEqual(
                replicate_virtual_model_root(discovered),
                (task_root / "handcrafted" / "logistic_regression").resolve(),
            )

    def test_discover_replicate_model_groups_discovers_complete_feature_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            task_root = Path(tmp_dir) / "longitudinal_tb_non_tb_8"
            complete_roots = []
            for rep in range(1, 6):
                model_root = task_root / f"rep_{rep:02d}" / "handcrafted" / "logistic_regression"
                complete_roots.append(model_root)
                for fold in range(5):
                    fold_root = model_root / f"outer_fold_{fold}"
                    fold_root.mkdir(parents=True)
                    (fold_root / "model.joblib").write_text("placeholder")
                    (fold_root / "metadata.json").write_text("{}")
                incomplete = task_root / f"rep_{rep:02d}" / "handcrafted" / "mlp"
                (incomplete / "outer_fold_0").mkdir(parents=True)
                (incomplete / "outer_fold_0" / "model.joblib").write_text("placeholder")

            groups = discover_replicate_model_groups(task_root)

            self.assertEqual(groups, [[path.resolve() for path in complete_roots]])

    def test_run_inference_routes_replicate_model_root_to_replicate_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            model_root = (
                tmp_path
                / "setting"
                / "longitudinal_tb_non_tb_8"
                / "rep_01"
                / "handcrafted"
                / "logistic_regression"
            )
            model_root.mkdir(parents=True)
            output_dir = tmp_path / "output"
            expected = {"run_config": output_dir / "run_config.json"}
            args = type(
                "Args",
                (),
                {
                    "model_root": model_root,
                    "output_dir": output_dir,
                    "overwrite": False,
                    "batch_size": 4096,
                },
            )()

            with patch(
                "scripts.infer_tb_non_tb_audio_only.replicate_model_roots_from_model_root",
                return_value=[model_root.resolve()],
            ), patch(
                "scripts.infer_tb_non_tb_audio_only.replicate_virtual_model_root",
                return_value=(tmp_path / "setting" / "longitudinal_tb_non_tb_8" / "handcrafted" / "logistic_regression").resolve(),
            ), patch(
                "scripts.infer_tb_non_tb_audio_only.run_replicate_inference",
                return_value=expected,
                create=True,
            ) as runner:
                result = run_inference(args)

            self.assertEqual(result, expected)
            runner.assert_called_once()

    def test_run_batch_inference_routes_replicate_task_root_to_replicate_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            task_root = tmp_path / "setting" / "longitudinal_tb_non_tb_8"
            model_roots = []
            for rep in range(1, 6):
                model_root = task_root / f"rep_{rep:02d}" / "handcrafted" / "logistic_regression"
                model_roots.append(model_root)
                for fold in range(5):
                    fold_root = model_root / f"outer_fold_{fold}"
                    fold_root.mkdir(parents=True)
                    (fold_root / "model.joblib").write_text("placeholder")
                    (fold_root / "metadata.json").write_text("{}")
            args = type(
                "Args",
                (),
                {
                    "task_root": task_root,
                    "output_dir": None,
                    "batch_run_id": "batchtest",
                    "exclude_model_root": [],
                    "template_workbook": tmp_path / "format.xlsx",
                    "overwrite": False,
                    "batch_size": 4096,
                },
            )()

            with patch(
                "scripts.infer_tb_non_tb_audio_only.run_replicate_inference",
                return_value={"run_config": tmp_path / "run_config.json"},
            ) as runner, patch(
                "scripts.infer_tb_non_tb_audio_only.aggregate_metrics_summaries",
                return_value=tmp_path / "setting" / "metrics_summary.xlsx",
            ):
                summary_path = run_batch_inference(args)

            self.assertEqual(
                summary_path,
                task_root.resolve() / "inference" / "audio_only_batch_batchtest" / "batch_summary.csv",
            )
            runner.assert_called_once()
            _, kwargs = runner.call_args
            self.assertEqual(kwargs["model_roots"], [path.resolve() for path in model_roots])
            self.assertEqual(
                kwargs["output_dir"],
                (task_root / "handcrafted" / "logistic_regression" / "inference" / "audio_only_batchtest").resolve(),
            )

    def test_run_batch_inference_can_skip_root_aggregate_for_parallel_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            task_root = tmp_path / "setting" / "longitudinal_tb_non_tb_8"
            for rep in range(1, 6):
                model_root = task_root / f"rep_{rep:02d}" / "handcrafted" / "logistic_regression"
                for fold in range(5):
                    fold_root = model_root / f"outer_fold_{fold}"
                    fold_root.mkdir(parents=True)
                    (fold_root / "model.joblib").write_text("placeholder")
                    (fold_root / "metadata.json").write_text("{}")
            args = type(
                "Args",
                (),
                {
                    "task_root": task_root,
                    "output_dir": None,
                    "batch_run_id": "batchtest",
                    "exclude_model_root": [],
                    "template_workbook": tmp_path / "format.xlsx",
                    "overwrite": False,
                    "batch_size": 4096,
                    "skip_root_aggregate": True,
                },
            )()

            with patch(
                "scripts.infer_tb_non_tb_audio_only.run_replicate_inference",
                return_value={"run_config": tmp_path / "run_config.json"},
            ), patch(
                "scripts.infer_tb_non_tb_audio_only.aggregate_metrics_summaries",
                return_value=tmp_path / "setting" / "metrics_summary.xlsx",
            ) as aggregator:
                summary_path = run_batch_inference(args)

            self.assertEqual(
                summary_path,
                task_root.resolve() / "inference" / "audio_only_batch_batchtest" / "batch_summary.csv",
            )
            aggregator.assert_not_called()

    def test_build_batch_work_items_groups_embedding_models_by_feature(self) -> None:
        task_root = Path("/tmp/solicited_tb_non_tb_8")
        roots = [
            task_root / "handcrafted" / "lightgbm",
            task_root / "handcrafted" / "mlp",
            task_root / "hubert" / "lightgbm",
            task_root / "hubert" / "mlp",
            task_root / "wav2vec" / "lightgbm",
            task_root / "wav2vec" / "mlp",
        ]

        work_items = build_batch_work_items(roots)

        self.assertEqual(
            work_items,
            [
                [roots[0]],
                [roots[1]],
                [roots[2], roots[3]],
                [roots[4], roots[5]],
            ],
        )

    def test_build_feature_matrix_uses_table_order_for_generic_lightgbm_names(self) -> None:
        table = pd.DataFrame(
            {
                "ID": ["A", "B"],
                "filename": ["a.wav", "b.wav"],
                "path": ["/tmp/a.wav", "/tmp/b.wav"],
                "label": [0, 1],
                "feature_a": [1.0, 2.0],
                "feature_b": [3.0, 4.0],
                "tb_status": [0, 1],
                "fold": [0, 1],
            }
        )

        matrix = build_feature_matrix(
            table,
            feature_type="handcrafted",
            feature_names=["Column_0", "Column_1"],
            feature_root=Path("/tmp"),
        )

        np.testing.assert_allclose(matrix, [[1.0, 3.0], [2.0, 4.0]])

    def test_resolve_embedding_path_handles_dataset_relative_feature_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset_root = Path(tmp_dir) / "dataset"
            feature_root = dataset_root / "features"
            embedding_path = feature_root / "HuBERT" / "solicited" / "sample.npy"
            embedding_path.parent.mkdir(parents=True)
            embedding_path.write_bytes(b"placeholder")

            resolved = _resolve_embedding_path(
                "features/HuBERT/solicited/sample.npy",
                feature_root=feature_root,
            )

            self.assertEqual(resolved, embedding_path)

    def test_aggregate_metrics_summaries_combines_nonempty_metric_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            template_path = tmp_path / "template.xlsx"
            output_path = tmp_path / "metrics_summary.xlsx"
            source_a = tmp_path / "source_a.xlsx"
            source_b = tmp_path / "source_b.xlsx"

            workbook = Workbook()
            sheet = workbook.active
            sheet.merge_cells("F1:J1")
            sheet.merge_cells("K1:O1")
            sheet["F1"] = "solicited"
            sheet["K1"] = "solicited"
            sheet["A2"] = "setting"
            sheet["B2"] = "type/size"
            sheet["C2"] = "Feature"
            sheet["D2"] = "Model"
            sheet["E2"] = "Test set"
            for row in range(3, 9):
                sheet.cell(row=row, column=5).value = f"T{((row - 3) % 3) + 1}"
            sheet["A3"] = "weight_balanced"
            sheet["B3"] = "solicited_tb_non_tb_8"
            sheet["C3"] = "Handcrafted"
            sheet["D3"] = "LightGBM"
            sheet["D6"] = "SVM"
            workbook.save(template_path)

            for source, row, value in [
                (source_a, 3, "0.700 ± 0.010"),
                (source_b, 6, "0.600 ± 0.020"),
            ]:
                source_wb = load_workbook(template_path)
                source_sheet = source_wb.active
                source_sheet.cell(row=row, column=6).value = value
                source_sheet.cell(row=row, column=11).value = value
                source_wb.save(source)

            aggregate_metrics_summaries(
                template_path=template_path,
                source_paths=[source_a, source_b],
                output_path=output_path,
                setting_name="tb_non_tb_classification_class_weight_balanced_gain_train_augmented",
            )

            merged = load_workbook(output_path, data_only=True)
            sheet = merged.active
            self.assertEqual(sheet["F1"].value, "solicited")
            self.assertEqual(sheet["K1"].value, "longitudinal")
            self.assertEqual(
                sheet["A3"].value,
                "tb_non_tb_classification_class_weight_balanced_gain_train_augmented",
            )
            self.assertEqual(sheet["F3"].value, "0.700 ± 0.010")
            self.assertEqual(sheet["K3"].value, "0.700 ± 0.010")
            self.assertEqual(sheet["F6"].value, "0.600 ± 0.020")
            self.assertEqual(sheet["K6"].value, "0.600 ± 0.020")
            self.assertIsNone(sheet["F4"].value)

    def test_collect_setting_metrics_summary_paths_uses_standalone_and_latest_complete_batches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            setting_root = Path(tmp_dir) / "setting"
            standalone = setting_root / "audio_only_20260101_000000" / "metrics_summary.xlsx"
            standalone.parent.mkdir(parents=True)
            standalone.write_text("placeholder")

            old_output = setting_root / "task_a" / "model_a" / "inference" / "audio_only_old"
            new_output = setting_root / "task_a" / "model_a" / "inference" / "audio_only_new"
            incomplete_output = setting_root / "task_b" / "model_b" / "inference" / "audio_only_new"
            for output in [old_output, new_output, incomplete_output]:
                output.mkdir(parents=True)
                (output / "metrics_summary.xlsx").write_text("placeholder")

            old_summary = setting_root / "task_a" / "inference" / "audio_only_batch_20260101_000000" / "batch_summary.csv"
            new_summary = setting_root / "task_a" / "inference" / "audio_only_batch_20260102_000000" / "batch_summary.csv"
            incomplete_summary = setting_root / "task_b" / "inference" / "audio_only_batch_20260102_000000" / "batch_summary.csv"
            old_summary.parent.mkdir(parents=True)
            new_summary.parent.mkdir(parents=True)
            incomplete_summary.parent.mkdir(parents=True)
            pd.DataFrame([{"output_dir": str(old_output), "status": "complete"}]).to_csv(old_summary, index=False)
            pd.DataFrame([{"output_dir": str(new_output), "status": "complete"}]).to_csv(new_summary, index=False)
            pd.DataFrame([{"output_dir": str(incomplete_output), "status": "failed"}]).to_csv(incomplete_summary, index=False)

            paths = collect_setting_metrics_summary_paths(setting_root)

            self.assertEqual(paths, [standalone.resolve(), (new_output / "metrics_summary.xlsx").resolve()])

    def test_predict_model_groups_all_folds_reuses_feature_matrix_per_batch(self) -> None:
        target = pd.DataFrame(
            {
                "ID": ["A", "B", "C", "D"],
                "filename": ["a.wav", "b.wav", "c.wav", "d.wav"],
                "label": [0, 1, 0, 1],
            }
        )
        artifact_groups = {}
        for model_name, offset in [("model_a", 0.0), ("model_b", 0.1)]:
            artifact_groups[model_name] = {
                fold: FoldArtifact(
                    fold=fold,
                    model=self._ProbabilityModel(offset + fold / 100.0),
                    scaler=None,
                    feature_names=("embedding_0", "embedding_1"),
                    selected_inner_val_fold=fold,
                )
                for fold in range(5)
            }

        matrices = [
            np.array([[0.10, 1.0], [0.20, 1.0]], dtype=float),
            np.array([[0.30, 1.0], [0.40, 1.0]], dtype=float),
        ]
        calls = []

        def fake_build_feature_matrix(
            batch: pd.DataFrame,
            *,
            feature_type: str,
            feature_names: tuple[str, ...],
            feature_root: Path,
        ) -> np.ndarray:
            calls.append((len(batch), feature_type, feature_names, feature_root))
            return matrices[len(calls) - 1]

        with patch(
            "scripts.infer_tb_non_tb_audio_only.build_feature_matrix",
            side_effect=fake_build_feature_matrix,
        ):
            predictions = predict_model_groups_all_folds(
                target,
                artifact_groups=artifact_groups,
                feature_type="hubert",
                feature_root=Path("/tmp/features"),
                batch_size=2,
            )

        self.assertEqual(len(calls), 2)
        np.testing.assert_allclose(
            predictions["model_a"][0],
            [0.10, 0.20, 0.30, 0.40],
        )
        np.testing.assert_allclose(
            predictions["model_b"][0],
            [0.20, 0.30, 0.40, 0.50],
        )

    def test_predict_replicates_all_folds_reuses_feature_matrix_per_batch(self) -> None:
        target = pd.DataFrame(
            {
                "ID": ["A", "B", "C", "D"],
                "filename": ["a.wav", "b.wav", "c.wav", "d.wav"],
                "label": [0, 1, 0, 1],
            }
        )
        artifacts_by_rep = {}
        for rep, offset in [(1, 0.0), (2, 0.1)]:
            artifacts_by_rep[rep] = {
                fold: FoldArtifact(
                    fold=fold,
                    model=self._ProbabilityModel(offset + fold / 100.0),
                    scaler=None,
                    feature_names=("embedding_0", "embedding_1"),
                    selected_inner_val_fold=fold,
                )
                for fold in range(5)
            }

        matrices = [
            np.array([[0.10, 1.0], [0.20, 1.0]], dtype=float),
            np.array([[0.30, 1.0], [0.40, 1.0]], dtype=float),
        ]
        calls = []

        def fake_build_feature_matrix(
            batch: pd.DataFrame,
            *,
            feature_type: str,
            feature_names: tuple[str, ...],
            feature_root: Path,
        ) -> np.ndarray:
            calls.append((len(batch), feature_type, feature_names, feature_root))
            return matrices[len(calls) - 1]

        with patch(
            "scripts.infer_tb_non_tb_audio_only.build_feature_matrix",
            side_effect=fake_build_feature_matrix,
        ):
            predictions = predict_replicates_all_folds(
                target,
                artifacts_by_rep=artifacts_by_rep,
                feature_type="hubert",
                feature_root=Path("/tmp/features"),
                batch_size=2,
            )

        self.assertEqual(len(calls), 2)
        np.testing.assert_allclose(
            predictions[1][0],
            [0.10, 0.20, 0.30, 0.40],
        )
        np.testing.assert_allclose(
            predictions[2][0],
            [0.20, 0.30, 0.40, 0.50],
        )

    def test_predict_replicate_model_groups_all_folds_reuses_feature_matrix_per_batch(self) -> None:
        target = pd.DataFrame(
            {
                "ID": ["A", "B", "C", "D"],
                "filename": ["a.wav", "b.wav", "c.wav", "d.wav"],
                "label": [0, 1, 0, 1],
            }
        )
        artifact_groups = {}
        for group_name, group_offset in [("lightgbm", 0.0), ("mlp", 0.2)]:
            artifact_groups[group_name] = {}
            for rep, rep_offset in [(1, 0.0), (2, 0.1)]:
                artifact_groups[group_name][rep] = {
                    fold: FoldArtifact(
                        fold=fold,
                        model=self._ProbabilityModel(group_offset + rep_offset + fold / 100.0),
                        scaler=None,
                        feature_names=("embedding_0", "embedding_1"),
                        selected_inner_val_fold=fold,
                    )
                    for fold in range(5)
                }

        matrices = [
            np.array([[0.10, 1.0], [0.20, 1.0]], dtype=float),
            np.array([[0.30, 1.0], [0.40, 1.0]], dtype=float),
        ]
        calls = []

        def fake_build_feature_matrix(
            batch: pd.DataFrame,
            *,
            feature_type: str,
            feature_names: tuple[str, ...],
            feature_root: Path,
        ) -> np.ndarray:
            calls.append((len(batch), feature_type, feature_names, feature_root))
            return matrices[len(calls) - 1]

        with patch(
            "scripts.infer_tb_non_tb_audio_only.build_feature_matrix",
            side_effect=fake_build_feature_matrix,
        ):
            predictions = predict_replicate_model_groups_all_folds(
                target,
                artifact_groups=artifact_groups,
                feature_type="hubert",
                feature_root=Path("/tmp/features"),
                batch_size=2,
            )

        self.assertEqual(len(calls), 2)
        np.testing.assert_allclose(
            predictions["lightgbm"][1][0],
            [0.10, 0.20, 0.30, 0.40],
        )
        np.testing.assert_allclose(
            predictions["lightgbm"][2][0],
            [0.20, 0.30, 0.40, 0.50],
        )
        np.testing.assert_allclose(
            predictions["mlp"][2][0],
            [0.40, 0.50, 0.60, 0.70],
        )

    def test_pick_threshold_by_specificity_fast_matches_reference(self) -> None:
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_prob = np.array([0.1, 0.4, 0.8, 0.2, 0.7, 0.9])

        self.assertEqual(
            pick_threshold_by_specificity_fast(y_true, y_prob, 0.70),
            pick_threshold_by_specificity(y_true, y_prob, 0.70),
        )


if __name__ == "__main__":
    unittest.main()
