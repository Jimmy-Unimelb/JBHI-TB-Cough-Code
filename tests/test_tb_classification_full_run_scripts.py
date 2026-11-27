import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "run_full_tb_non_tb_balanced_fused_classification.py"
)
AUGMENTED_GAIN_SCRIPT_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "run_full_tb_non_tb_balanced_gain_augmented_classification.py"
)
AUGMENTED_NOISE_SCRIPT_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "run_full_tb_non_tb_balanced_noise_augmented_classification.py"
)
DENOISED_SCRIPT_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "run_full_tb_non_tb_balanced_denoised_classification.py"
)
LONGITUDINAL_K_SWEEP_SCRIPT_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "run_tb_non_tb_balanced_longitudinal_k_sweep.py"
)
AUGMENTED_SCRIPT_PATHS = {
    "bandpass": PROJECT_ROOT
    / "scripts"
    / "run_full_tb_non_tb_balanced_bandpass_augmented_classification.py",
    "eq": PROJECT_ROOT
    / "scripts"
    / "run_full_tb_non_tb_balanced_eq_augmented_classification.py",
    "gain": AUGMENTED_GAIN_SCRIPT_PATH,
    "noise": AUGMENTED_NOISE_SCRIPT_PATH,
    "pitch": PROJECT_ROOT
    / "scripts"
    / "run_full_tb_non_tb_balanced_pitch_augmented_classification.py",
    "shift": PROJECT_ROOT
    / "scripts"
    / "run_full_tb_non_tb_balanced_shift_augmented_classification.py",
    "speed": PROJECT_ROOT
    / "scripts"
    / "run_full_tb_non_tb_balanced_speed_augmented_classification.py",
}


def _load_module():
    spec = importlib.util.spec_from_file_location("balanced_fused_full_run", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_augmented_gain_module():
    spec = importlib.util.spec_from_file_location(
        "balanced_augmented_gain_full_run",
        AUGMENTED_GAIN_SCRIPT_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {AUGMENTED_GAIN_SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_augmented_noise_module():
    spec = importlib.util.spec_from_file_location(
        "balanced_augmented_noise_full_run",
        AUGMENTED_NOISE_SCRIPT_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {AUGMENTED_NOISE_SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_augmented_module(augmentation_name: str):
    script_path = AUGMENTED_SCRIPT_PATHS[augmentation_name]
    spec = importlib.util.spec_from_file_location(
        f"balanced_augmented_{augmentation_name}_full_run",
        script_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_denoised_module():
    spec = importlib.util.spec_from_file_location(
        "balanced_denoised_full_run",
        DENOISED_SCRIPT_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {DENOISED_SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_longitudinal_k_sweep_module():
    spec = importlib.util.spec_from_file_location(
        "balanced_longitudinal_k_sweep",
        LONGITUDINAL_K_SWEEP_SCRIPT_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Could not load module from {LONGITUDINAL_K_SWEEP_SCRIPT_PATH}"
        )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TbClassificationFullRunScriptTests(unittest.TestCase):
    def test_balanced_fused_full_run_uses_separate_output_root_and_balanced_weighting(
        self,
    ) -> None:
        module = _load_module()

        self.assertEqual(
            module.OUTPUT_ROOT,
            PROJECT_ROOT
            / "7.TB classification"
            / "tb_non_tb_classification_class_weight_balanced_fused",
        )
        self.assertEqual(
            module.LOG_DIR,
            PROJECT_ROOT
            / "7.TB classification"
            / "tb_non_tb_classification_class_weight_balanced_fused_full_run_logs",
        )
        self.assertEqual(
            module.FEATURES,
            [
                "wav2vec_handcrafted",
                "hubert_handcrafted",
                "whisper_handcrafted",
            ],
        )
        self.assertEqual(module.MODELS, ["lr", "linear_svm", "lightgbm", "mlp"])

        command = module._command_for(
            "longitudinal_tb_non_tb_8",
            "wav2vec_handcrafted",
            overwrite=True,
        )

        self.assertIn("--class-weighting", command)
        self.assertIn("balanced", command)
        self.assertIn("--overwrite", command)
        output_root = Path(command[command.index("--output-root") + 1])
        self.assertEqual(output_root, module.OUTPUT_ROOT)
        self.assertIn("--longitudinal-reps", command)

    def test_all_balanced_augmented_full_runs_use_train_only_augmented_entrypoint(
        self,
    ) -> None:
        for augmentation_name in AUGMENTED_SCRIPT_PATHS:
            with self.subTest(augmentation_name=augmentation_name):
                module = _load_augmented_module(augmentation_name)

                self.assertEqual(module.AUGMENTATION_NAME, augmentation_name)
                self.assertEqual(
                    module.OUTPUT_ROOT,
                    PROJECT_ROOT
                    / "7.TB classification"
                    / (
                        "tb_non_tb_classification_class_weight_balanced_"
                        f"{augmentation_name}_train_augmented"
                    ),
                )
                self.assertEqual(
                    module.LOG_DIR,
                    PROJECT_ROOT
                    / "7.TB classification"
                    / (
                        "tb_non_tb_classification_class_weight_balanced_"
                        f"{augmentation_name}_train_augmented_full_run_logs"
                    ),
                )
                self.assertEqual(
                    module.TASKS,
                    ["solicited_tb_non_tb_8", "longitudinal_tb_non_tb_8"],
                )
                self.assertEqual(
                    module.FEATURES,
                    ["handcrafted", "wav2vec", "hubert", "whisper"],
                )
                self.assertEqual(module.MODELS, ["lr", "linear_svm", "mlp"])

                command = module._command_for(
                    "longitudinal_tb_non_tb_8",
                    "hubert",
                    overwrite=True,
                )

                self.assertIn(
                    "scripts/run_tb_non_tb_augmented_classification_pipeline.py",
                    command,
                )
                self.assertIn("--class-weighting", command)
                self.assertIn("balanced", command)
                self.assertIn("--overwrite", command)
                self.assertNotIn("lightgbm", command)
                self.assertIn("--longitudinal-reps", command)
                self.assertIn("--augmentation-name", command)
                self.assertIn(augmentation_name, command)
                output_root = Path(command[command.index("--output-root") + 1])
                self.assertEqual(output_root, module.OUTPUT_ROOT)
                metadata_index = command.index("--feature-metadata") + 1
                self.assertEqual(
                    command[metadata_index : metadata_index + 2],
                    [
                        str(
                            PROJECT_ROOT
                            / "features"
                            / "HuBERT"
                            / "solicited_hubert.xlsx"
                        ),
                        str(
                            PROJECT_ROOT
                            / "features"
                            / "HuBERT"
                            / "longitudinal_hubert.xlsx"
                        ),
                    ],
                )
                augmented_metadata_index = (
                    command.index("--augmented-feature-metadata") + 1
                )
                self.assertEqual(
                    command[augmented_metadata_index : augmented_metadata_index + 2],
                    [
                        str(
                            PROJECT_ROOT
                            / "features"
                            / "Augmented"
                            / augmentation_name
                            / "HuBERT"
                            / "solicited_hubert.xlsx"
                        ),
                        str(
                            PROJECT_ROOT
                            / "features"
                            / "Augmented"
                            / augmentation_name
                            / "HuBERT"
                            / "longitudinal_hubert.xlsx"
                        ),
                    ],
                )

    def test_balanced_denoised_full_run_uses_denoised_metadata_and_two_output_roots(
        self,
    ) -> None:
        module = _load_denoised_module()

        self.assertEqual(module.DENOISE_METHODS, ["FNN", "U-Net"])
        self.assertEqual(
            module.TASKS,
            ["solicited_tb_non_tb_8", "longitudinal_tb_non_tb_8"],
        )
        self.assertEqual(
            module.FEATURES,
            ["handcrafted", "wav2vec", "hubert", "whisper"],
        )
        self.assertEqual(module.MODELS, ["lr", "linear_svm", "lightgbm", "mlp"])
        self.assertEqual(
            module.output_root_for("FNN"),
            PROJECT_ROOT
            / "7.TB classification"
            / "tb_non_tb_classification_class_weight_balanced_FNN_denoised",
        )
        self.assertEqual(
            module.output_root_for("U-Net"),
            PROJECT_ROOT
            / "7.TB classification"
            / "tb_non_tb_classification_class_weight_balanced_UNet_denoised",
        )

        command = module.command_for(
            "U-Net",
            "longitudinal_tb_non_tb_8",
            "hubert",
            overwrite=True,
        )

        self.assertIn("scripts/run_tb_non_tb_classification_pipeline.py", command)
        self.assertIn("--class-weighting", command)
        self.assertIn("balanced", command)
        self.assertIn("--overwrite", command)
        self.assertIn("--longitudinal-reps", command)
        output_root = Path(command[command.index("--output-root") + 1])
        self.assertEqual(output_root, module.output_root_for("U-Net"))
        metadata_index = command.index("--feature-metadata") + 1
        self.assertEqual(
            command[metadata_index : metadata_index + 2],
            [
                str(
                    PROJECT_ROOT
                    / "8.denoise"
                    / "denoised feature"
                    / "U-Net"
                    / "HuBERT"
                    / "solicited_hubert.xlsx"
                ),
                str(
                    PROJECT_ROOT
                    / "8.denoise"
                    / "denoised feature"
                    / "U-Net"
                    / "HuBERT"
                    / "longitudinal_hubert.xlsx"
                ),
            ],
        )

        whisper_command = module.command_for(
            "U-Net",
            "longitudinal_tb_non_tb_8",
            "whisper",
            overwrite=True,
        )
        whisper_metadata_index = whisper_command.index("--feature-metadata") + 1
        self.assertEqual(
            whisper_command[whisper_metadata_index : whisper_metadata_index + 2],
            [
                str(
                    PROJECT_ROOT
                    / "8.denoise"
                    / "denoised feature"
                    / "U-Net"
                    / "Whisper"
                    / "solicited_whisper.xlsx"
                ),
                str(
                    PROJECT_ROOT
                    / "8.denoise"
                    / "denoised feature"
                    / "U-Net"
                    / "Whisper"
                    / "longitudinal_whisper.xlsx"
                ),
            ],
        )

    def test_balanced_denoised_full_run_detects_completed_task_feature_outputs(
        self,
    ) -> None:
        module = _load_denoised_module()

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir)
            for model_name in module.MODEL_OUTPUT_NAMES:
                for outer_fold in range(5):
                    fold_dir = (
                        output_root
                        / "solicited_tb_non_tb_8"
                        / "handcrafted"
                        / model_name
                        / f"outer_fold_{outer_fold}"
                    )
                    fold_dir.mkdir(parents=True)
                    for filename in module.REQUIRED_FOLD_OUTPUTS:
                        (fold_dir / filename).write_text("ok\n", encoding="utf-8")

            self.assertTrue(
                module.completed_job(
                    output_root,
                    "solicited_tb_non_tb_8",
                    "handcrafted",
                )
            )

            missing_path = (
                output_root
                / "solicited_tb_non_tb_8"
                / "handcrafted"
                / module.MODEL_OUTPUT_NAMES[0]
                / "outer_fold_0"
                / module.REQUIRED_FOLD_OUTPUTS[0]
            )
            missing_path.unlink()

            self.assertFalse(
                module.completed_job(
                    output_root,
                    "solicited_tb_non_tb_8",
                    "handcrafted",
                )
            )

    def test_balanced_denoised_full_run_detects_completed_longitudinal_reps(
        self,
    ) -> None:
        module = _load_denoised_module()

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir)
            for rep in range(1, 6):
                for model_name in module.MODEL_OUTPUT_NAMES:
                    for outer_fold in range(5):
                        fold_dir = (
                            output_root
                            / "longitudinal_tb_non_tb_8"
                            / f"rep_{rep:02d}"
                            / "hubert"
                            / model_name
                            / f"outer_fold_{outer_fold}"
                        )
                        fold_dir.mkdir(parents=True)
                        for filename in module.REQUIRED_FOLD_OUTPUTS:
                            (fold_dir / filename).write_text("ok\n", encoding="utf-8")

            self.assertTrue(
                module.completed_job(
                    output_root,
                    "longitudinal_tb_non_tb_8",
                    "hubert",
                )
            )

            missing_path = (
                output_root
                / "longitudinal_tb_non_tb_8"
                / "rep_03"
                / "hubert"
                / module.MODEL_OUTPUT_NAMES[0]
                / "outer_fold_0"
                / module.REQUIRED_FOLD_OUTPUTS[0]
            )
            missing_path.unlink()

            self.assertFalse(
                module.completed_job(
                    output_root,
                    "longitudinal_tb_non_tb_8",
                    "hubert",
                )
            )

    def test_balanced_longitudinal_k_sweep_uses_five_rep_inputs_for_each_k(
        self,
    ) -> None:
        module = _load_longitudinal_k_sweep_module()

        self.assertEqual(module.K_VALUES, (50, 100, 150, 200, 250, 272))

        command = module.command_for(50, "handcrafted")

        self.assertIn("--task", command)
        self.assertIn("longitudinal_tb_non_tb_50", command)
        self.assertIn("--longitudinal-reps", command)
        reps_index = command.index("--longitudinal-reps") + 1
        self.assertEqual(command[reps_index : reps_index + 5], ["1", "2", "3", "4", "5"])
        self.assertIn("--longitudinal-inputs", command)
        inputs_index = command.index("--longitudinal-inputs") + 1
        self.assertEqual(
            [Path(path).name for path in command[inputs_index : inputs_index + 5]],
            [
                "lo_paired_50_rep01.xlsx",
                "lo_paired_50_rep02.xlsx",
                "lo_paired_50_rep03.xlsx",
                "lo_paired_50_rep04.xlsx",
                "lo_paired_50_rep05.xlsx",
            ],
        )

    def test_longitudinal_k_sweep_help_does_not_create_logs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = subprocess.run(
                [sys.executable, str(LONGITUDINAL_K_SWEEP_SCRIPT_PATH), "--help"],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("--split-dir", result.stdout)
            self.assertEqual(list(root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
