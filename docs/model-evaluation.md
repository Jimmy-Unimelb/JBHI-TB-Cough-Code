# Training and evaluation

Run the commands from the repository root. Use the data locations granted to you and give each experiment its own output directory. The commands below use placeholder paths under `data/` and `outputs/`.

## Input contracts

| Input | Required fields and layout |
| --- | --- |
| Sampled cough events | CSV or Excel with `ID`, `filename`, `label` (1 TB, 0 non-TB), and `sound_prediction_score`. Optional `tb_status` must agree with `label`. Use one table per mode and sampling replicate. |
| Participant folds | CSV with unique `ID` and integer `fold` from 0 through 4. Training uses the C1 map. Keep ID types consistent across the event, feature, and fold tables. Use separate ID namespaces for TB DREAM and TBscreen. |
| Acoustic features | CSV or Excel joined to event tables by `ID` and filename stem. Handcrafted tables contain the 92 numeric descriptors. Embedding tables point to 768-dimensional NumPy vectors through `embedding_path`. For inference, include `filename`, `path`, and binary `label`. |
| C1 clinical baseline | Excel with a `T1` sheet, unique `ID`, and binary `tb_status` for inference. Add the named clinical variables for fusion and `longitudinal_cough_count` for the count model. |
| Clinical inference in C2 or C3 | Supply the cohort-specific baseline table with unique `ID` and the columns of the trained clinical feature set. For C3 the inference loader accepts its documented raw aliases or an aligned table. |

For inference, give the feature roots the encoder subfolders and file names expected by `feature_table_path` in `scripts/infer_tb_non_tb_audio_only.py`. Handcrafted features use `Handcrafted/solicited_handcrafted_features.csv` and `Handcrafted/longitudinal_handcrafted_features.csv`. The embedding subfolders are `wav2vec/`, `HuBERT/`, and `Whisper/`, with corresponding `solicited_<encoder>.xlsx` and `longitudinal_<encoder>.xlsx` tables. Use the lowercase encoder spelling in those file names. Store the embedding vectors at paths accessible from the feature metadata.

## Acoustic models

The C1 split generator assigns stratified participant folds with seed 66. The modelling code uses seed 76. For each held-out test fold, the other four folds alternate as validation while the remaining three train the candidate. The candidate with the highest validation AUC is evaluated on the test fold without refitting. Standardization for logistic regression, SVM, and MLP is fitted on the candidate's training partition. LightGBM receives unscaled features. The SVM uses three-fold sigmoid calibration inside the training partition. LightGBM uses 25 Optuna TPE trials per candidate. The MLP uses 256 and 64 ReLU units, dropout 0.3, Adam at 0.001, batch size 32, BCEWithLogitsLoss, and AUC early stopping with patience 10.

The acquisition-mode analysis uses `run_classification_pipeline.py`, where active means solicited and passive means longitudinal. Run each of HC, wav2vec 2.0, HuBERT, and Whisper with all four classifier names. The following example validates a single replicate before training. Supply all five matched replicate paths and `--passive-reps 1 2 3 4 5` for the complete evaluation.

```sh
python scripts/run_classification_pipeline.py --task active_passive \
  --feature-type handcrafted --models lr linear_svm lightgbm mlp \
  --active-input data/samples/solicited_8.csv \
  --passive-inputs data/samples/longitudinal_8_rep01.csv --passive-reps 1 \
  --participant-folds data/splits/T1_participant_folds.csv \
  --feature-metadata data/features/Handcrafted/solicited_handcrafted_features.csv \
    data/features/Handcrafted/longitudinal_handcrafted_features.csv \
  --output-root outputs/acquisition --dry-run
```

For TB classification, add inverse-frequency class weighting with `--class-weighting balanced`. LR and SVM use scikit-learn's balanced weighting. LightGBM and MLP use the training negatives-to-positives ratio. All four model families are used for each representation.

```sh
python scripts/run_tb_non_tb_classification_pipeline.py \
  --task solicited_tb_non_tb_8 --feature-type handcrafted \
  --models lr linear_svm lightgbm mlp --class-weighting balanced \
  --solicited-input data/samples/solicited_8.csv \
  --participant-folds data/splits/T1_participant_folds.csv \
  --feature-metadata data/features/Handcrafted/solicited_handcrafted_features.csv \
  --output-root outputs/original --dry-run
```

Remove `--dry-run` after validation. For `longitudinal_tb_non_tb_8`, use `--longitudinal-reps 1 2 3 4 5` and provide five matching tables in order with `--longitudinal-inputs`. For availability, repeat this invocation for `longitudinal_tb_non_tb_50`, `longitudinal_tb_non_tb_100`, `longitudinal_tb_non_tb_150`, `longitudinal_tb_non_tb_200`, `longitudinal_tb_non_tb_250`, and `longitudinal_tb_non_tb_272`. Use five separate capped manifests at each count. `--longitudinal-k-input` instead runs one sample and is retained for historical commands. Reusing the same participant folds across these runs makes the availability comparisons paired. Reproducing the published values depends on the historical sampled tables. The historical batch wrapper accepts the folder containing the 30 larger-cap workbooks through `--split-dir`. To inspect its path options, run `python scripts/run_tb_non_tb_balanced_longitudinal_k_sweep.py --help`.

Use an acoustic fusion feature type such as `whisper_handcrafted` to concatenate 768 embeddings and 92 handcrafted features. For `--feature-metadata`, list both embedding tables first, in solicited and longitudinal order, followed by both handcrafted tables in that order. The clinical training entry point retains the historical training path and uses the same flags, with `--clinical-baseline data/clinical/T1.xlsx`, `--clinical-feature-set full` or `external`, and a feature type such as `handcrafted_clinical` or `whisper_clinical`.

    python scripts/run_tb_non_tb_clinical_classification_pipeline.py --help
    python scripts/run_tb_non_tb_augmented_classification_pipeline.py --help

For augmentation, run the same TB training task with the augmentation entry point. Supply `--augmentation-name` with one of `noise`, `shift`, `speed`, `eq`, `bandpass`, `pitch`, or `gain`. Supply the corresponding augmented metadata via `--augmented-feature-metadata` and all four models via `--models`. Training uses original and augmented events from the same training participants, while validation and test use original events. The historical batch wrappers use fixed paths and their default model list omits LightGBM, which was run separately. The single-task entry point accepts all four models.

For denoising, train using the base TB classifier command with FNN or U-Net feature metadata and a distinct model output root. Evaluate against matching denoised feature roots for denoised-to-denoised or against original feature roots for denoised-to-original. Compare both with the original-to-original baseline on the same test scope.

## Within-mode, cross-mode, and external inference

The code names C1, C2, and C3 as T1, T2, and T3. Each model directory must have five `outer_fold_0` through `outer_fold_4` directories containing the selected `model.joblib`, `metadata.json`, and the fitted scaler where applicable. Use model bundles only from a trusted local source and match the Python library versions used to serialize them. The output paths from the training CLI match this layout.

```sh
python scripts/infer_tb_non_tb_audio_only.py \
  --model-root outputs/original/solicited_tb_non_tb_8/handcrafted/logistic_regression \
  --t1-path data/clinical/T1.xlsx --participant-folds data/splits/T1_participant_folds.csv \
  --dream-feature-root data/features --tbscreen-feature-root data/tbscreen/features \
  --output-dir outputs/inference/solicited_handcrafted_lr
```

This command evaluates both target cough modes in all three cohorts. An assigned participant uses the matching held-out model. An unassigned participant uses the arithmetic mean of the five outer-model probabilities. Repeat the command for a longitudinal-trained model to obtain the other transfer direction. Give the script one model path under `rep_01` to discover the five longitudinal replicates, or use `--task-root` for batch discovery. The two inference scripts can generate a blank summary workbook from the supported keys. Pass `--template-workbook` to use a local workbook with historical layout.

For acoustic fusion use `infer_tb_non_tb_fused_features.py`. For clinical fusion use that same entry point with `--clinical-baseline`, `--t2-clinical-baseline`, `--t3-clinical-baseline` as applicable, `--clinical-feature-set`, and `--missing-clinical-policy drop`. Use `--cohorts T1 T2` for the full feature set and `--cohorts T1 T2 T3` for the external-compatible set. Training requires complete rows in its clinical input. Clinical inference with `drop` excludes incomplete participants without imputation.

## Participant-level summaries

The legacy inference workbooks report event-level results. Participant-level results average cough probabilities within each participant and outer model. The statistics code uses threshold 0.5 and derives sensitivity at specificity of at least 70% from the ROC operating points. The combined AUC uses pooled participant scores within each longitudinal replicate, followed by the average of the five replicate AUCs. Confidence intervals use 10,000 stratified participant bootstrap draws with seed 76, paired across longitudinal replicates. In C3 the fold ensemble is formed within each replicate. `src/evaluation/participant_level_metrics.py` provides these methods and the per-outer-model summaries.

For a retained legacy run layout, `recalculate_participant_metrics.py` reads the event summary workbooks, inference configurations, and saved models and writes the participant-level metrics. Use JSON for a numeric-only export or provide a new output directory for local Excel workbooks.

```sh
python scripts/recalculate_participant_metrics.py \
  --setting-root outputs/original --work-dir outputs/participant_summary --json-only
```

Replace `--json-only` with `--output-dir outputs/participant_workbooks` to create five-sheet Excel workbooks using openpyxl. They store the computed numeric values and preserve intentionally blank rows.

The legacy recalculation matches existing event workbook rows to inference artifacts and expects all four legacy workbooks. The September 2026 handcrafted refresh instead used its dedicated result index in the original workspace. This repository includes the common aggregation and inference code plus the input contracts for rerunning those calculations. Matching final manuscript values requires the corresponding controlled inputs, run artifacts and result lineage.

## Cough count alone

Use the C1 workbook with one `longitudinal_cough_count` per participant and the same C1 folds. This runs the same four classifier families using the count as the sole feature. Apply the `--dry-run` flag to validate inputs before training.

```sh
python scripts/run_subject_level_cough_count_tb_non_tb.py \
  --t1-path data/clinical/T1.xlsx --participant-folds data/splits/T1_participant_folds.csv \
  --models lr linear_svm lightgbm mlp --output-root outputs/cough_count --dry-run
```

## Settings in the available code

- The common MLP defaults to a 100-epoch ceiling with early-stopping patience of 10.
- Clinical fusion uses 15 full-cohort features and nine external-compatible features.
- The archived transfer configuration used the C1 fold map. With that map, C2-only participants receive the five-model ensemble. For fold-matched C2 evaluation, supply the expanded C2 fold map to inference and use the C1 map for training. C2 must preserve the C1 assignments.
- Nested-fold tests use the capped event manifests. The saved-model transfer evaluations from the 16 kHz refresh used full feature tables on the target side.
