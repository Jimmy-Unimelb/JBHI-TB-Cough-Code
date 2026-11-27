# Figures and statistical analyses

The mapping below follows the 27 November 2026 manuscript. The Python commands use generated study inputs held outside this repository. They render the analysis panels and tables, which may need assembly or typographic edits to match the submission layout.

## Main manuscript

| Item | Entry point and input |
| --- | --- |
| Fig. 1, framework | Manuscript schematic assembled for the paper. |
| Fig. 2, cohorts | Manuscript schematic and aggregate baseline tabulation. Cohort membership and cough counts come from the study workbooks. The original baseline tabulation and schematic are documented in the submission. |
| Fig. 3, representative coughs | `scripts/make_representative_waveform_mfcc_figures.py` ranks candidate coughs and renders waveforms, MFCCs, and mel spectrograms using local recording manifests and audio. |
| Figs. 4–5, MLP and nested cross-validation | Manuscript schematics. See `src/models/mlp.py` and `src/datasets/nested_splits.py` for the implemented architecture and split procedure. |
| Fig. 6a, paired acoustic differences | `scripts/run_handcrafted_paired_difference_analysis.py` computes complete-case, paired participant-median Wilcoxon tests. `scripts/render_paired_acoustic_volcano.py` renders the compact volcano panel from the 92-feature results. |
| Fig. 6b, acquisition-mode ROC | `scripts/plot_active_passive_main_figure.py` produces the ROC panel as part of the four-panel acquisition-mode classification figure. Input is the completed acquisition-mode run with `manuscript_summary.csv` and `all_test_predictions.csv`. |
| Fig. 7, acquisition effects | `scripts/plot_t1_t3_wilcoxon_comparison.py` reads the main paired-AUC Wilcoxon workbook. Study-internal T1 and T3 labels correspond to manuscript C1 and C3. |
| Fig. 8, activations | `scripts/visualize_tb_activation_spaces.py` selects a replicate by pooled event AUC, selects its outer fold by event AUC, and renders t-SNE of the 64-dimensional test activations of the handcrafted-feature MLP in each mode. Input is the baseline 8-cough classification run, with per-fold test predictions and aligned activation exports. |
| Fig. 9, longitudinal cough availability | `scripts/plot_lo_samplesize_comparison.py` reads `friedman.xlsx` and `friedman_size_report.xlsx` from the longitudinal count analysis. |
| Table I, Whisper–MLP | Use the Whisper–MLP rows of the participant-metrics workflow described in [model evaluation](model-evaluation.md). The manuscript formats the fold means and SDs, pooled estimates, and 95% intervals into the final table. |

## Supplementary materials

| Item | Entry point and input |
| --- | --- |
| Fig. S1, denoising architectures | Manuscript schematic. Model definitions are in `cough_denoising/src/models.py`. |
| Fig. S2, acquisition-mode classification | `scripts/plot_active_passive_main_figure.py` renders the AUC heatmap, ROC/PR curves, and confusion matrix. |
| Fig. S3, feature and classifier comparisons | `scripts/plot_friedman_paired_auc.py` reads `friedman_results.xlsx` and plots the nominal (P < 0.05) panels. |
| Fig. S4, augmentation | `scripts/plot_augmentation_vs_baseline_wilcoxon.py` reads the seven upstream augmentation Wilcoxon workbooks. |
| Fig. S5, denoiser performance | `cough_denoising.src.plot_results` uses FNN and U-Net loss and evaluation summaries. |
| Fig. S6, example denoising | `scripts/plot_representative_denoising_examples.py` reads the selected synthetic 10 dB COUGHVID waveform and its aligned FNN and U-Net outputs. The CLI renders the three waveform/spectrogram pairs. Exact sample selection depends on the original clean/noise pools and per-recording MCD outputs. |
| Fig. S7, denoiser classification comparisons | `scripts/plot_denoise_model_vs_baseline_wilcoxon.py` and `scripts/plot_ori_fnn_unet_vs_baseline_wilcoxon.py` read the two sets of comparator results for denoised testing and original-audio testing. |
| Fig. S8, longitudinal cough count | `scripts/run_subject_level_cough_count_tb_non_tb.py` generates participant counts and predictions. `scripts/analyze_cough_count_tb_non_tb.py` computes the Mann–Whitney test and effect size. `scripts/plot_cough_count_publication_figures.py` renders the count and ROC panels. |
| Fig. S9, acoustic feature fusion | `scripts/plot_acoustic_fusion_summary_trend.py` reads fused-feature `friedman.xlsx` and `friedman_feature_report.xlsx`. |
| Table S1, baseline characteristics | Aggregate tabulation assembled from the controlled cohort workbooks. |
| Table S2, handcrafted feature list | Feature definitions and extraction are in `src/preprocessing/event_features.py`. The submission includes the formatted feature list. |
| Table S3, denoising datasets | Aggregate documentation of the denoiser training and evaluation inputs. See the [data preparation](data-preparation.md) documentation. |
| Table S4, paired acoustic comparison | Read the 92-feature Wilcoxon and BH-FDR results generated for Fig. 6a. |
| Tables S5–S7, classifier and feature tests, acquisition effects, and cough availability | `scripts/rerun_participant_statistical_analysis.py` generates the Friedman and Wilcoxon workbooks and accompanying TSVs. The submitted tables use selected fields and manuscript terminology. |

The plotting scripts read q-values generated upstream. The augmentation workflow applies BH-FDR to eight comparisons per augmentation. Denoising comparisons are also corrected within comparator families.

## Command examples

Run commands from the repository root in the Python environment described in the README. Replace the example paths with local inputs and use new output directories.

```sh
python -m scripts.run_handcrafted_paired_difference_analysis \
  --solicited-input /path/to/solicited_handcrafted_features.csv \
  --longitudinal-input /path/to/longitudinal_handcrafted_features.csv \
  --fdr-source wilcoxon --output-dir /path/to/results/paired

python -m scripts.render_paired_acoustic_volcano \
  --input /path/to/results/paired/solicited_vs_longitudinal_paired_test_all_92_features.csv \
  --output-dir /path/to/results/fig6a

python -m scripts.plot_active_passive_main_figure \
  --run-root /path/to/acquisition-mode-run --output-dir /path/to/results/figs6b-s2

python -m scripts.plot_t1_t3_wilcoxon_comparison \
  --workbook /path/to/statistics/tb_auc_wilcoxon_results.xlsx \
  --output-dir /path/to/results/fig7

python -m scripts.visualize_tb_activation_spaces \
  --run-root /path/to/baseline-classification-run --output-dir /path/to/results/fig8

python -m scripts.plot_lo_samplesize_comparison \
  --friedman /path/to/statistics/longitudinal_friedman/friedman.xlsx \
  --report /path/to/statistics/longitudinal_friedman/friedman_size_report.xlsx \
  --output-dir /path/to/results/fig9

python -m scripts.rerun_participant_statistical_analysis \
  --inputs-root /path/to/trained-run-workbooks \
  --templates-dir /path/to/statistical-templates --stage-dir /path/to/results/statistics
```

For the statistical rerun, arrange the input workbooks by experiment using the directory and filenames in the script's `source_files` function. Each source workbook needs the full-precision `Numeric summary` sheet from participant-level evaluation. The original template directory supplies the named comparison-specification and paired-key CSVs and the workbook sheet layouts. The rerun rebuilds AUC values from the source summaries, uses the exact two-sided Wilcoxon sign permutations and the original blocked Friedman permutations, and writes numeric XLSX, TSV, CSV, and JSON outputs. The original publication spreadsheet formatting and edited figure layouts were applied after these analyses.

Representative-figure candidate tables need `ID`, `filename`, `label`, and `sound_prediction_score`. Their local audio manifests need `ID`, `filename`, `path`, and `label`. Figure S8 consumes a one-row-per-participant count manifest with `ID`, `tb_status`, and `longitudinal_cough_count`, plus the count model's outer-test predictions and summary statistics. Treat any generated row-level ranking, count, activation, or prediction outputs as controlled study data.
