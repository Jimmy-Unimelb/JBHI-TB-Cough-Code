# Data preparation and acoustic features

Run these commands from the repository root after installing `requirements.txt`. Use authorized local copies of the study inputs and keep generated audio, manifests, per-event features and checkpoints in local data or output directories.

## Cohorts and input tables

C1 is the paired TB DREAM development cohort. C2 contains C1 and additional eligible TB DREAM participants. C3 is the external TBscreen cohort. Older paths and scripts call these cohorts `T1`, `T2` and `T3`, respectively. The passive TBscreen recordings are represented by `longitudinal` in the code. Dataset provenance is described in the TB DREAM and TBscreen publications. [TB DREAM dataset publication](https://doi.org/10.1038/s41597-024-03972-z) · [TBscreen study](https://doi.org/10.1126/sciadv.adi0282)

| Input | Required fields |
| --- | --- |
| C1 and C2 participant tables | `ID`, `tb_status` (0 for non-TB, 1 for TB) |
| C1 per-mode event inventories for resampling | `so_participant`, `filename` (WAV name), `sound_prediction_score` |
| Handcrafted and embedding audio manifests | `ID`, `filename`, `path` (actual audio file), `label` (0 or 1) |
| Augmentation audio manifest | The audio manifest fields plus `cough_mode`, either `solicited` or `longitudinal` |

Use one row per cough event in audio manifests and unique event filename stems within each acquisition mode. Use absolute audio paths or paths relative to the repository root when running these commands. Retain the same participant keys in the cohort and event tables, and the same event filename stems across all representations. The preparation scripts consume the selected cohort tables and segmented events. Exact reconstruction requires the study's original eligible participant lists, event inventories and input ordering.

## Participant partitions and event sampling

```bash
python scripts/split_participants.py \
  --t1-input data/C1_baseline.xlsx --t2-input data/C2_baseline.xlsx \
  --output-dir outputs/splits

python scripts/resample_audio_metadata.py \
  --baseline-input data/C1_baseline.xlsx \
  --solicited-input data/C1_solicited_events.xlsx \
  --longitudinal-input data/C1_longitudinal_events.xlsx \
  --output-dir outputs/samples
```

`split_participants.py` reproduces the historical seed-66 stratified participant-fold procedure. C2 inherits C1 assignments for shared participants. `resample_audio_metadata.py` uses seed 76 and derived replicate seeds to write `so_paired_8.xlsx`, five `lo_paired_8_rep*.xlsx` workbooks and `lo_paired_272.xlsx`. It samples metadata rows and uses `.npy` filename suffixes as historical join keys. In the extractor manifest, keep `path` pointed at the associated audio recording. The longitudinal cap sweep is handled by the classification workflow.

## Acoustic feature extraction

```bash
python scripts/extract_event_features.py \
  --input data/solicited_audio.csv --sample-rate 16000 \
  --output outputs/features/solicited_handcrafted_features.csv \
  --failed-output outputs/features/solicited_handcrafted_failed.csv

for encoder in wav2vec hubert whisper; do
  python "scripts/extract_${encoder}_embeddings.py" \
    --input data/solicited_audio.csv --device cpu \
    --output-dir "outputs/features/$encoder/solicited" \
    --manifest-output "outputs/features/solicited_$encoder.xlsx" \
    --failed-output "outputs/features/solicited_${encoder}_failed.csv"
done
```

Repeat for each acquisition mode and cohort. Pass `--sample-rate 16000` for manuscript results. The handcrafted extractor uses the full event with 400-sample frames, a 160-sample hop and an 8 kHz upper frequency. It uses `torchaudio.functional.resample` when the native sample rate differs. The extractor also retains a historical 44.1 kHz mode.

The embedding entry points use `facebook/wav2vec2-base`, `facebook/hubert-base-ls960` and `openai/whisper-small`. They convert recordings to mono at 16 kHz, peak-normalize, take at most 8000 samples, reject recordings shorter than 400 samples and mean-pool the final encoder states. Whisper excludes padded frames from the mean. Each encoder produces one 768-element NumPy vector and a manifest mapping events to vectors. Transformers loads checkpoint files via `from_pretrained`. Use a populated local Hugging Face cache with `HF_HUB_OFFLINE=1` for offline execution.

## Waveform augmentation

```bash
export TB_DREAM_NOISE_DIR=/path/to/authorized/clinic_noise
python scripts/extract_augmented_features.py \
  --input data/augmentation_audio.csv --output-root outputs/augmentation \
  --augmentations noise shift speed eq bandpass pitch gain \
  --feature-types Handcrafted wav2vec HuBERT Whisper --device cpu
```

The input can hold the per-mode union of events needed for all training partitions. The extractor generates one waveform and feature record per event and transformation with a seed derived from the event and augmentation name. It writes caches, features and metadata under the selected output root. Apply the generated augmented features only to training events during classification. Use unchanged original features for validation and testing. For a manifest-only check, append `--dry-run`. Use a fresh output root when changing sample provenance, transform configuration or the selected events.

The seven waveform transforms use `audiomentations`. Time stretching and pitch shifting use the Signalsmith Stretch backend through `python-stretch`. The built-in augmented handcrafted extraction uses the manuscript's 16 kHz settings. Clinic noise recordings are user-supplied, and noise sampling logs contain local paths.

## Denoising and feature extraction from denoised audio

Provide separate, non-overlapping sets of COUGHVID WAV files and matching Praat TextGrid annotations for fitting and held-out evaluation. Each WAV and annotation must share a filename stem. The parser reads `cough` intervals from the `cough_events` tier and skips annotated sources with a nonempty `notes` tier. Use the outpatient clinic noise input from the Corp Dataset described in the manuscript. Exact denoiser replication requires the study's annotated COUGHVID subset, held-out selection and noise recordings. [COUGHVID publication](https://doi.org/10.1038/s41597-021-00937-4) · [Corp Dataset citation](https://doi.org/10.1016/j.bspc.2022.103304)

```bash
cfg=cough_denoising/configs/default.yaml
out=outputs/denoising
python -m cough_denoising.src.prepare_test_noisy_set --config "$cfg" \
  --wav_dir data/coughvid/held_out --textgrid_dir data/coughvid/held_out \
  --noise_dir "$TB_DREAM_NOISE_DIR" --output_dir "$out/eval"

for model in fnn unet; do
  python -m "cough_denoising.src.train_$model" --config "$cfg" \
    --wav_dir data/coughvid/selected --textgrid_dir data/coughvid/selected \
    --noise_dir "$TB_DREAM_NOISE_DIR" --output_dir "$out"
done

python -m cough_denoising.src.evaluate --config "$cfg" \
  --test_manifest "$out/eval/test_manifest.csv" \
  --fnn_checkpoint "$out/checkpoints/best_fnn.pt" \
  --unet_checkpoint "$out/checkpoints/best_unet.pt" --output_dir "$out"

python -m cough_denoising.src.plot_results \
  --training_logs "$out/logs" --eval_dir "$out/eval" --output_dir "$out/figures"

python -m cough_denoising.src.compute_mcd --formal_root "$out" --config "$cfg"
```

The configuration gives the study's 16 kHz, 256-point Hann STFT with hop 64, training SNRs of 0, 5, 10, 15 and 20 dB, and held-out SNRs of 0, 10 and 20 dB. FNN and U-Net training group the COUGHVID train/validation split by source file and use seed 76. `evaluate` produces per-event synthetic-mixture metrics and SNR summaries. `compute_mcd` computes DTW-aligned mel-cepstral distortion using coefficients c1–c12.

Use the fitted checkpoint for each model to denoise each cohort and acquisition mode separately. For example, to denoise C1 solicited recordings with the FNN:

```bash
python -m cough_denoising.src.batch_denoise --config "$cfg" --model_type fnn \
  --checkpoint "$out/checkpoints/best_fnn.pt" \
  --input_dir data/C1/solicited --output_dir "$out/fnn/C1/solicited"
```

Join `denoise_manifest.csv` to the authorized event manifest by source path and use its `output_path` as the extractor's audio `path`. Preserve the original `ID`, event `filename` and `label`. Run the feature extraction commands above, with independent output directories for the original, FNN and U-Net conditions. The `cough_denoising.src.compute_cohort_mcd` entry point accepts explicit paths for the C1 event workbooks, baseline table and audio roots, the C3 labeled audio workbooks, and the trained model directory. Its `--help` lists the inputs for measuring changes from each study recording to its denoised counterpart.
