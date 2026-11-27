# JBHI TB Cough Research Code

Research code accompanying *Acquisition-Related Domain Shift Between Solicited and Longitudinal Coughs in Acoustic Tuberculosis Classification*.

The study compares solicited and longitudinal coughs from the same participants and evaluates how acquisition mode affects acoustic separability, tuberculosis classification, and transfer between modes and cohorts. The study uses paired TB DREAM participants for model development (C1), an expanded TB DREAM cohort for internal evaluation (C2), and TBscreen as the external cohort (C3).

## Environment

Use Python 3.10–3.12 and run commands from the repository root. Create a dedicated environment for the research dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use platform-compatible builds of PyTorch and torchaudio at the versions in [requirements.txt](requirements.txt). The first use of a pretrained encoder requires its checkpoint files in the local Hugging Face cache or access to the provider. Training and extraction are separate steps.

## Data and pretrained models

Obtain the source datasets through the providers' access procedures and process them in a local data directory. The repository contains research source code and configuration. Obtain the audio, clinical and event metadata, feature tables, model files, and participant-level fold assignments separately under the applicable terms.

| Input | Source and access |
| --- | --- |
| TB DREAM (C1 and C2) | [CODA TB DREAM on Synapse](https://www.synapse.org/Synapse:syn31472953/wiki/622540). Use the provider's access request procedure and accept the applicable terms for clinical, solicited and longitudinal data. |
| TBscreen (C3) | [TBscreen release and download instructions](https://doi.org/10.5281/zenodo.10431329). Follow the deposit instructions and terms for the audio and metadata. |
| Denoising development | [COUGHVID](https://www.epfl.ch/labs/esl/index-html/datasets/coughviddataset/) and the outpatient-clinic noise referenced in [You et al.](https://doi.org/10.1016/j.bspc.2021.103304). The denoising pipeline expects the study's manually prepared clean segments and noise inputs. |
| Pretrained acoustic encoders | [wav2vec 2.0](https://huggingface.co/facebook/wav2vec2-base), [HuBERT](https://huggingface.co/facebook/hubert-base-ls960), and [Whisper](https://huggingface.co/openai/whisper-small). |

## Workflow and manuscript mapping

Executable entry points are in `scripts/`, shared feature and modeling code is in `src/`, and denoiser training and inference are in `cough_denoising/`. The guides give input layouts, example commands, and the dependencies between stages.

| Manuscript section | Guide |
| --- | --- |
| II-A and II-B, cohort construction, feature extraction and acquisition-mode analysis inputs | [Data preparation](docs/data-preparation.md) |
| II-B and II-C, acquisition-mode classifiers, nested grouped cross-validation, within-mode and cross-mode evaluation, C2 inference and external validation | [Model training and evaluation](docs/model-evaluation.md) |
| II-D, cough availability, augmentation, denoising, feature fusion and cough counts | [Data preparation](docs/data-preparation.md) and [model training and evaluation](docs/model-evaluation.md) |
| II-E and III, statistical comparisons, figures and tables | [Figures and statistics](docs/figures-and-statistics.md) |

Use the supplementary material for the published layouts, cohort summaries, and experimental comparisons. [Supplementary materials repository](https://github.com/Jimmy-Unimelb/JBHI-TB-Cough-Supplementary).

## Verification scope

The code was curated from the research project for review. Verification covers static checks and selected lightweight tests with synthetic inputs. Full feature extraction, model fitting, cross-validation, and result regeneration were outside this release verification. The guides describe the settings in the available code and the research inputs needed to run it.
