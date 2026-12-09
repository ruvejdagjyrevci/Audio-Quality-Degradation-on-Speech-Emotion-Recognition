# The Effect of Audio-Quality Degradation in Speech Emotion Recognition (SER)

## Abstract

Emotions form an essential part of human communication, influencing not only what is expressed, but also how it is conveyed and perceived. In spoken communication, emotional information extends beyond linguistic content and can be reflected through vocal characteristics such as pitch, intensity, speaking rate, rhythm, and voice quality. Speech Emotion Recognition (SER), therefore, is a field concerned with the automatic identification and analysis of emotional states or expressions from speech signals. [1]

Real-world speech signals are rarely captured under ideal conditions. Before reaching an emotion-recognition system, speech may be affected by bandwidth limitations, lossy compression, background noise, or signal-level processing, all of which can alter acoustic indications relevant to emotion recognition.

The objective of this project is to systematically evaluate the effect of controlled and reproducible Audio Quality Degradation on Speech Emotion Recognition. Particular attention will be given to the performance differences between clean speech and degraded speech, with the aim of assessing how recognition accuracy is affected when models trained on clean speech are evaluated under degraded acoustic conditions.

The experimental study will use the CREMA-D corpus, which contains 7,442 clips from 91 actors, including 48 male and 43 female speakers aged between 20 and 74 years, expressing six emotion categories: anger, disgust, fear, happiness, neutral, and sadness [2]. A manifest containing information on the speaker, emotion, intensity, sentence, duration, and sample rate will be created. The data will be divided into 100 speaker-disjoint training, validation, and test partitions to ensure reliable evaluation, with each speaker appearing in only one split. Family B – legacy and telephony codec degradations will be applied. Only the mismatched case will be considered. This will measure the performance loss caused by changes in audio quality after deployment. Speech features will be extracted using XLS-R, standardized using StandardScaler, and optionally reduced using Principal Component Analysis (PCA). Classification will be performed using Support Vector Machines (SVM), k-Nearest Neighbours (k-NN), Random Forest, and Multi-Layer Perceptron (MLP) models implemented with scikit-learn. Performance will be evaluated using macro-F1, accuracy, and confusion matrices, with the results from degraded audio compared against the clean-audio baseline.

The study is expected to quantify the effect of degradations on Speech Emotion Recognition (SER) under mismatched conditions. Performance differences relative to the clean-audio baseline will be analyzed to identify which degradation conditions and emotion categories are most affected.

## Scope

| Component | Setting |
|---|---|
| Corpus | CREMA-D (7,442 clips, 91 actors, 6 emotions) |
| Partitions | 100 frozen speaker-disjoint, class-stratified train/validation/test splits (64 / 9 / 18 actors) |
| Degradation | Family B: legacy and telephony codecs (G.711, G.726, G.722, GSM-FR, Opus, Speex, Codec2, MP3, AAC) plus an `identity` control |
| Evaluation arm | Mismatched only: train on clean audio, test on each degraded condition |
| Features | XLS-R (`facebook/wav2vec2-xls-r-300m`, pinned revision), `hidden_states[12]`, masked temporal mean + population std pooling, 2,048-dimensional vectors |
| Pre-processing | StandardScaler, optional PCA (fitted on the training split only) |
| Classifiers | SVM, k-NN, Random Forest, MLP (scikit-learn) |
| Metrics | Macro-F1 (primary), accuracy, per-class F1, confusion matrices, compared against the clean baseline |

## Plan

| Week | Estimated Date | Planned Tasks |
|---|---|---|
| 1–3 | 07 September 2026 – 25 September 2026 | **Project Definition and Planning:** Topic definition, initial discussion with supervisor, and work-plan preparation. |
| 4–5 | 28 September 2026 – 09 October 2026 | **Background and Preparation:** Literature review, CREMA-D dataset preparation and verification, manifest creation, speaker-disjoint partitioning. |
| 6–7 | 12 October 2026 – 23 October 2026 | **Audio Degradation:** Family B – Legacy and Telephony Codec Degradations implementation and validation. |
| 8–9 | 26 October 2026 – 06 November 2026 | **Feature Extraction and Preprocessing:** XLS-R feature extraction, StandardScaler preprocessing, Principal Component Analysis (PCA). |
| 10–11 | 09 November 2026 – 20 November 2026 | **Classification and Model Tuning:** Support Vector Machines (SVM), k-Nearest Neighbours (k-NN), Random Forest, and Multi-Layer Perceptron (MLP) implementation and tuning. |
| 12–13 | 23 November 2026 – 04 December 2026 | **Evaluation and Analysis:** Mismatched evaluation, performance analysis, comparison with clean-audio baseline. |
| 14–15 | 07 December 2026 – 18 December 2026 | **Finalization and Presentation:** Finalization, written report submission, and oral presentation. |

## Dataset

**CREMA-D** — Crowd-Sourced Emotional Multimodal Actors Dataset [2].

- 7,442 clips from 91 actors (48 male, 43 female, ages 20–74), 12 sentences

- Classes: anger (ANG), disgust (DIS), fear (FEA), happy (HAP), neutral (NEU), sad (SAD)

- Class counts: 1,271 per emotion, 1,087 for neutral; majority-class baseline 17.08%

- Audio: `AudioWAV/`, 16 kHz mono. The `AudioMP3/` folder is **not** used, because it is already lossily encoded.

- Licence: Open Database License (ODbL) 1.0

The audio is **not** included in this repository. Download it into `data/`:

```bash

git lfs install

git clone https://github.com/CheyneyComputerScience/CREMA-D.git data/CREMA-D

```

Expected location: `data/CREMA-D/AudioWAV/` containing 7,442 `.wav` files.

## Structure

The layout below preserves the existing Task 1–5 project inventory and adds Task 6. Task 4 contains **16 Python scripts**, Task 5 contains **24 Python scripts**, and Task 6 uses **five consolidated statistical processing and validation scripts**. The detailed script inventories and artifact descriptions are documented in `outputs/TASK 4/documentation/xlsr_300m/project_structure.md`, `outputs/TASK 5/documentation/project_structure.md`, and `outputs/TASK 6/documentation/project_structure.md`. The listed Task 4 files are its core extraction and storage modules; repeated Task 5 partition directories are abbreviated. The tree includes local artifacts that are excluded from Git.

```text
Audio-Quality-Degradation-on-Speech-Emotion-Recognition/
├── data/                                  # Local audio and features (excluded from Git)
│   ├── CREMA-D/
│   │   └── AudioWAV/                      # 7,442 original WAV recordings
│   ├── degraded_audio/
│   │   ├── identity/                      # 7,442 identity FLAC recordings
│   │   └── family_b/                      # 25 conditions, 186,050 FLAC recordings
│   └── features/
│       └── xlsr_300m/
│           ├── clean.npy                 # (7442, 2048), float16
│           ├── identity.npy              # (7442, 2048), float16
│           └── family_b/                 # 25 codec-specific .npy arrays
├── scripts/
│   ├── TASK 1/
│   │   └── build_manifest.py
│   ├── TASK 2/
│   │   ├── check_partition_input.py
│   │   ├── build_partitions.py
│   │   └── validate_partitions.py
│   ├── TASK 3/
│   │   ├── audio_paths.py
│   │   ├── codec_config.py
│   │   ├── generate_identity.py
│   │   ├── generate_identity_batch.py
│   │   └── generate_family_b.py
│   ├── TASK 4/                            # 16 Python scripts total
│   │   ├── t4_02_audio_loading.py
│   │   ├── t4_10_extract_full_clean.py
│   │   ├── t4_13_extract_full_identity.py
│   │   ├── t4_16_extract_full_family_b.py
│   │   ├── t4_09_family_b_processing.py
│   │   ├── t4_06_feature_storage.py
│   │   ├── t4_04_layer_selection.py
│   │   ├── t4_08_metadata_recording.py
│   │   ├── t4_07_reproducible_processing.py
│   │   ├── t4_05_temporal_pooling.py
│   │   ├── t4_03_xlsr_inference.py
│   │   └── ...                            # Additional Task 4 supporting scripts
│   ├── TASK 5/                            # 24 Python scripts total
│   │   ├── t5_01_partition_loader.py
│   │   ├── t5_02_feature_loader.py
│   │   ├── t5_03_mismatched_data.py
│   │   ├── t5_04_standard_scaler.py
│   │   ├── t5_05_pca.py
│   │   ├── t5_06_classifier_factory.py
│   │   ├── t5_07_mlp_early_stopping.py
│   │   ├── t5_08_result_recorder.py
│   │   ├── t5_09_pipeline_validation.py
│   │   ├── t5_10_stage1_search_plan.py
│   │   ├── t5_11_stage1_recorder.py
│   │   ├── t5_12_stage1_preprocessing.py
│   │   ├── t5_13_stage1_training_worker.py
│   │   ├── t5_14_stage1_search.py
│   │   ├── t5_15_stage1_auto_runner.py
│   │   ├── t5_16_stage1_trial.py
│   │   ├── t5_17_stage1_supervisor.py
│   │   ├── t5_18_stage1_selection.py
│   │   ├── t5_19_stage1_export.py
│   │   ├── t5_20_stage2_schedule.py
│   │   ├── t5_21_stage2_preprocessing.py
│   │   ├── t5_22_stage2_training.py
│   │   ├── t5_23_stage2_runner.py
│   │   └── t5_24_stage2_validation.py
│   └── TASK 6/                            # 5 Python scripts total
│       ├── t6_01_performance_aggregation.py
│       ├── t6_02_baseline_differences.py
│       ├── t6_03_statistical_significance.py
│       ├── t6_04_emotion_metrics.py
│       └── t6_05_final_validation.py
├── pilot/
│   ├── TASK 3/
│   │   ├── scripts/
│   │   │   ├── generate_g711_ulaw.py
│   │   │   ├── pilot_g711_ulaw.py
│   │   │   └── validate_g711_ulaw.py
│   │   └── output/                        # Pilot audio (excluded from Git)
│   └── TASK 6/                            # Prepared pilot directories
│       ├── scripts/
│       └── output/                        # Aggregation pilot runs within t6_01
├── outputs/
│   ├── TASK 1/
│   │   └── manifest.csv                   # 7,442 recording metadata entries
│   ├── TASK 2/
│   │   └── partitions/                    # 100 frozen splits (p000–p099)
│   ├── TASK 3/
│   │   ├── environment_versions.txt
│   │   ├── family_b_processing_record.txt
│   │   └── identity_generation.log
│   ├── TASK 4/
│   │   ├── metadata/xlsr_300m/
│   │   │   ├── clean.json
│   │   │   ├── identity.json
│   │   │   └── family_b/                  # 25 condition-specific JSON files
│   │   ├── validation/xlsr_300m/
│   │   │   └── final_validation_summary.md
│   │   └── documentation/xlsr_300m/
│   │       ├── extraction_methodology.md
│   │       ├── extraction_environment.md
│   │       ├── processing_results.md
│   │       └── project_structure.md
│   ├── TASK 5/
│   │   ├── documentation/
│   │   │   ├── classification_methodology.md
│   │   │   ├── classification_environment.md
│   │   │   ├── hyperparameter_selection.md
│   │   │   ├── processing_results.md
│   │   │   └── project_structure.md
│   │   ├── selection/
│   │   │   ├── preprocessing/             # Stage 1 preprocessing caches
│   │   │   ├── stage1_search_plan.csv
│   │   │   ├── stage1_search_metadata.json
│   │   │   ├── stage1_validation_results.csv
│   │   │   ├── stage1_configuration_ranking.csv
│   │   │   ├── stage1_selection_report.json
│   │   │   ├── stage1_selected_configurations.json
│   │   │   └── stage1_supervisor.log
│   │   ├── results/
│   │   │   ├── preprocessing/             # Stage 2 preprocessing caches
│   │   │   ├── stage2_model_fit_schedule.csv
│   │   │   ├── stage2_evaluation_schedule.csv
│   │   │   ├── stage2_schedule_report.json
│   │   │   └── stage2/
│   │   │       ├── mismatched_results.csv
│   │   │       ├── stage2_supervisor.log
│   │   │       └── confusions/           # 10,800 confusion matrices
│   │   │           ├── knn/              # p000–p099
│   │   │           ├── mlp/              # p000–p099
│   │   │           ├── random_forest/    # p000–p099
│   │   │           └── svm/              # p000–p099
│   │   └── validation/
│   │       ├── final_validation_summary.json
│   │       └── final_validation_summary.md
│   └── TASK 6/
│       ├── results/                      # 10 validated CSV datasets
│       │   ├── performance_aggregation.csv
│       │   ├── clean_baseline.csv
│       │   ├── paired_baseline_differences.csv
│       │   ├── aggregated_baseline_differences.csv
│       │   ├── statistical_significance.csv
│       │   ├── partition_emotion_f1.csv
│       │   ├── aggregated_emotion_f1.csv
│       │   ├── paired_emotion_differences.csv
│       │   ├── aggregated_emotion_differences.csv
│       │   └── aggregated_confusion_matrices.csv
│       ├── validation/
│       │   ├── partition_metric_verification.md
│       │   ├── performance_aggregation_verification.json
│       │   ├── baseline_differences_verification.json
│       │   ├── statistical_significance_verification.json
│       │   ├── emotion_metrics_verification.json
│       │   ├── final_metrics_validation.json
│       │   └── final_metrics_validation.md
│       └── documentation/
│           ├── statistical_methodology.md
│           ├── environment_information.md
│           ├── aggregation_results.md
│           ├── statistical_limitations.md
│           └── project_structure.md
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

## Configuration

```bash

git clone https://github.com/ruvejdagjyrevci/Audio-Quality-Degradation-on-Speech-Emotion-Recognition.git

cd Audio-Quality-Degradation-on-Speech-Emotion-Recognition

python -m venv .venv

# Windows:

.venv\Scripts\activate

# Linux / macOS:

source .venv/bin/activate

python -m pip install -r requirements.txt

```

## Reproduction

### Task 1 — Manifest

```bash

python "scripts/TASK 1/t1_01_build_manifest.py"

```

Produces `outputs/TASK 1/manifest.csv` with columns `path, speaker_id, emotion, intensity, sentence, duration_s, sample_rate`, and checks 7,442 rows, 91 speakers, and the exact class counts.

### Task 2 — Speaker-disjoint partitions

```bash

python "scripts/TASK 2/t2_01_check_partition_input.py"

python "scripts/TASK 2/t2_02_build_partitions.py"

python "scripts/TASK 2/t2_03_validate_partitions.py"

```

Generates 100 partitions (base seed 1000, partition *p* uses seed 1000 + *p*). Each split is speaker-disjoint, and every split's class proportions stay within 1.0 percentage point of the global distribution (observed maximum: 0.124 pp).

**The partition files are frozen and committed.** Do not regenerate them: a different library version could produce different splits and silently invalidate all results. Use the committed files.

### Task 3 — Audio Quality Degradation (Family B)

**1. Verify codec configurations and audio paths**

```bash

python "scripts/TASK 3/codec_config.py"

python "scripts/TASK 3/audio_paths.py"

python "scripts/TASK 3/t3_03_generate_family_b.py"

```

Validates the 25 Family B codec configurations, output paths, and FFmpeg encoding arguments without generating audio.

**2. Generate identity-control recordings**

```bash

python "scripts/TASK 3/t3_02_generate_identity_batch.py" --all

```

Generates 7,442 lossless identity FLAC recordings under `data/degraded_audio/identity/`, preserving the original PCM samples.

**3. Generate the complete Family B dataset**

```bash

python -c "import sys; sys.path.insert(0, 'scripts/TASK 3'); from t3_03_generate_family_b import generate_family_b_batch; generate_family_b_batch()"

```

Applies all 25 codec conditions independently to the 7,442 original CREMA-D recordings, generating **186,050 FLAC files** under `data/degraded_audio/family_b/`.

Every output is restored to 16 kHz, mono, 16-bit audio with its original sample count preserved. Existing non-empty outputs are skipped to support safe resumption.

**4. Final validation**

The generated dataset was independently validated for file counts, readability, FLAC properties, sample-count preservation, and bit-exact identity controls.

All validation checks passed. The processing settings, software versions, and observed warnings are documented in:

`outputs/TASK 3/family_b_processing_record.txt`

**Final result:** 186,050 codec-degraded FLAC recordings and 7,442 identity controls, totaling **193,492 validated FLAC recordings**.

*Note: The original CREMA-D recordings must be available locally under `data/CREMA-D/AudioWAV/`. Audio datasets are excluded from GitHub. The final validation was performed through separate verification commands rather than a dedicated Task 3 validation script.*

### Task 4 — XLS-R Feature Extraction

Task 4 converts the original CREMA-D recordings, the lossless identity controls, and the **25 Family B codec conditions** into fixed-length speech representations. All conditions use the **same pretrained model revision, preprocessing, hidden-layer selection and pooling strategy**. Task 4 performs feature extraction only; StandardScaler, optional PCA, classifier training and mismatched evaluation belong to subsequent tasks.

**1. Environment and input requirements**

Run commands from the repository root with the virtual environment activated and dependencies installed as described in [Configuration](#configuration). The extraction environment is recorded in `outputs/TASK 4/documentation/xlsr_300m/extraction_environment.md` (Windows 11, CPU-only; Python 3.14.7 and the recorded library versions). The `requirements.txt` dependency review is a separate documentation task; consult the environment record for the versions used in the completed extraction.

Before running XLS-R, the following inputs must exist:

- `outputs/TASK 1/manifest.csv` — 7,442 rows, defining the canonical feature-row order.
- `data/CREMA-D/AudioWAV/` — 7,442 clean WAV recordings.
- `data/degraded_audio/identity/` — 7,442 lossless FLAC controls.
- `data/degraded_audio/family_b/<condition_id>/` — 7,442 FLAC recordings for each of the 25 codec conditions.
- `scripts/TASK 3/codec_config.py` — the authoritative Family B condition identifiers.

All audio inputs must be **16 kHz mono**. The extraction code checks the sample rate and rejects invalid recordings; it does not silently resample files during Task 4.

**2. Extraction configuration**

| Setting | Value |
|---|---|
| Pretrained model | `facebook/wav2vec2-xls-r-300m` |
| Model revision | `1a640f32ac3e39899438a2931f9924c02f080a54` |
| Hidden-state index | `12` (`hidden_states[12]`) |
| Hidden size | 1,024 per frame |
| Pooling | Masked temporal mean and population standard deviation; padded frames excluded |
| Feature size | 2,048 (`1024 mean + 1024 std`) |
| Output type | NumPy `.npy`, `float16` |
| Inference | CPU, batch size 1, evaluation mode, no gradients |
| Random seed | 42 |
| Array ordering | Exactly the order of `outputs/TASK 1/manifest.csv` |

**3. Extract Clean and Identity features**

Run each command from the project root:

```powershell
python "scripts/TASK 4/t4_10_extract_full_clean.py"
python "scripts/TASK 4/t4_13_extract_full_identity.py"
```

Expected final outputs:

```text
data/features/xlsr_300m/clean.npy
data/features/xlsr_300m/identity.npy
```

**4. Extract Family B features**

To process a single condition (example: G.711 μ-law):

```powershell
python "scripts/TASK 4/t4_16_extract_full_family_b.py" --condition g711_ulaw
```

On Windows PowerShell, the full set can be processed using the condition identifiers from the Task 3 configuration. Already-finalized feature arrays are skipped by this driver rather than deliberately recomputed:

```powershell
$conditions = python -c "import sys; sys.path.insert(0, 'scripts/TASK 3'); from codec_config import CODEC_CONDITIONS; print('\n'.join(CODEC_CONDITIONS))"

foreach ($condition in $conditions) {
    $output = "data/features/xlsr_300m/family_b/$condition.npy"
    if (Test-Path $output) {
        Write-Host "Skipping completed condition: $condition"
        continue
    }
    python "scripts/TASK 4/t4_16_extract_full_family_b.py" --condition $condition
    if ($LASTEXITCODE -ne 0) { throw "Extraction failed: $condition" }
}
```

These extraction runs are computationally intensive on CPU. The Family B script uses checkpointed processing and supports safe resumption after interruption. Inspect and validate existing outputs before deciding whether they should be regenerated.

**5. Output and metadata files**

Each of the 27 conditions produces one feature array of shape `(7442, 2048)` with `float16` elements and one JSON metadata file:

```text
data/features/xlsr_300m/clean.npy
data/features/xlsr_300m/identity.npy
data/features/xlsr_300m/family_b/<condition_id>.npy

outputs/TASK 4/metadata/xlsr_300m/clean.json
outputs/TASK 4/metadata/xlsr_300m/identity.json
outputs/TASK 4/metadata/xlsr_300m/family_b/<condition_id>.json
```

The total is **27 arrays × 7,442 recordings = 200,934 feature vectors**. Audio recordings and large feature arrays are generated or stored locally and are not distributed through this repository.

**6. Validate final outputs**

From the repository root, run this **read-only** PowerShell check of array completeness, dimensions, numerical integrity, metadata association, manifest checksum and clean/identity bitwise equality:

```powershell
@'
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path("scripts/TASK 3").resolve()))
from codec_config import CODEC_CONDITIONS

root = Path("data/features/xlsr_300m")
metadata_root = Path("outputs/TASK 4/metadata/xlsr_300m")
manifest_hash = hashlib.sha256(Path("outputs/TASK 1/manifest.csv").read_bytes()).hexdigest()
conditions = ["clean", "identity", *CODEC_CONDITIONS]
assert len(conditions) == 27

for condition in conditions:
    family = condition not in ("clean", "identity")
    feature = (root / "family_b" / f"{condition}.npy") if family else (root / f"{condition}.npy")
    meta_path = (metadata_root / "family_b" / f"{condition}.json") if family else (metadata_root / f"{condition}.json")
    arr = np.load(feature, mmap_mode="r", allow_pickle=False)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert arr.shape == (7442, 2048) and arr.dtype == np.float16, condition
    for start in range(0, 7442, 256):
        assert np.isfinite(arr[start:start + 256]).all(), condition
    assert meta["condition_id"] == condition, condition
    assert meta["feature_file"] == feature.as_posix(), condition
    assert meta["manifest_sha256"] == manifest_hash, condition

clean = np.load(root / "clean.npy", mmap_mode="r", allow_pickle=False)
identity = np.load(root / "identity.npy", mmap_mode="r", allow_pickle=False)
assert np.array_equal(clean.view(np.uint16), identity.view(np.uint16))
print("PASSED: 27 arrays, 27 metadata records, finite features, clean/identity equality")
'@ | python -
```

This is a quick saved-output check, not a substitute for reviewing the full extraction code and validation procedure. The completed Task 4.7 validation, including the code-based check of manifest row alignment, is documented in:

`outputs/TASK 4/validation/xlsr_300m/final_validation_summary.md`

Additional documentation:

- `outputs/TASK 4/documentation/xlsr_300m/extraction_methodology.md` — audio preparation, XLS-R layer selection and pooling.
- `outputs/TASK 4/documentation/xlsr_300m/extraction_environment.md` — operating system, processor, Python and package versions.
- `outputs/TASK 4/documentation/xlsr_300m/processing_results.md` — completed conditions, counts and processing observations.
- `outputs/TASK 4/documentation/xlsr_300m/project_structure.md` — complete verified inventory of Task 4 source and output locations.

### Task 5 — Classification and Mismatched Evaluation

Task 5 trains and evaluates four scikit-learn classifier families on the 2,048-dimensional XLS-R features generated in Task 4. Models are trained on **clean speech only**, with StandardScaler and optional PCA fitted only on each partition's training data. Evaluation uses the existing 100 frozen speaker-disjoint partitions and 27 conditions: clean, identity, and 25 Family B codecs.

**1. Prerequisites and environment**

Run from the repository root in an activated virtual environment. Confirm that the Task 1 manifest, the committed Task 2 partitions, and **all 27 Task 4 XLS-R feature arrays** exist before executing the classification pipeline:

```text
data/features/xlsr_300m/clean.npy
data/features/xlsr_300m/identity.npy
data/features/xlsr_300m/family_b/<condition_id>.npy
outputs/TASK 2/partitions/
```

Each feature array must contain 7,442 rows in the canonical manifest order and 2,048 columns. The experiment was completed on Windows 11 with Python 3.14.7 and scikit-learn 1.9.1; the full recorded environment and other dependencies are in `outputs/TASK 5/documentation/classification_environment.md`. Verify dependency compatibility with that record rather than assuming a fresh `requirements.txt` installation reproduces the exact original environment.

**2. Stage 1 — Hyperparameter search and selection**

The frozen search includes 82 hyperparameter combinations and six PCA choices (`None`, 16, 32, 64, 128, 256). Across five selection partitions (`p000`–`p004`), this yields **2,460 validation trials**. Configurations are ranked by **mean clean-validation macro-F1**; test data is never used for selection.

The completed search, its ranking, and four selected configurations are already saved in `outputs/TASK 5/selection/`. **Do not rerun this CPU-intensive search merely to verify the existing results.** For a fresh reproduction after verifying the prerequisites, the relevant execution and selection entry points are:

```powershell
python -u "scripts/TASK 5/t5_17_stage1_supervisor.py" --workers 4 --timeout-seconds 14400 --retry-timeout-seconds 14400
python "scripts/TASK 5/t5_18_stage1_selection.py" --action select
python "scripts/TASK 5/t5_19_stage1_export.py" --action export
```

The supervisor supports checkpoint-based continuation and preserves completed trial results. The final selected configurations are saved in `outputs/TASK 5/selection/stage1_selected_configurations.json`. See `outputs/TASK 5/documentation/hyperparameter_selection.md` for the complete search grid and results. Long-running linear SVM candidates previously required extended timeouts; the command above is for intentional full reproduction only.

**3. Stage 2 — Full mismatched evaluation**

The frozen schedule contains **400 fitted models** (four classifiers × 100 partitions) and **10,800 evaluations** (400 models × 27 conditions). The selected hyperparameters are reused across all 100 partitions rather than independently retuned for each partition.

To inspect existing Stage 2 inputs without starting training, use the validation interfaces:

```powershell
python "scripts/TASK 5/t5_20_stage2_schedule.py" --action validate-inputs
python "scripts/TASK 5/t5_21_stage2_preprocessing.py" --action validate-interface
```

For a **fresh, intentional execution** with the prerequisite artifacts in place, build the frozen schedule and run the checkpoint-aware supervisor:

```powershell
python "scripts/TASK 5/t5_20_stage2_schedule.py" --action build
python -u "scripts/TASK 5/t5_23_stage2_runner.py" --action run --workers 4 --timeout-seconds 7200
```

The runner continues from saved evaluations; it must not be used unnecessarily on a validated, completed experiment. Its completed outputs are `outputs/TASK 5/results/stage2/mismatched_results.csv` and the condition-level confusion matrices beneath `outputs/TASK 5/results/stage2/confusions/`.

**4. Final validation**

To repeat the full Task 5.7 validation, including the four representative model reproducibility checks on partition `p037`:

```powershell
python "scripts/TASK 5/t5_24_stage2_validation.py"
```

This full validation **re-trains four representative models** as an integrity check. To run the validation without that retraining step:

```powershell
python "scripts/TASK 5/t5_24_stage2_validation.py" --skip-reproducibility
```

The saved final validation report recorded **9/9 checks passed**, **10,800/10,800 evaluations**, **10,800 confusion matrices**, and **zero unresolved failed models**. The report is available at:

```text
outputs/TASK 5/validation/final_validation_summary.md
outputs/TASK 5/validation/final_validation_summary.json
```

**5. Documentation and processing records**

The Task 5 documentation is maintained in `outputs/TASK 5/documentation/`:

- `classification_methodology.md` — mismatched protocol, preprocessing isolation, and model evaluation.
- `classification_environment.md` — recorded hardware, versions, and execution settings.
- `hyperparameter_selection.md` — search grids, five-partition selection results, and PCA explained variance.
- `processing_results.md` — completed trial counts, fitting times, timeouts, and recovery evidence.
- `project_structure.md` — complete Task 5 script and output inventory.

Stage 1 and Stage 2 supervisor logs preserve execution and checkpoint evidence. The reported fitting-time totals are **59.39 accumulated hours** for the Stage 1 search and **9.92 accumulated hours** for Stage 2; these sums are not wall-clock elapsed time because execution was parallelized and interrupted/resumed.

**Reproducibility boundary:** The repository cannot reproduce Task 5 from lightweight code and metadata alone. The CREMA-D inputs, frozen partitions, 27 Task 4 feature arrays, and compatible Python environment must also be available. Large generated artifacts may be omitted from GitHub and retained locally.

### Task 6 — Metrics and Statistical Evaluation

Task 6 converts the **10,800 validated mismatched evaluations** from Task 5 into statistical datasets for Task 7. It verifies the recorded metrics, aggregates performance across the 100 frozen partitions, calculates paired differences relative to clean speech, performs statistical significance testing, and summarizes emotion-specific F1 scores and confusion matrices. **No audio generation, feature extraction, preprocessing fitting or model retraining is required.**

**1. Prerequisites and environment**

Run from the repository root in the existing virtual environment. Consult `outputs/TASK 6/documentation/environment_information.md` for the recorded Python, NumPy, pandas, SciPy and scikit-learn versions, hardware and execution settings. The required calculation inputs are:

```text
outputs/TASK 2/partitions/                 # 100 frozen partition JSON files
outputs/TASK 5/results/stage2/mismatched_results.csv
outputs/TASK 5/results/stage2/confusions/  # 10,800 original 6 × 6 matrices
```

Final validation additionally requires the Task 5 selection artifacts and schedule metadata, `outputs/TASK 5/validation/final_validation_summary.json`, the Task 6.3 report `outputs/TASK 6/validation/partition_metric_verification.md`, and access to the Task 5 Git reference history. The recorded Task 5 reference commit is `316255606cf849da83d09ac2a7e67a4c9455bc89`. Retain the original Task 5 artifacts locally, including Git-excluded binary files, for preservation checks. Do not regenerate the frozen partitions or overwrite the Task 5 results.

**2. Metric verification and statistical configuration**

Task 6.3 rechecked the original accuracy, macro-F1 and per-class F1 scores against the saved confusion matrices before aggregation. All 10,800 evaluation records and 64,800 per-class scores were verified within the numerical tolerance, and all 400 clean–identity metric pairs matched exactly. The evidence is recorded in `outputs/TASK 6/validation/partition_metric_verification.md`.

| Setting | Value |
|---|---|
| Primary metric | Macro-F1 (equal weight across the six emotion classes) |
| Secondary metric | Accuracy |
| Accuracy reference levels | Uniform random: 1/6 (16.67%); corpus majority class: 1,271/7,442 (17.08%) |
| Aggregation | Equal weight per partition; 100 partitions per group |
| Summary statistics | Arithmetic mean, sample standard deviation (`ddof=1`), empirical 2.5th and 97.5th percentiles (linear interpolation) |
| Paired difference | Condition metric minus clean metric, paired by classifier and partition |
| Significance test | Two-sided Wilcoxon signed-rank; `zero_method="wilcox"`, `method="auto"`, no continuity correction |
| Test-input precision | Differences rounded to 12 decimal places for rank calculations only; all-zero convention: statistic 0, p-value 1 |
| Significance level | 0.05 |
| Multiple comparisons | Holm correction within each classifier's 25 codec comparisons, plus global Holm correction across 100 comparisons per metric |
| Emotion order | ANG, DIS, FEA, HAP, NEU, SAD |
| Numerical acceptance tolerance | 1e-12 |

The chance-level references apply to accuracy, not macro-F1. Negative paired differences indicate deterioration; positive differences indicate improvement. Scores and differences remain on their original scale (multiply differences by 100 for percentage points). Clean and identity are retained as controls, but both are excluded from the substantive codec significance tests. Macro-F1 and accuracy are separate testing families, yielding 100 primary and 100 secondary tests.

**3. Generate statistical outputs**

For an intentional regeneration of the Task 6 statistical datasets, execute the four processing scripts in order:

```powershell
python "scripts/TASK 6/t6_01_performance_aggregation.py"
python "scripts/TASK 6/t6_02_baseline_differences.py"
python "scripts/TASK 6/t6_03_statistical_significance.py"
python "scripts/TASK 6/t6_04_emotion_metrics.py"
```

The first script incorporates the lightweight aggregation pilot (five conditions, 500 existing evaluation records) before processing the complete dataset. The second calculates the paired differences and aggregates them, the third performs the Wilcoxon tests and Holm corrections, and the fourth produces emotion-level and confusion-matrix datasets. Each script verifies its inputs and saved outputs and writes a corresponding JSON verification report. The scripts write Task 6 outputs only; the original Task 5 results are read-only inputs.

These commands regenerate the Task 6 datasets. If the validated datasets already exist and the objective is only to verify or reproduce them, use the final validation procedure below instead.

**4. Statistical datasets**

The following ten CSV files are saved in `outputs/TASK 6/results/`:

| Dataset | Rows | Contents |
|---|---:|---|
| `performance_aggregation.csv` | 108 | Classifier–condition accuracy and macro-F1 summaries |
| `clean_baseline.csv` | 400 | Clean reference records |
| `paired_baseline_differences.csv` | 10,400 | Paired performance differences (10,000 codec and 400 identity comparisons) |
| `aggregated_baseline_differences.csv` | 104 | Summaries of paired differences |
| `statistical_significance.csv` | 200 | Wilcoxon statistics, raw p-values, adjusted p-values and significance flags |
| `partition_emotion_f1.csv` | 64,800 | Partition-level per-class F1 and support |
| `aggregated_emotion_f1.csv` | 648 | Emotion-level F1 summaries |
| `paired_emotion_differences.csv` | 62,400 | Paired emotion-specific F1 differences |
| `aggregated_emotion_differences.csv` | 624 | Summaries of emotion-specific differences |
| `aggregated_confusion_matrices.csv` | 3,888 | Long-format cells for 108 aggregated 6 × 6 confusion matrices |
| **Total** | **143,572** | |

Confusion matrices retain pooled raw counts, pooled row-normalized fractions, and the equally weighted mean of partition-level row-normalized matrices. Rows represent true emotions and columns represent predicted emotions. Pooled counts include repeated test observations, not unique recordings. The mean partition-level F1 is not replaced by F1 calculated from pooled counts.

**5. Final statistical validation and reproducibility**

To validate the existing datasets without overwriting them or retraining any models:

```powershell
python "scripts/TASK 6/t6_05_final_validation.py"
```

The validation script checks completeness, aggregation accuracy, paired comparisons, statistical tests and edge cases, emotion-level metrics, clean–identity consistency and source preservation. It regenerates the four processing stages in an isolated temporary workspace, compares all ten reproduced CSV datasets against the existing results and removes the workspace. The completed execution established:

- **10/10 datasets** and **143,572 rows** verified, with zero numerical discrepancies.
- **200 statistical tests** and **400 Holm adjustments** verified; additional zero-difference and tied-rank edge cases passed.
- **10,800 source confusion matrices** checked, with exact clean–identity consistency.
- **10/10 CSV datasets and 4/4 calculation verification reports reproduced byte-identically** within the recorded software environment.
- **41 Git-tracked Task 5 files** matched the reference commit; seven historical checksum checks passed.
- **11,069 protected files** remained unchanged during final validation.

The final status is **PASSED WITH HISTORICAL LIMITATION**. No source modification was detected, but 10,909 files lacked independently established pre-Task-6 checksum evidence; the confusion-matrix inventory was verified against its Task 6.7 baseline. This is a limitation of retrospective source-preservation evidence, not a detected numerical failure. The three pandas deprecation warnings from Task 6.5 were documented and had no identified numerical impact.

The final validation evidence is saved in:

```text
outputs/TASK 6/validation/final_metrics_validation.json
outputs/TASK 6/validation/final_metrics_validation.md
```

**6. Documentation and Task 7 inputs**

The Task 6 documentation is maintained in `outputs/TASK 6/documentation/`:

- `statistical_methodology.md` — metric definitions, aggregation, paired comparisons, statistical testing and normalization.
- `environment_information.md` — installed software versions, hardware and execution settings.
- `aggregation_results.md` — verified output inventory, data schemas, descriptive baseline results and statistical testing coverage.
- `statistical_limitations.md` — limitations of inference, repeated partitions, hyperparameter selection, software compatibility and historical preservation.
- `project_structure.md` — Task 6 script and artifact inventory.

Terminal execution evidence is to be preserved in `terminal_evidence.md` during final documentation. Task 7 uses the validated statistical datasets directly; it does not need to reload or retrain classification models. Scientific interpretation, codec robustness comparisons and visualizations are reserved for Task 7.

**Reproducibility boundary:** The repository distributes lightweight code, statistical datasets and validation documentation. The full statistical calculation and final validation pipeline requires the original Task 5 CSV, the 10,800 local confusion matrices, frozen partitions and the recorded software environment, plus the provenance inputs listed above for final validation. A GitHub clone alone cannot reproduce the full pipeline when excluded local artifacts are unavailable. Byte-identical reproducibility is established for the recorded environment, not guaranteed across operating systems or library versions.


### Task 7 — Analysis and Visualization

Task 7 analyzes the validated experimental and statistical results from Tasks 5 and 6. The analysis covers experimental design, hyperparameter selection, PCA dimensionality, codec degradation, classifier robustness, statistical significance, emotion vulnerability and classification error patterns. No additional feature extraction, model training or hypothesis testing is performed.

**1. Analysis implementation**

| Subtask | Description |
|---|---|
| 7.1 | Analysis preparation and visualization configuration |
| 7.2 | Experimental design visualization |
| 7.3 | Hyperparameter and PCA analysis |
| 7.4 | Overall performance and degradation analysis |
| 7.5 | Classifier robustness analysis |
| 7.6 | Statistical significance analysis |
| 7.7 | Emotion-level and confusion-matrix analysis |
| 7.8 | Figure generation and reproducibility validation |

**2. Reproduction**

Run the consolidated analysis pipeline from the repository root with the virtual environment activated:

```powershell
python "scripts/TASK 7/t7_08_generate_all_figures.py"
```

The script executes the seven preceding analysis scripts, regenerates the figures and analytical tables, and verifies numerical and visual reproducibility against existing outputs.

The validated Task 1–6 artifacts, required local feature and preprocessing files, and compatible software environment must be available.

**3. Generated outputs**

| Output | Quantity |
|---|---:|
| Principal scientific figures | 39 |
| Supplementary normalized confusion matrices | 108 |
| Total PNG figures (300 DPI) | 147 |
| Analytical CSV tables | 25 |
| Python analysis and validation scripts | 8 |

All outputs are stored in `outputs/TASK 7/`, organized into `figures/`, `tables/`, `documentation/`, and `validation/`.

**4. Final validation**

All 30 implementation activities were completed successfully. The 147 PNG figures were reproduced pixel-identically, all 25 analytical tables were reproduced numerically, and zero numerical discrepancies were detected. Final visual inspection was completed.

The consolidated documentation is available in:

- `outputs/TASK 7/documentation/figure_inventory.csv`
- `outputs/TASK 7/documentation/figure_captions.md`
- `outputs/TASK 7/documentation/figure_gallery.html`
- `outputs/TASK 7/validation/figure_generation_verification.json`


## Progress

| Task | Description | Status |
|---|---|---|
| 1 | Dataset and manifest | Done |
| 2 | 100 speaker-disjoint partitions | Done |
| 3 | Family B codec degradation | Done |
| 4 | XLS-R feature extraction | Done |
| 5 | Classification (SVM, k-NN, RF, MLP) | Done |
| 6 | Metrics and statistics | Done |
| 7 | Analysis and report | Done |

## Limitations

CREMA-D is acted, studio-recorded North American English speech. All conclusions apply to that recording setting and should not be generalised to spontaneous or other-language speech without further experiments.

The current experimental scope is limited to Family B codec degradation, XLS-R representations and selected clean-trained classifiers evaluated under mismatched conditions. The 100 speaker-disjoint partitions reuse speakers and recordings across partitions, so they do not represent 100 independent experimental replications. Wilcoxon p-values, including Holm-adjusted values, are therefore exploratory. Empirical percentile intervals describe partition-level variability rather than confidence intervals for the estimated mean. Hyperparameters selected on five clean-validation partitions are reused across all 100 partitions; the design is not fully nested cross-validation. See `outputs/TASK 6/documentation/statistical_limitations.md` for the complete statistical and reproducibility limitations.

## References

1. Schuller, B. W. (2018). Speech Emotion Recognition: Two Decades in a Nutshell, Benchmarks, and Ongoing Trends. *Communications of the ACM* 61(5):90–99.

2. Cao, H. et al. (2014). CREMA-D: Crowd-Sourced Emotional Multimodal Actors Dataset. *IEEE Transactions on Affective Computing* 5(4):377–390.

3. Babu, A. et al. (2021). XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale. arXiv:2111.09296.

4. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research* 12:2825–2830.

## License

Code in this repository is released under the MIT Licence (see `LICENSE`).

CREMA-D and data derived from it (the manifest and partition files) are subject to the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/).

## Information

MSc Project Laboratory x Computer Science Engineering / Data Science and Artificial Intelligence (AI)<br>

Budapest University of Technology and Economics<br>

Faculty of Electrical Engineering and Informatics<br>

Department of Telecommunications and Artificial Intelligence<br>

Autumn 2026

## Author

Ruvejda Gjyrevci, BSc
