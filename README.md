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

The layout below summarizes the dataset, extraction code and outputs. Task 4 contains **16 Python scripts**; the complete script inventory is recorded in `outputs/TASK 4/documentation/xlsr_300m/project_structure.md`. The listed Task 4 files are the core extraction and storage modules.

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
│   └── TASK 4/                            # 16 Python scripts total
│       ├── t4_02_audio_loading.py
│       ├── t4_10_extract_full_clean.py
│       ├── t4_13_extract_full_identity.py
│       ├── t4_16_extract_full_family_b.py
│       ├── t4_09_family_b_processing.py
│       ├── t4_06_feature_storage.py
│       ├── t4_04_layer_selection.py
│       ├── t4_08_metadata_recording.py
│       ├── t4_07_reproducible_processing.py
│       ├── t4_05_temporal_pooling.py
│       ├── t4_03_xlsr_inference.py
│       └── ...                            # Additional Task 4 supporting scripts
├── pilot/
│   └── TASK 3/
│       ├── scripts/
│       │   ├── generate_g711_ulaw.py
│       │   ├── pilot_g711_ulaw.py
│       │   └── validate_g711_ulaw.py
│       └── output/                        # Pilot audio (excluded from Git)
├── outputs/
│   ├── TASK 1/
│   │   └── manifest.csv                   # 7,442 recording metadata entries
│   ├── TASK 2/
│   │   └── partitions/                    # 100 frozen splits (p000–p099)
│   ├── TASK 3/
│   │   ├── environment_versions.txt
│   │   ├── family_b_processing_record.txt
│   │   └── identity_generation.log
│   └── TASK 4/
│       ├── metadata/xlsr_300m/
│       │   ├── clean.json
│       │   ├── identity.json
│       │   └── family_b/                  # 25 condition-specific JSON files
│       ├── validation/xlsr_300m/
│       │   └── final_validation_summary.md
│       └── documentation/xlsr_300m/
│           ├── extraction_methodology.md
│           ├── extraction_environment.md
│           ├── processing_results.md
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

## Progress

| Task | Description | Status |
|---|---|---|
| 1 | Dataset and manifest | Done |
| 2 | 100 speaker-disjoint partitions | Done |
| 3 | Family B codec degradation | Done |
| 4 | XLS-R feature extraction | Ongoing |
| 5 | Classification (SVM, k-NN, RF, MLP) | Planned |
| 6 | Metrics and statistics | Planned |
| 7 | Analysis and report | Planned |

## Limitations

CREMA-D is acted, studio-recorded North American English speech. All conclusions apply to that recording setting and should not be generalised to spontaneous or other-language speech without further experiments.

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
