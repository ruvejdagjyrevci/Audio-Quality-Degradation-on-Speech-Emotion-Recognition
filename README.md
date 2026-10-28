# Audio-Quality Degradation in Speech Emotion Recognition

Semester project (Project Laboratory 1, MSc) studying how controlled, reproducible audio quality degradation affects Speech Emotion Recognition (SER).

Speech emotion recognition is deployed in call centres, in-car assistants and voice agents, where audio has already passed through codecs, noisy rooms and signal processing. Published SER results, however, are mostly measured on clean studio recordings. This project measures the gap: models trained on clean speech are evaluated on degraded versions of the same speech, and the loss in performance is quantified per degradation condition and per emotion class.

## Semester 1 scope

| Component | Semester 1 setting |
|---|---|
| Corpus | CREMA-D (7,442 clips, 91 actors, 6 emotions) |
| Partitions | 100 frozen speaker-disjoint, class-stratified train/validation/test splits (64 / 9 / 18 actors) |
| Degradation | Family B: legacy and telephony codecs (G.711, G.726, G.722, GSM-FR, Opus, Speex, Codec2, MP3, AAC) plus an `identity` control |
| Evaluation arm | Mismatched only: train on clean audio, test on each degraded condition |
| Features | XLS-R (`facebook/wav2vec2-xls-r-300m`), mid-layer hidden states, mean + std pooling |
| Preprocessing | StandardScaler, optional PCA (fitted on the training split only) |
| Classifiers | SVM, k-NN, Random Forest, MLP (scikit-learn) |
| Metrics | Macro-F1 (primary), accuracy, per-class F1, confusion matrices, compared against the clean baseline |

Further degradation families (bandwidth, additive noise, dynamics), further embedding models (Whisper, emotion2vec+, eGeMAPS) and the matched arm are planned for Semester 2.

## Dataset

**CREMA-D** — Crowd-Sourced Emotional Multimodal Actors Dataset.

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

## Repository structure

```
Audio-Quality-Degradation-on-Speech-Emotion-Recognition/
├── data/                         # CREMA-D audio (not tracked by git)
├── scripts/
│   ├── TASK 1/
│   │   └── build_manifest.py
│   └── TASK 2/
│       ├── check_partition_input.py
│       ├── build_partitions.py
│       └── validate_partitions.py
├── outputs/
│   ├── TASK 1/
│   │   └── manifest.csv          # one row per clip
│   └── TASK 2/
│       └── partitions/           # p000.json … p099.json (frozen)
├── requirements.txt
├── LICENSE
└── README.md
```

## Setup

```bash
git clone https://github.com/ruvejdagjyrevci/Audio-Quality-Degradation-on-Speech-Emotion-Recognition.git
cd Audio-Quality-Degradation-on-Speech-Emotion-Recognition
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the pipeline

### Task 1 — Manifest

```bash
python "scripts/TASK 1/build_manifest.py"
```

Produces `outputs/TASK 1/manifest.csv` with columns `path, speaker_id, emotion, intensity, sentence, duration_s, sample_rate`, and checks 7,442 rows, 91 speakers and the exact class counts.

### Task 2 — Speaker-disjoint partitions

```bash
python "scripts/TASK 2/check_partition_input.py"
python "scripts/TASK 2/build_partitions.py"
python "scripts/TASK 2/validate_partitions.py"
```

Generates 100 partitions (base seed 1000, partition *p* uses seed 1000 + *p*). Each split is speaker-disjoint, and every split's class proportions stay within 1.0 percentage point of the global distribution (observed maximum: 0.124 pp).

**The partition files are frozen and committed.** Do not regenerate them: a different library version could produce different splits and silently invalidate all results. Use the committed files.

## Progress

| Task | Description | Status |
|---|---|---|
| 1 | Dataset and manifest | Done |
| 2 | 100 speaker-disjoint partitions | Done |
| 3 | Family B codec degradation | Planned |
| 4 | XLS-R feature extraction | Planned |
| 5 | Classification (SVM, k-NN, RF, MLP) | Planned |
| 6 | Metrics and statistics | Planned |
| 7 | Analysis and report | Planned |

## Limitations

CREMA-D is acted, studio-recorded North American English speech. All conclusions apply to that recording setting and should not be generalised to spontaneous or other-language speech without further experiments.

## References

1. Cao, H. et al. (2014). CREMA-D: Crowd-Sourced Emotional Multimodal Actors Dataset. *IEEE Transactions on Affective Computing* 5(4):377–390.
2. Babu, A. et al. (2021). XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale. arXiv:2111.09296.
3. Schuller, B. W. (2018). Speech Emotion Recognition: Two Decades in a Nutshell, Benchmarks, and Ongoing Trends. *Communications of the ACM* 61(5):90–99.
4. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research* 12:2825–2830.

## Licence

Code in this repository is released under the MIT Licence (see `LICENSE`).
CREMA-D and data derived from it (the manifest and partition files) are subject to the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/).

## Author

Ruvejda Gjyrevci
