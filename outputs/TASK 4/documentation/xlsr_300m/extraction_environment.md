# Task 4.8.2 — Extraction Environment

## 1. Computing Environment

- Operating system: Microsoft Windows 11 Pro
- OS version: 10.0.26300
- Processor: AMD Ryzen 7 5700U with Radeon Graphics
- Physical CPU cores: 8
- Logical processors: 16
- Installed RAM: 15.34 GB
- Extraction device: cpu
- GPU acceleration: Not used

## 2. Versions Recorded in Task 4 Metadata

- Python: 3.14.7
- NumPy: 2.5.3
- PyTorch: 2.15.0
- Transformers: 5.22.2

These values are recorded in the Task 4 metadata files.

## 3. Versions Observed During Documentation

- Python: 3.14.7
- NumPy: 2.5.3
- PyTorch: 2.15.0
- Transformers: 5.22.2
- SoundFile: 0.14.0

The SoundFile version and current environment versions were
inspected during documentation, not independently captured
during the original extraction runs.

## 4. Pretrained Model

- Model: facebook/wav2vec2-xls-r-300m
- Fixed revision: 1a640f32ac3e39899438a2931f9924c02f080a54
- Execution device: CPU
- Batch size: 1
- Random seed: 42

## 5. Reproducibility Notes

- All 27 metadata files were checked for consistency in
  the recorded Python, NumPy, PyTorch, Transformers,
  model, and device fields.
- Model weights were loaded from the fixed revision.
- The extraction pipeline used CPU inference.
- The model was evaluated without gradient computation.
- No classifier training or fine-tuning occurred in Task 4.

Some metadata files were generated after extraction.
Therefore, metadata version fields document the saved
environment record but do not independently prove the
exact installed package versions at every extraction run.
