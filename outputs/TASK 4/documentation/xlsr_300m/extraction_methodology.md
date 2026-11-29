# Task 4.8.1 — Feature Extraction Methodology

## 1. Dataset and Experimental Conditions

Feature extraction was performed on the CREMA-D speech emotion dataset, containing 7,442 recordings.

The Semester 1 experiment included 27 audio conditions:
- Clean: original CREMA-D WAV recordings.
- Identity: lossless FLAC control recordings.
- Family B: 25 codec-degraded conditions.

Every condition contained 7,442 recordings, producing a total of 200,934 feature vectors.

## 2. Audio Loading and Preprocessing

Audio recordings were loaded using SoundFile and decoded as float32 waveforms.

The following requirements were enforced:
- Sampling rate: 16,000 Hz.
- Channel configuration: mono.
- Supported formats: WAV and FLAC.
- Empty recordings and non-finite samples were rejected.

No sample-rate conversion was performed during Task 4. Recordings with an unexpected sampling rate were rejected.

The Hugging Face feature extractor prepared the waveforms for XLS-R. Input padding and attention masks were enabled.

## 3. Pretrained XLS-R Encoder

The pretrained encoder was:

- Model: facebook/wav2vec2-xls-r-300m
- Revision: 1a640f32ac3e39899438a2931f9924c02f080a54
- Implementation: Hugging Face Wav2Vec2Model
- Execution device: CPU
- Batch size: 1

The model and feature extractor were loaded from the fixed model revision.

The encoder was placed in evaluation mode, and inference was performed using torch.inference_mode() without gradient computation.

No encoder fine-tuning was performed.

## 4. Hidden-Layer Selection

The encoder was executed with output_hidden_states=True.

The returned collection contained 25 hidden-state tensors. The representation at index 12 was selected:

    selected = hidden_states[12]

The selected representation contained 1,024 features per temporal frame.

The extraction implementation validated the hidden-state count, tensor dimensions, hidden size, and numerical finiteness.

## 5. Masked Temporal Pooling

Each recording had a variable number of valid temporal frames.

The valid waveform length was obtained from the input attention mask. The corresponding hidden-state frame length was calculated using the encoder's convolutional kernel sizes and strides.

A binary mask was constructed to exclude padded frames from pooling.

For every hidden feature dimension, two statistics were calculated across valid frames:

1. Temporal mean:

    mean = sum(valid frame values) / N

2. Population standard deviation:

    std = sqrt(sum((valid frame value - mean)^2) / N)

where N is the number of valid temporal frames.

The calculations were performed in float32.

The mean and standard-deviation vectors were concatenated:

    feature_vector = concatenate(mean, std)

Because each vector contained 1,024 dimensions, the resulting recording-level representation contained:

    1024 + 1024 = 2048 features

The pooled vectors were validated for correct dimensions and finite values.

## 6. Feature Storage and Recording Alignment

The resulting representations were converted to float16 and saved as NumPy .npy files.

Each condition produced one array with:

- Shape: (7442, 2048)
- Data type: float16
- Row ordering: original Task 1 manifest order

The recording identifiers were obtained from:

    outputs/TASK 1/manifest.csv

The Clean, Identity, and Family B pipelines preserved this ordering when selecting audio files and assigning feature vectors to array rows.

The output files were stored under:

    data/features/xlsr_300m/

Condition metadata was stored under:

    outputs/TASK 4/metadata/xlsr_300m/

Metadata includes the fixed model revision, selected hidden state, pooling configuration, feature dimensions, storage data type, and manifest checksum.

## 7. Reproducibility and Validation

Random seeds were set to 42 for Python, NumPy, and PyTorch.

All 27 final feature arrays were validated for completeness, readability, dimensions, and numerical integrity.

The extraction configuration was consistent across all 27 conditions.

The Clean and Identity feature arrays were confirmed to match bit-for-bit for all 7,442 recordings.

Manifest alignment was verified by examining the extraction and array-indexing implementation, without independently recomputing individual feature vectors.

The final validation results were recorded in:

    outputs/TASK 4/validation/xlsr_300m/final_validation_summary.md

## 8. Scope

Task 4 generated fixed, recording-level XLS-R representations.

No classifier training, dimensionality reduction, or emotion-recognition evaluation was performed as part of feature extraction. Those operations belong to subsequent project tasks.
