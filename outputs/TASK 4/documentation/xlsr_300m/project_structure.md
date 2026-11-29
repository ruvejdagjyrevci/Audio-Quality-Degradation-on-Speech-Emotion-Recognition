# Task 4.8.4 ? Project Structure Documentation

## 1. Overview

This document records the verified Task 4 project structure
for the XLS-R feature extraction experiment.

The original files remain in their existing locations.

## 2. Task 4 Python Scripts

Directory: `scripts/TASK 4/`

- `scripts/TASK 4/t4_02_audio_loading.py`
- `scripts/TASK 4/t4_15_compare_full_clean_identity.py`
- `scripts/TASK 4/t4_10_extract_full_clean.py`
- `scripts/TASK 4/t4_16_extract_full_family_b.py`
- `scripts/TASK 4/t4_13_extract_full_identity.py`
- `scripts/TASK 4/t4_09_family_b_processing.py`
- `scripts/TASK 4/t4_06_feature_storage.py`
- `scripts/TASK 4/t4_04_layer_selection.py`
- `scripts/TASK 4/t4_08_metadata_recording.py`
- `scripts/TASK 4/t4_07_reproducible_processing.py`
- `scripts/TASK 4/t4_05_temporal_pooling.py`
- `scripts/TASK 4/t4_12_validate_full_clean.py`
- `scripts/TASK 4/t4_14_validate_full_identity.py`
- `scripts/TASK 4/t4_01_validate_input.py`
- `scripts/TASK 4/t4_11_verify_clean_checkpoint.py`
- `scripts/TASK 4/t4_03_xlsr_inference.py`

These files contain the feature extraction pipeline,
audio handling, pooling, storage, metadata recording,
and supporting processing functionality.

## 3. Input Dependencies

- CREMA-D manifest:
  `outputs/TASK 1/manifest.csv`
- Clean recordings:
  `data/CREMA-D/AudioWAV/`
- Identity recordings:
  `data/degraded_audio/identity/`
- Family B recordings:
  `data/degraded_audio/family_b/`
- Codec configuration:
  `scripts/TASK 3/codec_config.py`

Input recording order is determined by the Task 1 manifest.

## 4. Extracted Feature Storage

Directory: `data/features/xlsr_300m/`

- Clean: `clean.npy`
- Identity: `identity.npy`
- Family B: `family_b/<condition_id>.npy`

Verified feature files: 27

### Family B Condition Identifiers

- `g711_ulaw`
- `g711_alaw`
- `g726_16k`
- `g726_24k`
- `g726_32k`
- `g726_40k`
- `g722_64k`
- `gsm_fr`
- `opus_6k`
- `opus_8k`
- `opus_12k`
- `opus_16k`
- `opus_24k`
- `opus_32k`
- `opus_64k`
- `speex_nb`
- `codec2_3200`
- `codec2_2400`
- `codec2_1600`
- `mp3_32k`
- `mp3_64k`
- `mp3_128k`
- `aac_32k`
- `aac_64k`
- `aac_128k`

Each feature array has shape `(7442, 2048)` and dtype `float16`.

## 5. Metadata Storage

Directory: `outputs/TASK 4/metadata/xlsr_300m/`

- Clean: `clean.json`
- Identity: `identity.json`
- Family B: `family_b/<condition_id>.json`

Verified metadata files: 27

Each metadata file identifies the corresponding feature
array and records extraction configuration information.

## 6. Validation Results

Directory: `outputs/TASK 4/validation/xlsr_300m/`

- `outputs/TASK 4/validation/xlsr_300m/final_validation_summary.md`

This document records the completed Task 4.7 checks.

## 7. Documentation Files

Directory: `outputs/TASK 4/documentation/xlsr_300m/`

- `outputs/TASK 4/documentation/xlsr_300m/extraction_methodology.md`
- `outputs/TASK 4/documentation/xlsr_300m/extraction_environment.md`
- `outputs/TASK 4/documentation/xlsr_300m/processing_results.md`

- `outputs/TASK 4/documentation/xlsr_300m/project_structure.md`

These documents record the extraction methodology,
computing environment, processing results, and
project structure.

## 8. Inventory Summary

| Component | Verified count |
|---|---:|
| Task 4 Python scripts | 16 |
| Clean feature arrays | 1 |
| Identity feature arrays | 1 |
| Family B feature arrays | 25 |
| Total feature arrays | 27 |
| Metadata JSON files | 27 |
| Previously created documentation files | 4 |

## 9. Reproducibility Note

Large feature arrays and audio recordings are stored
separately from lightweight source code and documentation.

No recordings, feature arrays, scripts, or existing
metadata files were moved or modified during this step.
