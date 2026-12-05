# Task 5.8.5 — Classification Project Structure

## 1. Overview

Task 5 implements classification and mismatched evaluation for the audio quality degradation study using pretrained XLS-R 300M speech representations.

The implementation is organized into three main components:

1. **Python scripts:** Data loading, preprocessing, classifier construction, hyperparameter optimization, full evaluation, and validation.
2. **Experimental outputs:** Frozen search schedules, validation results, selected configurations, fitted preprocessing artifacts, codec evaluation results, and confusion matrices.
3. **Documentation:** Methodological explanations, environment information, selection methodology, processing results, and project structure.

The repository preserves separate output locations for Stage 1 hyperparameter selection and Stage 2 mismatched evaluation.

## 2. Task 5 Directory Structure

The following structure is based on the verified repository inventory.

```text
audio-quality-degradation/
│
├── scripts/
│   └── TASK 5/
│       ├── t5_01_partition_loader.py
│       ├── t5_02_feature_loader.py
│       ├── t5_03_mismatched_data.py
│       ├── t5_04_standard_scaler.py
│       ├── t5_05_pca.py
│       ├── t5_06_classifier_factory.py
│       ├── t5_07_mlp_early_stopping.py
│       ├── t5_08_result_recorder.py
│       ├── t5_09_pipeline_validation.py
│       ├── t5_10_stage1_search_plan.py
│       ├── t5_11_stage1_recorder.py
│       ├── t5_12_stage1_preprocessing.py
│       ├── t5_13_stage1_training_worker.py
│       ├── t5_14_stage1_search.py
│       ├── t5_15_stage1_auto_runner.py
│       ├── t5_16_stage1_trial.py
│       ├── t5_17_stage1_supervisor.py
│       ├── t5_18_stage1_selection.py
│       ├── t5_19_stage1_export.py
│       ├── t5_20_stage2_schedule.py
│       ├── t5_21_stage2_preprocessing.py
│       ├── t5_22_stage2_training.py
│       ├── t5_23_stage2_runner.py
│       └── t5_24_stage2_validation.py
│
└── outputs/
    └── TASK 5/
        │
        ├── documentation/
        │   ├── classification_methodology.md
        │   ├── classification_environment.md
        │   ├── hyperparameter_selection.md
        │   ├── processing_results.md
        │   └── project_structure.md
        │
        ├── selection/
        │   ├── preprocessing/
        │   ├── stage1_search_plan.csv
        │   ├── stage1_search_metadata.json
        │   ├── stage1_validation_results.csv
        │   ├── stage1_configuration_ranking.csv
        │   ├── stage1_selection_report.json
        │   ├── stage1_selected_configurations.json
        │   └── stage1_supervisor.log
        │
        ├── results/
        │   ├── preprocessing/
        │   ├── stage2_model_fit_schedule.csv
        │   ├── stage2_evaluation_schedule.csv
        │   ├── stage2_schedule_report.json
        │   │
        │   └── stage2/
        │       ├── mismatched_results.csv
        │       ├── stage2_supervisor.log
        │       └── confusions/
        │           ├── knn/
        │           │   └── p000 ... p099/
        │           ├── mlp/
        │           │   └── p000 ... p099/
        │           ├── random_forest/
        │           │   └── p000 ... p099/
        │           └── svm/
        │               └── p000 ... p099/
        │
        └── validation/
            ├── final_validation_summary.json
            └── final_validation_summary.md
```

**Notes:**

- The directory tree abbreviates the 100 partition subdirectories per classifier using `p000 ... p099`.
- Individual preprocessing cache filenames and confusion-matrix filenames are omitted for readability.
- The documentation files listed reflect the Task 5.8 documentation created through the current activity.
- The tree documents Task 5 components and is not intended to reproduce every directory elsewhere in the repository.

## 3. Python Scripts

All Task 5 Python scripts are located in:

` scripts/TASK 5/ `

The 24 scripts are organized below according to their responsibilities.

### 3.1 Core Classification Pipeline

| Script | Responsibility |
|---|---|
| `t5_01_partition_loader.py` | Loads and manages frozen dataset partitions. |
| `t5_02_feature_loader.py` | Loads previously extracted speech representations. |
| `t5_03_mismatched_data.py` | Handles data preparation for mismatched evaluation. |
| `t5_04_standard_scaler.py` | Implements feature standardization. |
| `t5_05_pca.py` | Implements optional principal component analysis. |
| `t5_06_classifier_factory.py` | Constructs the supported classifier families. |
| `t5_07_mlp_early_stopping.py` | Implements MLP training and early-stopping functionality. |
| `t5_08_result_recorder.py` | Records classification and evaluation results. |
| `t5_09_pipeline_validation.py` | Performs classification-pipeline validation checks. |

These scripts support consistent feature preparation, model construction, evaluation, and result recording.

### 3.2 Stage 1 — Hyperparameter Optimization

| Script | Responsibility |
|---|---|
| `t5_10_stage1_search_plan.py` | Defines and generates the Stage 1 search plan. |
| `t5_11_stage1_recorder.py` | Records Stage 1 trial results. |
| `t5_12_stage1_preprocessing.py` | Prepares partition-specific Stage 1 preprocessing artifacts. |
| `t5_13_stage1_training_worker.py` | Executes individual Stage 1 training operations. |
| `t5_14_stage1_search.py` | Implements Stage 1 search execution. |
| `t5_15_stage1_auto_runner.py` | Supports automated search execution. |
| `t5_16_stage1_trial.py` | Supports individual trial execution. |
| `t5_17_stage1_supervisor.py` | Supervises execution, checkpoint recovery, and completion. |
| `t5_18_stage1_selection.py` | Ranks configurations and selects the optimal configuration per classifier family. |
| `t5_19_stage1_export.py` | Exports the validated selected configurations. |

Stage 1 evaluates:

- 82 hyperparameter combinations
- 6 PCA configurations
- 5 frozen selection partitions
- 2,460 validation trials

The selected models are determined exclusively from clean-validation results.

### 3.3 Stage 2 — Full Mismatched Evaluation

| Script | Responsibility |
|---|---|
| `t5_20_stage2_schedule.py` | Generates the frozen Stage 2 training and evaluation schedules. |
| `t5_21_stage2_preprocessing.py` | Prepares reusable partition-specific preprocessing artifacts. |
| `t5_22_stage2_training.py` | Implements training and evaluation of the selected classifiers. |
| `t5_23_stage2_runner.py` | Coordinates Stage 2 execution and checkpoint-based continuation. |
| `t5_24_stage2_validation.py` | Performs final validation of completed experimental results. |

Stage 2 evaluates four selected classifier configurations over 100 frozen partitions.

Each trained model is evaluated under 27 audio conditions, producing:

- 400 classifier instances
- 10,800 evaluation records
- 10,800 confusion matrices

## 4. Stage 1 Selection Outputs

Location:

`outputs/TASK 5/selection/`

### 4.1 Search and Selection Files

| File | Description |
|---|---|
| `stage1_search_plan.csv` | Frozen list of planned Stage 1 trial configurations. |
| `stage1_search_metadata.json` | Search parameters, classifier configuration counts, PCA dimensions, and partition information. |
| `stage1_validation_results.csv` | Completed trial-level validation metrics and fitting times. |
| `stage1_configuration_ranking.csv` | Ranked configurations based on aggregated validation performance. |
| `stage1_selection_report.json` | Selection outcomes, per-partition performance, tie-breaking rules, and validation status. |
| `stage1_selected_configurations.json` | Exported optimal configurations for SVM, k-NN, Random Forest, and MLP. |
| `stage1_supervisor.log` | Execution history, progress checkpoints, interruptions, retries, and final completion evidence. |

### 4.2 Preprocessing Artifacts

Location:

`outputs/TASK 5/selection/preprocessing/`

This directory stores the preprocessing artifacts used for Stage 1.

Preprocessing is partition-specific to maintain separation between training, validation, and test speakers.

Fitted preprocessing transformations are reused consistently within their corresponding experiments.

## 5. Stage 2 Results

Location:

`outputs/TASK 5/results/`

### 5.1 Experiment Schedules

| File | Description |
|---|---|
| `stage2_model_fit_schedule.csv` | Planned classifier/partition model-fitting combinations. |
| `stage2_evaluation_schedule.csv` | Planned condition-level evaluations. |
| `stage2_schedule_report.json` | Schedule metadata and verification information. |

### 5.2 Preprocessing Artifacts

Location:

`outputs/TASK 5/results/preprocessing/`

This directory contains partition-specific preprocessing caches used during Stage 2.

These caches support consistent feature transformation and avoid unnecessary repeated preprocessing when execution is resumed.

### 5.3 Final Evaluation Results

Location:

`outputs/TASK 5/results/stage2/`

| File | Description |
|---|---|
| `mismatched_results.csv` | Final condition-level classification performance measurements. |
| `stage2_supervisor.log` | Stage 2 execution history, checkpoints, and completion records. |

The final results CSV contains classifier information, partition identifiers, audio condition metadata, PCA configuration, hyperparameters, validation metrics, test metrics, per-class F1 results, and fitting times.

### 5.4 Confusion Matrices

Location:

`outputs/TASK 5/results/stage2/confusions/`

Confusion matrices are organized first by classifier family and then by partition.

The four classifier directories are:

- `knn/`
- `mlp/`
- `random_forest/`
- `svm/`

Each classifier directory contains the 100 partition subdirectories `p000` through `p099`.

The completed experiment contains 10,800 confusion matrices, corresponding to all classifier, partition, and evaluation-condition combinations.

These artifacts support validation and subsequent per-class error analysis.

## 6. Validation Outputs

Location:

`outputs/TASK 5/validation/`

| File | Description |
|---|---|
| `final_validation_summary.json` | Machine-readable final validation results. |
| `final_validation_summary.md` | Human-readable verification summary. |

The final validation includes checks for:

- Output completeness and uniqueness
- Partition and label alignment
- Preprocessing isolation
- Selected configuration consistency
- Metric and confusion-matrix integrity
- Clean-versus-identity evaluation consistency
- Recovery integrity
- Reproducibility

All nine reported validation checks passed.

## 7. Documentation Files

Location:

`outputs/TASK 5/documentation/`

| File | Purpose |
|---|---|
| `classification_methodology.md` | Documents the classification pipeline and mismatched evaluation methodology. |
| `classification_environment.md` | Records software versions, hardware, dependencies, and execution settings. |
| `hyperparameter_selection.md` | Documents search grids, validation-based selection, chosen models, and PCA explained variance. |
| `processing_results.md` | Documents completed experiments, processing times, execution recovery, and validation outcomes. |
| `project_structure.md` | Records the Task 5 implementation and output organization. |

Together, these files provide a structured record of the classification experiment.

## 8. Data and Artifact Management

The repository distinguishes source code and lightweight reproducibility artifacts from generated experimental outputs.

### Source Code

The Python scripts under `scripts/TASK 5/` define the implemented experimental procedures.

### Lightweight Experimental Records

Search plans, configuration files, summary reports, selected configurations, and documentation provide important reproducibility evidence.

### Generated Processing Artifacts

Preprocessing caches and the complete collection of confusion matrices are retained in their respective output directories.

These artifacts can be substantially larger than source code and documentation files.

GitHub inclusion decisions should therefore consider file size, reproducibility requirements, and repository constraints. The GitHub preparation activity is handled separately under Task 5.8.8.

## 9. Reproducibility Considerations

The documented structure supports reproducibility through:

1. Frozen, speaker-disjoint partition definitions.
2. Explicit hyperparameter search configurations.
3. Partition-specific preprocessing artifacts.
4. Saved selected classifier configurations.
5. Frozen Stage 2 execution schedules.
6. Persistent result records and confusion matrices.
7. Supervisor logs supporting interruption recovery.
8. Independent final validation reports.

Task 5 depends on feature extraction and experimental preparation completed in earlier project tasks.

Detailed execution commands and dependency requirements are maintained separately in the repository README and the classification environment documentation.

## 10. Final Structure Status

The Task 5 repository structure has been documented using the verified directory inventory and complete list of 24 Python scripts.

The structure separates classification implementation, Stage 1 selection outputs, Stage 2 evaluation outputs, final validation artifacts, and documentation.

No directory restructuring is required for Task 5.8.5.

The completed structure supports subsequent analysis and reproducibility of the classification experiment.