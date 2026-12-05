# Task 5.8.4 — Classification Processing Results

## 1. Overview

Task 5 implements and validates a speech emotion recognition classification pipeline using pretrained XLS-R 300M features extracted from the CREMA-D dataset.

The experiment consists of two main processing stages:

- **Stage 1:** Hyperparameter optimization and configuration selection using five frozen partitions.
- **Stage 2:** Full mismatched evaluation using the four selected classifier configurations across 100 frozen partitions and 27 audio conditions.

Both stages completed successfully. The final validation procedure passed all nine reported checks.

## 2. Stage 1 — Hyperparameter Search

### 2.1 Experimental Volume

| Classifier | Completed trials | Expected trials |
|---|---:|---:|
| SVM | 480 | 480 |
| k-NN | 720 | 720 |
| Random Forest | 720 | 720 |
| MLP | 540 | 540 |
| **Total** | **2,460** | **2,460** |

Stage 1 evaluated 82 hyperparameter combinations across six feature representations and five frozen partitions, producing 492 distinct classifier/PCA configurations and 2,460 trials.

The complete search was verified before selecting the four optimal configurations.

### 2.2 Execution Timeline

| Event | Timestamp |
|---|---|
| First recorded optimized Stage 1 execution start | 2026-12-04 00:58:26 |
| Final Stage 1 completion | 2026-12-04 20:29:04 |

The recorded interval spans multiple execution sessions and includes interruptions, retries, and recovery operations. It must not be interpreted as uninterrupted training time.

### 2.3 Execution Difficulties and Recovery

Stage 1 encountered computationally expensive SVM configurations, particularly linear-kernel SVM models with `C=100`.

Several runs exceeded their configured timeouts, including extended attempts with 900-second and 3,600-second limits.

Processing was interrupted and resumed using the saved experiment results. At one recovery checkpoint, 2,445 of the 2,460 trials were already completed, leaving 15 trials to recover.

Subsequent executions used revised worker and timeout settings. The remaining trials were ultimately completed without discarding the previously saved results.

The final supervisor log reported:

- SVM: 480/480
- k-NN: 720/720
- Random Forest: 720/720
- MLP: 540/540
- Total: 2,460/2,460
- Test data used for selection: No
- Final status: `STAGE 1 TRAINING: PASSED`

### 2.4 Configuration Selection

Following completion, Stage 1 selected one optimal configuration from each classifier family using mean clean-validation macro-F1 across partitions `p000`–`p004`.

The selection and export checks both reported `PASSED`.

The full selection methodology and winning configurations are documented separately in:

`outputs/TASK 5/documentation/hyperparameter_selection.md`

## 3. Stage 2 — Full Mismatched Evaluation

### 3.1 Experimental Volume

Stage 2 reused the four selected classifier configurations across all 100 frozen speaker-disjoint partitions.

Each classifier was trained using clean features and evaluated on 27 audio conditions:

- Clean reference
- Identity control
- 25 codec-degraded conditions

| Measurement | Completed | Expected |
|---|---:|---:|
| Classifier instances | 400 | 400 |
| Evaluation records | 10,800 | 10,800 |
| Confusion matrices | 10,800 | 10,800 |
| Failed models at completion | 0 | 0 |

All planned evaluation combinations were completed.

### 3.2 Execution Timeline

| Event | Timestamp |
|---|---|
| First recorded Stage 2 execution start | 2026-12-04 23:54:55 |
| First recorded checkpoint | 2026-12-05 00:07:48 |
| Final Stage 2 completion | 2026-12-05 08:15:29 |

The first execution session started with four workers and a 7,200-second worker timeout.

Later execution sessions included a six-worker configuration and a return to four workers.

Because the experiment used multiple sessions and restartable execution, these timestamps describe the overall processing timeline rather than uninterrupted compute time.

### 3.3 Checkpointing and Recovery

Stage 2 used incremental storage and interruption-aware recovery.

The first recorded checkpoint contained 108 of the expected 10,800 evaluation results. The supervisor subsequently resumed processing from existing results instead of repeating all completed evaluations.

Each completed classifier/partition combination contributed 27 condition-level evaluations.

The final supervisor log reported:

`STAGE 2 SUMMARY: 10800/10800 evaluations | failed models: 0`

`TASK 5.6.9: PASSED - all 10800 evaluations recorded.`

No unresolved model failures remained at completion.

## 4. Processing-Time Evidence

### 4.1 Measurement Methodology

Model-fitting durations were extracted from the `fit_seconds` column of the Stage 1 and Stage 2 result files.

For Stage 1, all 2,460 completed trial records were included.

For Stage 2, each classifier and partition combination was counted only once. The result file contains 27 condition-level records per model, and therefore repeated fitting-time values were removed before aggregation.

The reported times represent accumulated model-fitting durations and exclude preprocessing, evaluation, checkpoint management, and other execution overhead.

Because model training was parallelized and processing involved interruptions and restarts, accumulated fitting time must not be interpreted as wall-clock execution time.

### 4.2 Stage 1 — Hyperparameter Search

| Classifier | Trials | Mean (s) | Median (s) | Min (s) | Max (s) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 540 | 38.52 | 7.53 | 1.47 | 746.99 | 20,798.20 |
| Random Forest | 720 | 79.39 | 20.62 | 4.54 | 879.01 | 57,158.89 |
| SVM | 480 | 282.96 | 4.72 | 0.87 | 9,218.16 | 135,822.37 |
| k-NN | 720 | 0.04 | 0.02 | 0.01 | 0.79 | 32.02 |

**Total recorded model-fitting time: 59.39 hours.**

SVM contributed the largest share of the accumulated fitting time. Its mean was substantially higher than its median, reflecting a small number of particularly expensive configurations.

The most demanding configurations included linear SVM models with `C=100`, which required extended execution and recovery procedures.

### 4.3 Stage 2 — Mismatched Evaluation

| Classifier | Models | Mean (s) | Median (s) | Min (s) | Max (s) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 100 | 229.89 | 210.22 | 90.47 | 715.23 | 22,988.91 |
| Random Forest | 100 | 41.52 | 41.71 | 36.25 | 44.30 | 4,152.15 |
| SVM | 100 | 85.66 | 63.78 | 42.04 | 176.68 | 8,565.53 |
| k-NN | 100 | 0.01 | 0.01 | 0.00 | 0.04 | 0.85 |

**Total recorded model-fitting time: 9.92 hours.**

MLP contributed the largest accumulated fitting time during Stage 2, followed by SVM and Random Forest.

k-NN required minimal fitting time because its training procedure primarily stores the reference feature vectors.

### 4.4 Interpretation

The processing results demonstrate substantial differences in computational requirements between classifier families.

Stage 1 required more accumulated fitting time because it evaluated a broad range of hyperparameters and PCA configurations, including expensive SVM candidates.

Stage 2 reused the selected configurations, resulting in more predictable training durations across partitions.

These statistics characterize completed model-fitting operations only. They are not equivalent to total experiment execution time or computational resource consumption.

## 5. Generated Experimental Outputs

### 5.1 Stage 1 Selection Outputs

| File | Purpose |
|---|---|
| `stage1_search_plan.csv` | Frozen hyperparameter search schedule |
| `stage1_search_metadata.json` | Search settings and experimental metadata |
| `stage1_validation_results.csv` | Stage 1 validation trial results |
| `stage1_configuration_ranking.csv` | Ranked configurations |
| `stage1_selection_report.json` | Selection verification and winning configurations |
| `stage1_selected_configurations.json` | Four exported optimal configurations |
| `stage1_supervisor.log` | Stage 1 execution and recovery log |

These files are located under:

`outputs/TASK 5/selection/`

### 5.2 Stage 2 Outputs

| File | Purpose |
|---|---|
| `stage2_model_fit_schedule.csv` | Planned model-fitting combinations |
| `stage2_evaluation_schedule.csv` | Planned condition-level evaluations |
| `stage2_schedule_report.json` | Stage 2 schedule metadata and validation |
| `stage2/mismatched_results.csv` | Final condition-level evaluation results |
| `stage2/stage2_supervisor.log` | Execution, checkpoint, and completion evidence |

Corresponding confusion matrices are stored under the Stage 2 confusion-matrix directory.

Partition-specific preprocessing caches are preserved separately within the Task 5 results structure.

## 6. Final Results Validation

Task 5.7 independently verified the completed experiment.

| Validation activity | Result |
|---|---|
| 5.7.1 — Output completeness | PASSED |
| 5.7.2 — Result uniqueness | PASSED |
| 5.7.3 — Partition and label alignment | PASSED |
| 5.7.4 — Preprocessing isolation | PASSED |
| 5.7.5 — Configuration consistency | PASSED |
| 5.7.6 — Numerical and metric integrity | PASSED |
| 5.7.7 — Clean–identity consistency | PASSED |
| 5.7.8a — Recovery integrity | PASSED |
| 5.7.8b — Reproducibility | PASSED |

The validation confirmed:

- 10,800 unique evaluation records
- 400 classifier instances
- 10,800 confusion matrices
- 100 verified preprocessing partitions
- 10,800 evaluation records numerically consistent with their confusion matrices
- 400 models with identical clean and identity-control results
- Exact reproduction of four representative models retrained on partition `p037`
- No unresolved missing or duplicated evaluation combinations

The final validation output reported:

`TASK 5.7 VERIFICATION: PASSED`

Detailed validation evidence is available at:

`outputs/TASK 5/validation/final_validation_summary.md`

## 7. Final Processing Status

Both classification stages completed successfully.

Stage 1 produced the complete validated hyperparameter search and exported four optimal classifier configurations.

Stage 2 used these configurations to produce 10,800 condition-level evaluation results with no unresolved failed models.

All reported final validation checks passed.

The completed experiment provides the validated classification results required for subsequent robustness analysis, while preserving the original experimental design, configuration records, execution logs, and preprocessing artifacts for reproducibility.