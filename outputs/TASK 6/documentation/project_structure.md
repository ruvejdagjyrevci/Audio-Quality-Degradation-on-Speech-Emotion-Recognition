# Task 6.9.5 - Project Structure

## 1. Actual Task 6 Directory Inventory

This inventory was generated directly from the local
project structure during Task 6.9.5.

```text
audio-quality-degradation/
|-- scripts/TASK 6/
|   |-- t6_01_performance_aggregation.py
|   |-- t6_02_baseline_differences.py
|   |-- t6_03_statistical_significance.py
|   |-- t6_04_emotion_metrics.py
|   `-- t6_05_final_validation.py
|-- outputs/TASK 6/
|   |-- documentation/
|   |   |-- aggregation_results.md
|   |   |-- environment_information.md
|   |   |-- project_structure.md
|   |   |-- statistical_limitations.md
|   |   |-- statistical_methodology.md
|   |   `-- terminal_evidence.md
|   |-- results/
|   |   |-- aggregated_baseline_differences.csv
|   |   |-- aggregated_confusion_matrices.csv
|   |   |-- aggregated_emotion_differences.csv
|   |   |-- aggregated_emotion_f1.csv
|   |   |-- clean_baseline.csv
|   |   |-- paired_baseline_differences.csv
|   |   |-- paired_emotion_differences.csv
|   |   |-- partition_emotion_f1.csv
|   |   |-- performance_aggregation.csv
|   |   `-- statistical_significance.csv
|   `-- validation/
|       |-- baseline_differences_verification.json
|       |-- emotion_metrics_verification.json
|       |-- final_metrics_validation.json
|       |-- final_metrics_validation.md
|       |-- partition_metric_verification.md
|       |-- performance_aggregation_verification.json
|       `-- statistical_significance_verification.json
|-- pilot/TASK 6/
|   |-- output/
|   `-- scripts/
```

## 2. Statistical Implementation Scripts

| Script | Responsibility |
|---|---|
| t6_01_performance_aggregation.py | Task 6.4 - Performance aggregation |
| t6_02_baseline_differences.py | Task 6.5 - Paired baseline differences |
| t6_03_statistical_significance.py | Task 6.6 - Statistical significance testing |
| t6_04_emotion_metrics.py | Task 6.7 - Emotion-level metrics |
| t6_05_final_validation.py | Task 6.8 - Final statistical validation |

The five scripts above constitute the executed and validated
Task 6 statistical implementation.

Tasks 6.1-6.3 were completed using input verification
commands, configuration checks and metric re-verification.

Task 6.9 documentation is generated using PowerShell
and inline Python commands.

## 3. Input Dependencies

| Source | Purpose |
|---|---|
| outputs/TASK 2/partitions/ | 100 frozen partition files |
| outputs/TASK 5/results/stage2/mismatched_results.csv | 10,800 evaluation records |
| outputs/TASK 5/results/stage2/confusions/ | 10,800 original confusion matrices |
| outputs/TASK 5/selection/ | Configuration and selection provenance |
| outputs/TASK 5/results/ | Stage 2 schedule provenance |
| outputs/TASK 5/validation/ | Original classification validation evidence |

## 4. Statistical Results

| File | Size (MiB) |
|---|---:|
| aggregated_baseline_differences.csv | 0.031 |
| aggregated_confusion_matrices.csv | 0.297 |
| aggregated_emotion_differences.csv | 0.142 |
| aggregated_emotion_f1.csv | 0.145 |
| clean_baseline.csv | 0.157 |
| paired_baseline_differences.csv | 2.635 |
| paired_emotion_differences.csv | 12.640 |
| partition_emotion_f1.csv | 10.593 |
| performance_aggregation.csv | 0.038 |
| statistical_significance.csv | 0.036 |

## 5. Validation Reports

- baseline_differences_verification.json
- emotion_metrics_verification.json
- final_metrics_validation.json
- final_metrics_validation.md
- partition_metric_verification.md
- performance_aggregation_verification.json
- statistical_significance_verification.json

## 6. Documentation Files

- aggregation_results.md
- environment_information.md
- project_structure.md
- statistical_limitations.md
- statistical_methodology.md
- terminal_evidence.md

## 7. Pilot Processing

The lightweight aggregation pilot is incorporated into
t6_01_performance_aggregation.py.

It processes five conditions and 500 existing evaluation
records without training classification models.

No separate pilot result dataset is required.

## 8. Repository Inclusion

The Task 6 statistical scripts, statistical CSV datasets,
validation reports and documentation are intended for
repository inclusion.

Python caches and temporary exports are excluded.

Original large binary Task 5 artifacts remain local
under the established repository exclusion policy.

The complete repository review is performed in Task 6.9.8.

This inventory includes the final documentation and terminal evidence.
