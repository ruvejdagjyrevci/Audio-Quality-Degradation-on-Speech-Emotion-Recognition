# Task 6.9.7 — Terminal Execution and Validation Evidence

## 1. Evidence Scope

This document preserves selected excerpts from actual Task 6 terminal
executions. Intermediate output has been omitted where unnecessary.

The complete machine-readable verification evidence remains available
in the Task 6 validation directory.

## 2. Task 6.3 — Partition-Level Metrics Verification

The verification evidence is preserved separately in:

`outputs/TASK 6/validation/partition_metric_verification.md`

## 3. Task 6.4 — Performance Aggregation

Execution command:

```powershell
python "scripts/TASK 6/t6_01_performance_aggregation.py"
```

Terminal evidence:

```text
TASK 6.4 - PERFORMANCE AGGREGATION
=================================================================
6.4.1 - Aggregation groups: PASSED
Evaluation records: 10800
Aggregation groups: 108
Partitions per group: 100
Aggregation pilot: PASSED (5 groups, 500 records)
6.4.2 - Macro-F1 aggregation: PASSED
6.4.3 - Accuracy aggregation: PASSED
6.4.4 - Counts and metadata: PASSED
6.4.5 - Chance references: PASSED
6.4.6 - Aggregated results export: PASSED
6.4.7 - Independent validation: PASSED

FINAL VALIDATION
=================================================================
groups_checked: 108
statistics_checked: 864
maximum_absolute_difference: 3.3306690738754696e-16
discrepancies: 0
Source CSV unchanged: Yes
Model training performed: No

CLEAN BASELINE SUMMARY
   classifier  macro_f1_mean  macro_f1_std  accuracy_mean  accuracy_std
          MLP       0.763531      0.020455       0.762366      0.020257
Random Forest       0.681202      0.020170       0.682957      0.019560
          SVM       0.770717      0.019813       0.769699      0.019704
         k-NN       0.618619      0.019921       0.628585      0.018241

TASK 6.4: PASSED
```

## 4. Task 6.5 — Clean Baseline Differences

Execution command:

```powershell
python "scripts/TASK 6/t6_02_baseline_differences.py"
```

Selected terminal evidence:

```text
TASK 6.5 - CLEAN BASELINE DIFFERENCES
=================================================================
6.5.1 - Clean baseline extraction: PASSED
Clean baseline records: 400
6.5.2 - Partition-level pairing: PASSED
Paired comparisons: 10400
Codec comparisons: 10000
Identity comparisons: 400
Unmatched records: 0
6.5.3 - Macro-F1 differences: PASSED
6.5.4 - Accuracy differences: PASSED
6.5.5 - Difference aggregation: PASSED
Aggregated groups: 104
6.5.6 - Identity control: PASSED
```

```text
6.5.7 - Results export: PASSED
6.5.8 - Independent validation: PASSED

FINAL VALIDATION
=================================================================
paired_records_checked: 10400
paired_differences_checked: 20800
aggregated_groups_checked: 104
aggregated_statistics_checked: 832
task_6_4_mean_cross_checks: 208
maximum_paired_absolute_difference: 0.0
maximum_aggregated_absolute_difference: 2.220446049250313e-16
identity_pairs_checked: 400
identity_mismatches: 0
discrepancies: 0
Task 5 source CSV unchanged: Yes
Task 6.4 aggregation CSV unchanged: Yes
Model training performed: No
```

```text
FIVE LARGEST MEAN MACRO-F1 DETERIORATIONS
classifier   condition  delta_macro_f1_mean  delta_accuracy_mean
       SVM codec2_1600            -0.546517            -0.468011
       SVM codec2_2400            -0.539017            -0.462490
       MLP codec2_1600            -0.525468            -0.452603
       SVM codec2_3200            -0.513646            -0.440686
       MLP codec2_2400            -0.502551            -0.434040

TASK 6.5: PASSED
```

### Observed Warnings

Three pandas deprecation warnings occurred during validation
at script lines 355, 359 and 467.

```text
Pandas4Warning: The 'verify_integrity' keyword in DataFrame.set_index is deprecated and will be removed in a future version. Directly check the result.index.is_unique instead.
```

The numerical validation completed successfully.
No numerical impact was identified.
Future compatibility maintenance remains pending.

## 5. Task 6.6 — Statistical Significance

Execution command:

```powershell
python "scripts/TASK 6/t6_03_statistical_significance.py"
```

Selected terminal evidence:

```text
TASK 6.6 - STATISTICAL SIGNIFICANCE
=================================================================
6.6.1 - Statistical hypotheses: DEFINED
Codec comparison records: 10000
Identity control: VERIFIED AND EXCLUDED
6.6.2 - Wilcoxon tests: PASSED
6.6.3 - Zero differences and ties: PASSED
6.6.4 - Holm corrections: PASSED
6.6.5 - Secondary accuracy tests: PASSED
6.6.6 - Statistical results export: PASSED
6.6.7 - Independent validation: PASSED
6.6.8 - Methodological limitations: DOCUMENTED

FINAL VALIDATION
=================================================================
statistical_tests_checked: 200
primary_tests_checked: 100
secondary_tests_checked: 100
holm_adjustments_checked: 400
maximum_statistic_error: 0.0
maximum_p_value_error: 0.0
maximum_holm_error: 0.0
discrepancies: 0

SIGNIFICANCE SUMMARY

ACCURACY
tests: 100
significant_raw: 93
significant_holm_classifier: 93
significant_holm_global: 93
all_zero_tests: 0

MACRO_F1
tests: 100
significant_raw: 93
significant_holm_classifier: 91
significant_holm_global: 90
all_zero_tests: 0

PRIMARY METRIC - PER CLASSIFIER
               tests  significant_raw  significant_holm_classifier  significant_holm_global
classifier
MLP               25               25                           25                       25
Random Forest     25               25                           25                       24
SVM               25               25                           25                       25
k-NN              25               18                           16                       16

Source files unchanged: Yes
Model training performed: No
```

```text
TASK 6.6: PASSED
```

## 6. Task 6.7 — Emotion-Level Metrics

Execution command:

```powershell
python "scripts/TASK 6/t6_04_emotion_metrics.py"
```

Selected terminal evidence:

```text
TASK 6.7 - EMOTION-LEVEL METRICS
=================================================================
6.7.1 - Emotion mapping: PASSED
Emotion order: ANG, DIS, FEA, HAP, NEU, SAD
6.7.2 - Partition emotion scores: PASSED
Emotion F1 scores: 64800
Confusion matrices loaded: 10800
6.7.3 - Emotion aggregation: PASSED
Aggregated emotion groups: 648
6.7.4 - Paired emotion differences: PASSED
Paired emotion records: 62400
Aggregated difference groups: 624
6.7.5 - Confusion aggregation: PASSED
Aggregated confusion matrices: 108
Aggregated confusion cells: 3888
6.7.6 - Counts and normalization: PASSED
6.7.7 - Emotion result exports: PASSED
6.7.8 - Task 7 input validation: PASSED

FINAL VALIDATION
=================================================================
partition_emotion_scores_checked: 64800
emotion_aggregation_groups_checked: 648
emotion_aggregated_statistics_checked: 2592
paired_emotion_differences_checked: 62400
emotion_difference_groups_checked: 624
difference_aggregated_statistics_checked: 2496
confusion_matrices_checked: 10800
aggregated_confusion_matrices_checked: 108
aggregated_confusion_cells_checked: 3888
identity_emotion_pairs_checked: 2400
identity_matrix_pairs_checked: 400
maximum_f1_reconstruction_error: 0.0
maximum_emotion_aggregation_error: 3.3306690738754696e-16
maximum_paired_difference_error: 0.0
maximum_difference_aggregation_error: 3.3306690738754696e-16
maximum_confusion_normalization_error: 7.771561172376096e-16
discrepancies: 0

CLEAN EMOTION F1 SUMMARY
emotion            ANG      DIS      FEA      HAP      NEU      SAD
classifier
MLP           0.863685 0.728309 0.685223 0.805159 0.836942 0.661870
Random Forest 0.783886 0.618480 0.609577 0.697330 0.755254 0.622685
SVM           0.864834 0.734560 0.697775 0.808595 0.842753 0.675783
k-NN          0.751144 0.538475 0.489357 0.633759 0.717875 0.581103

FIVE LARGEST MEAN EMOTION F1 LOSSES
classifier   condition emotion  delta_f1_mean
       SVM codec2_1600     ANG      -0.856820
       MLP codec2_1600     ANG      -0.845737
       SVM codec2_1600     NEU      -0.842753
       SVM codec2_2400     NEU      -0.842753
       SVM codec2_3200     NEU      -0.841270

Source files unchanged: Yes
Source confusion matrices unchanged: Yes
Model training performed: No
```

```text
TASK 6.7: PASSED
```

## 7. Task 6.8 — Final Statistical Validation

Execution command:

```powershell
python "scripts/TASK 6/t6_05_final_validation.py"
```

Terminal evidence:

```text
TASK 6.8 - FINAL STATISTICAL VALIDATION
=================================================================
performance_aggregation.csv: 108 records
clean_baseline.csv: 400 records
paired_baseline_differences.csv: 10400 records
aggregated_baseline_differences.csv: 104 records
statistical_significance.csv: 200 records
partition_emotion_f1.csv: 64800 records
aggregated_emotion_f1.csv: 648 records
paired_emotion_differences.csv: 62400 records
aggregated_emotion_differences.csv: 624 records
aggregated_confusion_matrices.csv: 3888 records

6.8.1 - Verify statistical output completeness: PASSED
6.8.2 - Verify aggregation accuracy: PASSED
6.8.3 - Verify paired comparison integrity: PASSED
6.8.4 - Verify statistical test integrity: PASSED
6.8.5 - Verify emotion-level metrics: PASSED
6.8.6 - Verify clean–identity consistency: PASSED
6.8.7 - Verify source-data preservation: PASSED WITH HISTORICAL LIMITATION
Preparing isolated reproduction workspace...
Reproducing: t6_01_performance_aggregation.py
Reproducing: t6_02_baseline_differences.py
Reproducing: t6_03_statistical_significance.py
Reproducing: t6_04_emotion_metrics.py
performance_aggregation.csv: BYTE-IDENTICAL
clean_baseline.csv: BYTE-IDENTICAL
paired_baseline_differences.csv: BYTE-IDENTICAL
aggregated_baseline_differences.csv: BYTE-IDENTICAL
statistical_significance.csv: BYTE-IDENTICAL
partition_emotion_f1.csv: BYTE-IDENTICAL
aggregated_emotion_f1.csv: BYTE-IDENTICAL
paired_emotion_differences.csv: BYTE-IDENTICAL
aggregated_emotion_differences.csv: BYTE-IDENTICAL
aggregated_confusion_matrices.csv: BYTE-IDENTICAL

6.8.8 - Verify reproducibility: PASSED
6.8.9 - Record final validation results: PASSED

FINAL VALIDATION SUMMARY
=================================================================
Activities executed: 9
Statistical datasets verified: 10
Total dataset rows: 143572
Statistical tests verified: 200
Numerical discrepancies: 0
Numerically equivalent datasets: 10
Byte-identical datasets: 10
Byte-identical verification reports: 4

SOURCE PRESERVATION
task5_git_reference_commit: 316255606cf849da83d09ac2a7e67a4c9455bc89
git_reference_description: TASK 5 - Classification, Model Tuning and Mismatched Evaluation
tracked_task5_files_checked: 41
tracked_git_content_differences: 0
historical_checksum_files_checked: 7
confusion_matrices_checked: 10800
files_without_pre_task6_checksum: 10909
protected_files_checked_before_and_after: 11069
Protected files unchanged: Yes
Historical preservation limitation: DOCUMENTED
Temporary workspace removed: Yes
Model training performed: No

GENERATED FILES
outputs/TASK 6/validation/final_metrics_validation.json
outputs/TASK 6/validation/final_metrics_validation.md

TASK 6.8: PASSED WITH HISTORICAL LIMITATION
```

## 8. Task 6.9 — Documentation Evidence

The following documentation files were confirmed during the
initial documentation inventory check:

```text
Name                       Length
----                       ------
aggregation_results.md       6404
environment_information.md   1798
project_structure.md         4528
statistical_limitations.md   6169
statistical_methodology.md   5525
```

The main project README was subsequently extended to include Task 6.

## 9. Final Evidence Summary

- All ten statistical datasets passed numerical verification.
- All 143,572 statistical dataset rows were verified.
- All 200 statistical tests were verified.
- Zero numerical discrepancies were identified.
- All ten statistical datasets were reproduced byte-identically.
- All four calculation verification reports were reproduced byte-identically.
- No modification was detected in the protected files during final validation.
- Historical source-preservation limitations remain documented.
- No classification models were retrained.

The numerical results are ready for downstream analysis in Task 7.
