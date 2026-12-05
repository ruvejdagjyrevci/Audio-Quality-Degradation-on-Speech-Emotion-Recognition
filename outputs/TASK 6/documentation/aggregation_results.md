# Task 6.9.3 - Aggregation Results

## 1. Statistical Output Inventory

| Dataset | Verified rows | Size (MiB) |
|---|---:|---:|
| aggregated_baseline_differences.csv | 104 | 0.031 |
| aggregated_confusion_matrices.csv | 3,888 | 0.297 |
| aggregated_emotion_differences.csv | 624 | 0.142 |
| aggregated_emotion_f1.csv | 648 | 0.145 |
| clean_baseline.csv | 400 | 0.157 |
| paired_baseline_differences.csv | 10,400 | 2.635 |
| paired_emotion_differences.csv | 62,400 | 12.640 |
| partition_emotion_f1.csv | 64,800 | 10.593 |
| performance_aggregation.csv | 108 | 0.038 |
| statistical_significance.csv | 200 | 0.036 |

**Total statistical dataset rows: 143,572**

## 2. Statistical Coverage

| Component | Verified quantity |
|---|---:|
| Original evaluation records | 10,800 |
| Performance aggregation groups | 108 |
| Partitions per group | 100 |
| Clean baseline records | 400 |
| Paired performance records | 10,400 |
| Codec comparison records | 10,000 |
| Identity comparison records | 400 |
| Aggregated performance difference groups | 104 |
| Primary macro-F1 tests | 100 |
| Secondary accuracy tests | 100 |
| Holm adjustments verified | 400 |
| Partition-level emotion scores | 64,800 |
| Aggregated emotion F1 groups | 648 |
| Paired emotion differences | 62,400 |
| Aggregated emotion difference groups | 624 |
| Original confusion matrices | 10,800 |
| Aggregated confusion matrices | 108 |
| Aggregated confusion-matrix cells | 3,888 |

## 3. Data Schemas

Column inventories are extracted directly from the
validated statistical datasets.

### aggregated_baseline_differences.csv

- Number of columns: 17
- Number of records: 104

```text
classifier
condition
n_partitions
arm
extractor
family
severity
pca_dim
hyperparams_json
delta_macro_f1_mean
delta_macro_f1_std
delta_macro_f1_p025
delta_macro_f1_p975
delta_accuracy_mean
delta_accuracy_std
delta_accuracy_p025
delta_accuracy_p975
```

### aggregated_confusion_matrices.csv

- Number of columns: 9
- Number of records: 3,888

```text
classifier
condition
n_partitions
true_emotion
predicted_emotion
count
true_class_support
pooled_row_fraction
mean_partition_row_fraction
```

### aggregated_emotion_differences.csv

- Number of columns: 15
- Number of records: 624

```text
classifier
condition
emotion
n_partitions
support_total
arm
extractor
family
severity
pca_dim
hyperparams_json
delta_f1_mean
delta_f1_std
delta_f1_p025
delta_f1_p975
```

### aggregated_emotion_f1.csv

- Number of columns: 15
- Number of records: 648

```text
classifier
condition
emotion
n_partitions
support_total
arm
extractor
family
severity
pca_dim
hyperparams_json
f1_mean
f1_std
f1_p025
f1_p975
```

### clean_baseline.csv

- Number of columns: 15
- Number of records: 400

```text
arm
condition
family
severity
extractor
classifier
pca_dim
hyperparams_json
partition
val_accuracy
val_macro_f1
test_accuracy
test_macro_f1
test_f1_per_class_json
fit_seconds
```

### paired_baseline_differences.csv

- Number of columns: 15
- Number of records: 10,400

```text
classifier
condition
partition
arm
extractor
family
severity
pca_dim
hyperparams_json
test_macro_f1_clean
test_macro_f1
delta_macro_f1
test_accuracy_clean
test_accuracy
delta_accuracy
```

### paired_emotion_differences.csv

- Number of columns: 14
- Number of records: 62,400

```text
classifier
condition
partition
emotion
arm
extractor
family
severity
pca_dim
hyperparams_json
support
f1
f1_clean
delta_f1
```

### partition_emotion_f1.csv

- Number of columns: 12
- Number of records: 64,800

```text
classifier
condition
partition
emotion
arm
extractor
family
severity
pca_dim
hyperparams_json
support
f1
```

### performance_aggregation.csv

- Number of columns: 22
- Number of records: 108

```text
classifier
condition
n_partitions
arm
extractor
family
severity
pca_dim
hyperparams_json
n_test_min
n_test_max
n_test_total
chance_accuracy_uniform
chance_accuracy_majority_corpus
macro_f1_mean
macro_f1_std
macro_f1_p025
macro_f1_p975
accuracy_mean
accuracy_std
accuracy_p025
accuracy_p975
```

### statistical_significance.csv

- Number of columns: 20
- Number of records: 200

```text
classifier
condition
metric
metric_role
n_pairs
n_nonzero
n_negative
n_positive
n_zero
tied_absolute_rank_duplicates
all_zero
delta_mean
delta_median
wilcoxon_statistic
p_raw
p_holm_classifier
p_holm_global
significant_raw
significant_holm_classifier
significant_holm_global
```

## 4. Numerical Conventions

- Metric scores are stored on their original 0-1 scale.
- Differences use condition minus clean.
- Negative differences indicate deterioration.
- Standard deviations use ddof=1.
- p025 and p975 represent empirical percentile endpoints.
- Sample totals across partitions include repeated observations.
- Normalized confusion values represent fractions rather than percentages.

## 5. Clean Baseline Summary

| Classifier | Macro-F1 mean | Macro-F1 SD | Accuracy mean | Accuracy SD |
|---|---:|---:|---:|---:|
| MLP | 0.763531 | 0.020455 | 0.762366 | 0.020257 |
| Random Forest | 0.681202 | 0.020170 | 0.682957 | 0.019560 |
| SVM | 0.770717 | 0.019813 | 0.769699 | 0.019704 |
| k-NN | 0.618619 | 0.019921 | 0.628585 | 0.018241 |

## 6. Statistical Testing Summary

| Metric | Tests | Raw significant | Classifier Holm | Global Holm |
|---|---:|---:|---:|---:|
| accuracy | 100 | 93 | 93 | 93 |
| macro_f1 | 100 | 93 | 91 | 90 |

## 7. Final Verification Evidence

- Numerical tolerance: 1e-12
- Numerical discrepancies: 0
- Statistical datasets verified: 10/10.
- Numerically equivalent reproduced datasets: 10/10.
- Byte-identical reproduced datasets: 10/10.
- Byte-identical reproduced verification reports: 4/4.
- Identity control: verified.
- Model retraining: none.
- Source preservation: passed with historical limitation.

Detailed verification evidence is recorded in
the Task 6 validation directory.

## 8. Interpretation Boundary

This document records descriptive results, statistical
coverage, data structure and numerical verification.

Scientific interpretation, codec comparisons, robustness
conclusions and visualizations are reserved for Task 7.
