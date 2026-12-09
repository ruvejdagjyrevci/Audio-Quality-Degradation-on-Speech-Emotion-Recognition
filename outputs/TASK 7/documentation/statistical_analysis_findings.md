# Task 7.6 - Statistical Analysis Findings

## 1. Analytical scope

The existing paired Wilcoxon signed-rank test results were analyzed for four classifiers and 25 codec conditions.

A total of 200 statistical comparisons were examined: 100 for macro-F1 and 100 for accuracy.

Each comparison was based on paired performance differences across 100 frozen partitions.

The significance threshold was 0.05. Holm adjustment was performed within each classifier and additionally across all classifiers, separately for each metric.

## 2. Overall statistical significance

| Metric | Comparisons | Raw | Holm within classifier | Global Holm |
|---|---:|---:|---:|---:|
| Macro-F1 | 100 | 93 | 91 | 90 |
| Accuracy | 100 | 93 | 93 | 93 |

## 3. Classifier-specific significance

| Metric | Classifier | Raw | Holm within classifier | Global Holm |
|---|---|---:|---:|---:|
| Macro-F1 | SVM | 25 | 25 | 25 |
| Macro-F1 | MLP | 25 | 25 | 25 |
| Macro-F1 | Random Forest | 25 | 25 | 24 |
| Macro-F1 | k-NN | 18 | 16 | 16 |
| Accuracy | SVM | 25 | 25 | 25 |
| Accuracy | MLP | 25 | 25 | 25 |
| Accuracy | Random Forest | 24 | 24 | 24 |
| Accuracy | k-NN | 19 | 19 | 19 |

## 4. Statistical significance and practical relevance

Adjusted p-values were interpreted together with the magnitude and direction of the paired performance differences.

### Macro-F1

- Globally significant comparisons: 90/100.

- Comparisons not significant after global Holm correction: 10/100.

- Largest mean loss: 54.6517 percentage points for SVM under Codec2 1.6k.

- Corresponding globally adjusted p-value: 3.89656e-16.

- Smallest absolute mean difference among globally significant comparisons: 0.2151 percentage points for k-NN under MP3 128k.

- Corresponding adjusted p-value: 0.0312481.

- Largest absolute mean difference among comparisons not significant after global Holm correction: 0.2101 percentage points for k-NN under Opus 24k.

- Corresponding adjusted p-value: 0.275074.

### Accuracy

- Globally significant comparisons: 93/100.

- Comparisons not significant after global Holm correction: 7/100.

- Largest mean loss: 46.8011 percentage points for SVM under Codec2 1.6k.

- Corresponding globally adjusted p-value: 3.88887e-16.

- Smallest absolute mean difference among globally significant comparisons: 0.1829 percentage points for SVM under AAC 128k.

- Corresponding adjusted p-value: 0.00746804.

- Largest absolute mean difference among comparisons not significant after global Holm correction: 0.1550 percentage points for k-NN under Opus 24k.

- Corresponding adjusted p-value: 0.618461.

## 5. Direction of significant comparisons

| Metric | Negative mean difference | Positive mean difference | Unchanged mean |
|---|---:|---:|---:|
| Macro-F1 | 89 | 1 | 0 |
| Accuracy | 92 | 1 | 0 |

The direction was determined from the mean paired difference. The Wilcoxon tests were two-sided; the sign of the mean difference provides descriptive context rather than a separate directional hypothesis test.

## 6. Scientific interpretation

The observed differences remained statistically significant for most classifier-codec combinations after adjustment for multiple comparisons.

The lower number of statistically significant comparisons observed for k-NN does not independently establish greater robustness. Robustness must be assessed from the magnitude of the observed performance losses and relative retention.

A statistically significant result does not imply that the associated difference is operationally important. Conversely, a non-significant result does not establish equivalence or absence of a degradation effect.

## 7. Methodological limitations

- The 100 frozen partitions were generated from the same corpus and contain overlapping observations.
- Partition-level differences cannot be treated as fully independent replications.
- Consequently, the nominal Wilcoxon p-values must be interpreted as exploratory evidence.
- Holm adjustment addresses multiple comparisons but does not resolve dependence between partition observations.
- Empirical percentile intervals describe observed partition variability and are not confidence intervals for the population mean.
- No universal threshold for practically important performance loss was imposed.
- Statistical significance was not interpreted as a standardized effect-size measure.
- No additional hypothesis tests were performed.
- No classifier training or feature extraction was performed.
