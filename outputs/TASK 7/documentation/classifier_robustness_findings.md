# Task 7.5 - Classifier Robustness Findings

## 1. Analytical scope

Four classifiers were compared across 25 codec conditions using the existing mismatched evaluation results. Each condition-level performance estimate was calculated across 100 frozen partitions.

Clean and identity controls were excluded from the overall codec robustness averages.

## 2. Macro-F1 robustness summary

| Classifier | Clean macro-F1 | Mean degraded macro-F1 | Mean loss (pp) | Retained performance |
|---|---:|---:|---:|---:|
| k-NN | 61.86% | 56.09% | 5.77 | 90.68% |
| Random Forest | 68.12% | 58.60% | 9.52 | 86.03% |
| SVM | 77.07% | 66.49% | 10.58 | 86.27% |
| MLP | 76.35% | 65.20% | 11.15 | 85.40% |

## 3. Accuracy robustness summary

| Classifier | Clean accuracy | Mean degraded accuracy | Mean loss (pp) | Retained performance |
|---|---:|---:|---:|---:|
| SVM | 76.97% | 67.54% | 9.43 | 87.75% |
| MLP | 76.24% | 66.39% | 9.85 | 87.08% |
| Random Forest | 68.30% | 59.68% | 8.62 | 87.38% |
| k-NN | 62.86% | 57.59% | 5.27 | 91.62% |

## 4. Principal classifier findings

- The highest clean macro-F1 was obtained by SVM (77.07%).

- The highest mean degraded macro-F1 was obtained by SVM (66.49%).

- The smallest mean absolute macro-F1 loss was observed for k-NN (5.77 pp).

- The highest mean relative macro-F1 retention was observed for k-NN (90.68%).

These measures represent different properties. High absolute recognition performance does not necessarily imply low degradation sensitivity.

## 5. Condition-specific macro-F1 rankings

| Classifier | Highest performance | Smallest absolute loss | Highest retention |
|---|---:|---:|---:|
| SVM | 21 | 0 | 1 |
| MLP | 0 | 0 | 0 |
| Random Forest | 2 | 0 | 0 |
| k-NN | 2 | 25 | 24 |

Counts represent first-place rankings across the 25 codec conditions. Tied first places are counted for every tied classifier.

## 6. Worst observed degradation conditions

| Classifier | Condition | Maximum macro-F1 loss (pp) |
|---|---|---:|
| SVM | Codec2 1.6k | 54.65 |
| MLP | Codec2 1.6k | 52.55 |
| Random Forest | Codec2 1.6k | 41.48 |
| k-NN | Codec2 1.6k | 35.31 |

## 7. Baseline-robustness relationships

| Metric | Robustness measure | Pearson r |
|---|---|---:|
| Macro-F1 | mean_macro_f1_loss | 0.9377 |
| Macro-F1 | mean_macro_f1_retained | -0.8331 |
| Accuracy | mean_accuracy_loss | 0.9191 |
| Accuracy | mean_accuracy_retained | -0.7964 |

Only four classifier-level observations were available. The correlation coefficients were therefore treated exclusively as descriptive summaries.

## 8. Methodological limitations

- All 25 codec conditions were equally weighted in the overall classifier averages.
- Codec types contain different numbers of tested settings, so the overall averages are not codec-type-balanced.
- Retained performance was calculated using condition-level mean performance divided by the corresponding clean mean.
- Absolute losses and relative retention may produce different robustness rankings.
- Absolute performance loss depends partly on the starting performance level.
- Rank comparisons used values rounded to 12 decimal places. Ties received the same minimum rank.
- Correlations based on four classifiers cannot support population-level generalizations.
- Different classifier-specific PCA settings and hyperparameters prevent isolation of the classifier architecture as the sole explanatory factor.
- Repeated partitions were derived from the same corpus and are not independent replications.
- No classifier training or feature extraction was performed during this analysis.

Broader scientific interpretation is reserved for the consolidated findings and discussion.
