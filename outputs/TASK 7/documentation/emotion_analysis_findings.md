# Task 7.7 - Emotion-Level Findings

## 1. Analytical scope

Six emotion categories were evaluated across four classifiers, 25 codec conditions and 100 frozen partitions. Clean and identity recordings were retained as reference conditions.

Vulnerability was assessed using the mean per-emotion F1 loss relative to clean speech.

## 2. Overall emotion vulnerability

| Rank | Emotion | Mean clean F1 | Mean degraded F1 | Mean loss (pp) | Maximum loss (pp) |
|---:|---|---:|---:|---:|---:|
| 1 | Neutral | 78.82% | 63.58% | 15.24 | 84.28 |
| 2 | Anger | 81.59% | 71.22% | 10.37 | 85.68 |
| 3 | Happiness | 73.62% | 65.23% | 8.39 | 58.01 |
| 4 | Sadness | 63.54% | 55.83% | 7.71 | 47.46 |
| 5 | Disgust | 65.50% | 58.20% | 7.29 | 39.05 |
| 6 | Fear | 62.05% | 55.53% | 6.52 | 39.90 |

The highest mean F1 loss was observed for Neutral (15.24 pp). The smallest mean F1 loss was observed for Fear (6.52 pp).

## 3. Classifier-specific emotion vulnerability

| Classifier | Most vulnerable emotion | Mean loss (pp) | Least vulnerable emotion | Mean loss (pp) |
|---|---|---:|---|---:|
| SVM | Neutral | 16.55 | Disgust | 7.16 |
| MLP | Neutral | 15.77 | Fear | 7.45 |
| Random Forest | Neutral | 17.87 | Sadness | 5.48 |
| k-NN | Neutral | 10.77 | Sadness | 2.53 |

## 4. Largest individual emotion losses

| Classifier | Condition | Emotion | Clean F1 | Degraded F1 | Loss (pp) |
|---|---|---|---:|---:|---:|
| SVM | Codec2 1.6k | Anger | 86.48% | 0.80% | 85.68 |
| MLP | Codec2 1.6k | Anger | 86.37% | 1.79% | 84.57 |
| SVM | Codec2 1.6k | Neutral | 84.28% | 0.00% | 84.28 |
| SVM | Codec2 2.4k | Neutral | 84.28% | 0.00% | 84.28 |
| SVM | Codec2 3.2k | Neutral | 84.28% | 0.15% | 84.13 |
| SVM | Codec2 2.4k | Anger | 86.48% | 2.51% | 83.97 |
| MLP | Codec2 1.6k | Neutral | 83.69% | 0.00% | 83.69 |
| MLP | Codec2 2.4k | Neutral | 83.69% | 0.20% | 83.49 |
| MLP | Codec2 3.2k | Neutral | 83.69% | 0.42% | 83.27 |
| SVM | Codec2 3.2k | Anger | 86.48% | 5.12% | 81.36 |

## 5. Recurring increases in misclassification

Confusion matrices were normalized separately within each true-emotion row and averaged across the 100 partitions.

| True emotion | Predicted emotion | Mean shift (pp) | Comparisons with increased confusion |
|---|---|---:|---:|
| Neutral | Sadness | 7.35 | 71/100 |
| Happiness | Fear | 5.85 | 87/100 |
| Neutral | Fear | 5.69 | 99/100 |
| Sadness | Fear | 5.56 | 87/100 |
| Anger | Fear | 4.53 | 72/100 |
| Neutral | Disgust | 4.44 | 90/100 |
| Sadness | Disgust | 3.95 | 75/100 |
| Anger | Disgust | 3.31 | 54/100 |
| Neutral | Happiness | 3.16 | 94/100 |
| Disgust | Fear | 2.78 | 87/100 |

## 6. Largest condition-specific error increases

| Classifier | Condition | True emotion | Predicted emotion | Increase (pp) |
|---|---|---|---|---:|
| k-NN | Codec2 2.4k | Neutral | Sadness | 61.28 |
| k-NN | Codec2 1.6k | Neutral | Sadness | 60.57 |
| SVM | Codec2 2.4k | Anger | Fear | 59.69 |
| k-NN | Codec2 3.2k | Neutral | Sadness | 59.08 |
| SVM | Codec2 3.2k | Anger | Fear | 58.08 |
| SVM | Codec2 3.2k | Happiness | Fear | 55.18 |
| SVM | Codec2 2.4k | Happiness | Fear | 54.47 |
| SVM | Codec2 1.6k | Anger | Fear | 53.48 |
| MLP | Codec2 1.6k | Anger | Disgust | 51.89 |
| SVM | Opus 6k | Neutral | Fear | 49.11 |

## 7. Methodological limitations

- Emotion vulnerability rankings were based on mean F1 loss, rather than degraded F1 alone.
- Each codec condition and classifier received equal weight in the overall vulnerability ranking.
- Codec types contain unequal numbers of evaluation settings.
- Mean partition-row-normalized confusion matrices were used to preserve equal partition weighting.
- Pooled confusion counts represent repeated evaluation observations, not unique recordings.
- Diagonal confusion-matrix values represent emotion recall and must not be interpreted as F1.
- Changes in precision also influence emotion F1.
- Recurring error counts describe the evaluated classifier-condition combinations and are not independent statistical replications.
- Observed error patterns do not establish which acoustic emotion cues were removed by a codec.
- No new emotion-specific significance tests were performed.
- No classifier training or feature extraction was performed.

Broader scientific interpretation is reserved for the consolidated findings and discussion.
