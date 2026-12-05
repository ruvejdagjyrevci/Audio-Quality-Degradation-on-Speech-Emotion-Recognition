# Task 6.9.1 — Statistical Methodology

## 1. Experimental Scope

| Component | Configuration |
|---|---|
| Dataset | CREMA-D |
| Recordings | 7,442 |
| Speakers | 91 |
| Emotion classes | 6 |
| Feature extractor | XLS-R 300M |
| Evaluation arm | Mismatched (X) |
| Training condition | Clean |
| Evaluation conditions | 27 |
| Classifiers | SVM, k-NN, Random Forest, MLP |
| Frozen partitions | 100 |
| Evaluation records | 10,800 |

Task 6 processes the validated classification results generated during Task 5.
No additional feature extraction, preprocessing fitting or model training is performed.

## 2. Evaluation Metrics

### Accuracy

Accuracy is calculated as the number of correctly classified test observations divided by the total number of test observations.

For a confusion matrix, accuracy equals the diagonal sum divided by the total matrix count.

### Per-Class F1

For emotion class k:

F1(k) = 2TP(k) / [2TP(k) + FP(k) + FN(k)]

A zero denominator produces an F1 score of zero.

### Macro-F1

Macro-F1 is the arithmetic mean of the six emotion-specific F1 scores, assigning equal weight to every emotion class.

Macro-F1 is the primary evaluation metric.
Accuracy is the secondary evaluation metric.

## 3. Chance-Level References

| Reference | Accuracy |
|---|---:|
| Uniform random classification | 1/6 = 16.6667% |
| Corpus majority-class reference | 1271/7442 = approximately 17.08% |

These references apply to accuracy rather than macro-F1.
The majority-class reference is calculated at corpus level and does not represent a partition-specific baseline.

## 4. Partition-Level Aggregation

For each classifier-condition combination, the following statistics are calculated across 100 frozen partitions:

- Arithmetic mean.
- Sample standard deviation (ddof=1).
- Empirical 2.5th percentile.
- Empirical 97.5th percentile.
- Number of partitions.

Percentiles are calculated using linear interpolation.

Each partition contributes equal weight regardless of its test sample count.

The empirical percentile interval describes observed partition-level variability. It is not a confidence interval for the estimated mean.

Metric values are retained on their original 0–1 scale without premature rounding.

## 5. Paired Performance Differences

Every non-clean observation is paired with its corresponding clean observation using the same classifier and partition.

Delta = condition metric - clean metric

- Negative delta: performance deterioration.
- Positive delta: performance improvement.
- Zero delta: unchanged performance.

Multiplying delta by 100 expresses the absolute performance difference in percentage points.

Identity is retained as an experimental control and must produce exactly zero differences.

## 6. Statistical Significance Testing

Paired macro-F1 differences are evaluated using two-sided Wilcoxon signed-rank tests.

Null hypothesis: the distribution of paired differences is symmetric about zero.

Alternative hypothesis: the distribution is not symmetric about zero.

| Parameter | Configuration |
|---|---|
| Primary metric | Macro-F1 |
| Secondary metric | Accuracy |
| Paired observations | 100 |
| Significance level | 0.05 |
| Alternative | Two-sided |
| Zero-difference method | wilcox |
| P-value method | auto |
| Continuity correction | Disabled |
| Rank-input rounding | 12 decimal places |
| All-zero statistic convention | 0 |
| All-zero p-value convention | 1 |

Rounding is applied only to the Wilcoxon input differences to reduce floating-point artifacts in tied ranks.

Clean self-comparisons and identity controls are excluded from significance testing.

The complete analysis contains 100 macro-F1 tests and 100 secondary accuracy tests.

## 7. Multiple-Comparison Correction

Holm–Bonferroni correction is applied within each classifier and metric across its 25 codec comparisons.

An additional global Holm correction is retained across all 100 classifier-codec comparisons for each metric.

The exported results contain:

- Raw p-values.
- Classifier-specific Holm-adjusted p-values.
- Global Holm-adjusted p-values.
- Corresponding significance indicators.

Macro-F1 and accuracy are treated as separate testing families.

## 8. Emotion-Level Metrics

Canonical emotion ordering:

ANG, DIS, FEA, HAP, NEU, SAD.

Per-class F1 scores are aggregated across 100 partitions using the same statistical conventions as the overall metrics.

Emotion-level degradation differences are paired using classifier, partition and emotion identifiers.

## 9. Confusion-Matrix Aggregation

Rows represent true emotions.
Columns represent predicted emotions.

Three representations are retained:

1. Summed raw counts across 100 partitions.
2. Row-normalized pooled counts.
3. Mean of partition-level row-normalized matrices.

Pooled counts include repeated test observations across partitions and do not represent unique recordings.

F1 calculated from pooled confusion matrices is not substituted for mean partition-level F1.

## 10. Numerical Validation and Reproducibility

The numerical acceptance tolerance is 1e-12.

Metric reconstruction, aggregation, paired differences, statistical testing, confusion-matrix normalization and identity consistency are verified.

The complete statistical calculation pipeline was reproduced in an isolated temporary workspace during Task 6.8.

All ten statistical datasets and four calculation verification reports were reproduced with identical SHA-256 checksums.

Scientific interpretation is reserved for Task 7.
