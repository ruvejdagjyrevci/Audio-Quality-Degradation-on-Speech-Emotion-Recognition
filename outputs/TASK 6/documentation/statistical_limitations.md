# Task 6.9.4 — Statistical Limitations

## 1. Single-Corpus Scope

The experimental study is restricted to the CREMA-D corpus.

The findings concern acted, studio-recorded North American English speech.

Consequently, the results cannot automatically be generalized to natural emotional speech, spontaneous conversations, other languages, different recording environments or different speaker populations.

## 2. Experimental Scope

The Semester 1 investigation is restricted to:

- Family B codec degradations.
- XLS-R 300M embeddings.
- Mismatched evaluation using clean-trained classifiers.
- Four classifier architectures with selected configurations.

Additional degradation families, alternative embedding models and matched-condition training remain outside the current experimental scope.

The mismatched evaluation does not independently separate emotion-information loss from train-test distribution mismatch.

## 3. Repeated Partition Dependence

All 100 frozen partitions originate from the same corpus.

Although speakers are separated between training, validation and testing within each partition, speakers and recordings may recur across different partitions.

Therefore, the 100 partition-level observations must not be interpreted as 100 independent experimental replications.

The Wilcoxon signed-rank tests and associated adjusted p-values should be interpreted as exploratory statistical evidence because the independence assumption is not fully supported.

Multiple-comparison correction does not eliminate dependence between partition-level observations.

## 4. Empirical Percentile Intervals

The reported 2.5th and 97.5th percentile endpoints describe the empirical distribution of observed partition-level performance.

They represent variability across the frozen evaluation partitions.

They are not confidence intervals for the estimated population mean and do not establish population-level coverage probabilities.

## 5. Hyperparameter Selection

Classifier hyperparameters and PCA configurations were selected using the mean clean-validation macro-F1 across five predefined partitions, p000-p004.

The selected configurations were subsequently reused across all 100 evaluation partitions.

Hyperparameters were not independently optimized for every partition or degraded condition.

The five selection partitions are included in the complete evaluation set.

Although test metrics were not used directly for hyperparameter selection, the experimental design is not equivalent to fully nested cross-validation.

Consequently, the results characterize the selected classifier configurations rather than every possible configuration of each classifier family.

## 6. Statistical Significance and Practical Importance

Statistically detectable performance differences do not necessarily imply practically important degradation effects.

Conversely, a non-significant result does not establish equivalence between clean and degraded performance.

Statistical results must be interpreted together with:

- Mean absolute performance differences.
- Partition-level variability.
- Clean baseline performance.
- Emotion-level changes.
- Confusion-matrix patterns.

The two-sided Wilcoxon signed-rank test does not exclusively test for performance deterioration.

A significant difference may indicate either deterioration or improvement.

## 7. Multiple Comparisons

Holm corrections are applied separately for macro-F1 and accuracy.

Classifier-specific correction covers 25 codec comparisons per classifier and metric.

Global correction covers 100 classifier-codec comparisons per metric.

The global correction does not jointly control all 200 primary and secondary tests as one family.

## 8. Confusion-Matrix Aggregation

Pooled confusion matrices include repeated observations across evaluation partitions.

Their total counts must not be interpreted as the number of unique recordings.

Pooled row-normalized matrices and equally weighted mean partition-normalized matrices use different weighting conventions.

Mean partition-level F1 and F1 calculated from pooled confusion counts are not interchangeable.

## 9. Chance-Level References

The uniform random accuracy reference and corpus majority-class reference are descriptive accuracy baselines.

They are not macro-F1 baselines or independently evaluated partition-specific classifiers.

## 10. Numerical and Software Limitations

Statistical output validation uses an absolute numerical tolerance of 1e-12.

Wilcoxon rank-input differences are rounded to 12 decimal places to reduce floating-point artifacts.

P-value verification reuses the SciPy implementation, while signed-rank statistics and Holm corrections are independently reconstructed.

Byte-identical reproducibility was demonstrated within the current software environment.

Cross-platform and cross-version byte identity has not been established.

Task 6.5 generated pandas deprecation warnings related to set_index(verify_integrity=True).

All numerical checks passed and no numerical impact was identified. Future compatibility maintenance remains advisable.

## 11. Historical Source-Preservation Limitation

Task 6.8 confirmed zero content differences for 41 Git-tracked Task 5 artifacts relative to the identified Task 5 reference commit.

Seven historical checksum checks also passed.

All 10,800 original confusion matrices matched their recorded Task 6.7 checksum inventory.

However, 10,909 files did not have independently established pre-Task-6 checksums.

This limits retrospective verification of their complete historical preservation.

No source modification or corruption was detected.

All 11,069 protected files remained unchanged throughout final statistical validation.

The limitation concerns historical verification evidence rather than a detected numerical failure.

## 12. Restrictions on Generalization

The statistical findings characterize the evaluated corpus, codecs, XLS-R representations, selected classifiers and frozen partition design.

They should not be presented as universal conclusions about speech emotion recognition systems or all real-world audio degradation scenarios.
