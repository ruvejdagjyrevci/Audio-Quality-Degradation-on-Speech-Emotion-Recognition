# Task 6.3 — Partition-Level Metrics Verification Report

## Status
PASSED — All completed metric verification checks succeeded.

## Source
- Results: outputs/TASK 5/results/stage2/mismatched_results.csv
- Matrices: outputs/TASK 5/results/stage2/confusions/
- Evaluations: 10,800
- Classifiers: 4
- Conditions: 27
- Speaker-disjoint partitions: 100

## Verification Results

| Task | Verification | Checked | Discrepancies | Result |
|---|---|---:|---:|---|
| 6.3.1 | Test metric validity and coverage | 10,800 records | 0 | PASS |
| 6.3.2 | Confusion-matrix dimensions and values | 10,800 matrices | 0 | PASS |
| 6.3.3 | Accuracy reconstruction | 10,800 scores | 0 | PASS |
| 6.3.4 | Macro-F1 reconstruction | 10,800 scores | 0 | PASS |
| 6.3.5 | Per-class F1 reconstruction | 64,800 scores | 0 | PASS |
| 6.3.6 | Clean-identity metric consistency | 400 pairs | 0 | PASS |

## Numerical Tolerances

| Metric | Maximum absolute difference | Acceptance tolerance | Result |
|---|---:|---:|---|
| Accuracy | 5.551115123125783e-17 | 1e-12 | PASS |
| Macro-F1 | 8.326672684688674e-17 | 1e-12 | PASS |
| Per-class F1 | 0.0 | 1e-12 | PASS |
| Clean-identity scores | 0.0 | Exact equality | PASS |

All test accuracy and macro-F1 values were finite and within [0, 1].

All confusion matrices had shape (6, 6), finite values,
and nonnegative integer-valued counts.

All per-class F1 values matched their reconstructed values.

## Supplementary Verification

- Confusion matrices checked: 10,800
- Speaker-disjoint partitions checked: 100
- Class-support mismatches within partitions: 0
- Result: PASS

## Issues and Resolutions

1. Initial Task 6.3.1 verification command incorrectly called
   DataFrame.between(), which is not supported by pandas.
   Resolution: Replaced it with NumPy finite-value and range checks.
   The corrected verification passed for all 10,800 records.
   No dataset changes were required.

2. No metric discrepancies, invalid confusion matrices,
   reconstruction failures, or clean-identity mismatches
   were detected.

## Statistical and Reproducibility Notes

- Emotion order: ANG, DIS, FEA, HAP, NEU, SAD.
- Macro-F1 uses the unweighted mean of six class F1 scores.
- The reconstructed per-class F1 convention assigns zero when
  its denominator is zero.
- These checks validate existing test metrics; they do not
  produce aggregated results or statistical significance tests.
- All Task 5 artifacts were treated as read-only inputs.

## Conclusion

Task 6.3 metric verification checks passed.
The validated partition-level results are suitable inputs
for Task 6.4 performance aggregation.

This report records results from independently executed
terminal verifications during Task 6.
