# Task 7.3 - Model Selection Findings

## 1. Search coverage

- Validation trials: 2,460.
- Ranked configurations: 492.
- Selection partitions: p000-p004.
- Selection metric: mean clean-validation macro-F1.
- PCA settings: 16, 32, 64, 128, 256 and no PCA.

## 2. Selected configurations

| Classifier | PCA | Macro-F1 | Accuracy |
|---|---|---:|---:|
| SVM | No PCA | 77.34% | 77.14% |
| MLP | No PCA | 78.20% | 78.03% |
| Random Forest | 256 | 69.40% | 69.65% |
| k-NN | 64 | 62.57% | 63.64% |

## 3. Selected hyperparameters

### SVM

```json
{
  "C": 10,
  "class_weight": "balanced",
  "gamma": "scale",
  "kernel": "rbf"
}
```

### MLP

```json
{
  "alpha": 0.001,
  "hidden_layer_sizes": [
    512
  ],
  "learning_rate_init": 0.0003
}
```

### Random Forest

```json
{
  "class_weight": "balanced_subsample",
  "max_depth": null,
  "max_features": "sqrt",
  "min_samples_leaf": 1,
  "n_estimators": 500
}
```

### k-NN

```json
{
  "metric": "euclidean",
  "n_neighbors": 21,
  "weights": "distance"
}
```

## 4. PCA validation comparisons

| Classifier | PCA setting | Best macro-F1 | Median macro-F1 |
|---|---|---:|---:|
| MLP | 16 | 66.80% | 65.56% |
| MLP | 32 | 71.69% | 70.97% |
| MLP | 64 | 76.08% | 75.20% |
| MLP | 128 | 76.38% | 76.01% |
| MLP | 256 | 77.07% | 76.57% |
| MLP | No PCA | 78.20% | 77.61% |
| Random Forest | 16 | 63.88% | 62.93% |
| Random Forest | 32 | 67.79% | 66.68% |
| Random Forest | 64 | 68.99% | 67.24% |
| Random Forest | 128 | 68.84% | 66.80% |
| Random Forest | 256 | 69.40% | 66.18% |
| Random Forest | No PCA | 68.19% | 67.73% |
| SVM | 16 | 65.50% | 61.95% |
| SVM | 32 | 71.78% | 68.92% |
| SVM | 64 | 75.17% | 73.72% |
| SVM | 128 | 76.03% | 73.38% |
| SVM | 256 | 76.59% | 72.37% |
| SVM | No PCA | 77.34% | 74.58% |
| k-NN | 16 | 59.70% | 57.44% |
| k-NN | 32 | 62.31% | 60.20% |
| k-NN | 64 | 62.57% | 60.07% |
| k-NN | 128 | 62.29% | 59.99% |
| k-NN | 256 | 61.64% | 59.83% |
| k-NN | No PCA | 60.64% | 58.63% |

## 5. Explained variance

| Components | Mean retained variance | Minimum | Maximum |
|---:|---:|---:|---:|
| 16 | 51.19% | 50.85% | 51.39% |
| 32 | 61.03% | 60.83% | 61.18% |
| 64 | 67.89% | 67.74% | 68.03% |
| 128 | 74.41% | 74.29% | 74.55% |
| 256 | 81.19% | 81.10% | 81.30% |

## 6. Methodological limitations

- All performance comparisons use existing clean-validation results.
- The same five partitions were used for configuration selection.
- Selected validation scores are not independent test estimates.
- Best-per-dimension comparisons may involve different hyperparameters.
- Matched configuration comparisons hold hyperparameters fixed.
- No PCA retains the original 2,048 feature dimensions.
- Explained variance is derived from fitted clean-training PCA models.
- Retained variance does not directly measure retained emotion information.
- PCA-degradation interactions cannot be established from these results.
- No models or preprocessing transformations were refitted.

Broader scientific interpretation is reserved for Task 7.9.
