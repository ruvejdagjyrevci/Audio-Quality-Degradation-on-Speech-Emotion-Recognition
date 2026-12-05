# Task 5.8.3 — Hyperparameter Selection

## 1. Objective

Stage 1 identifies one optimal configuration for each of four speech emotion recognition classifier families: SVM, k-NN, Random Forest, and MLP.

The selection is based exclusively on clean validation data and uses the mean macro-F1 score across five frozen, speaker-disjoint partitions.

The selected configurations are subsequently reused across all 100 Stage 2 partitions.

## 2. Experimental Setup

| Property | Setting |
|---|---|
| Dataset | CREMA-D |
| Feature extractor | XLS-R 300M |
| Original feature dimensionality | 2,048 |
| Experiment arm | X — mismatched evaluation |
| Training condition | Clean |
| Validation condition | Clean |
| Selection partitions | p000–p004 |
| Partition seeds | 1000–1004 |
| Primary selection metric | Mean validation macro-F1 |
| Test data used for selection | No |
| Classifier random state | 42 where applicable |

Each partition uses 64 training speakers, 9 validation speakers, and 18 test speakers.

The pilot partition `p005` is excluded from hyperparameter selection.

## 3. Hyperparameter Search Grids

The search includes 82 distinct hyperparameter combinations across four classifier families.

### Support Vector Machine — 16 combinations

- `kernel`: linear, RBF
- `C`: 0.1, 1, 10, 100
- RBF `gamma`: scale, 0.01, 0.001
- Fixed `class_weight`: balanced

Four linear configurations and twelve RBF configurations are evaluated.

### k-Nearest Neighbors — 24 combinations

- `n_neighbors`: 1, 3, 5, 11, 21, 41
- `weights`: uniform, distance
- `metric`: euclidean, cosine

### Random Forest — 24 combinations

- `n_estimators`: 300, 500
- `max_depth`: None, 10, 20
- `max_features`: sqrt, 0.2
- `min_samples_leaf`: 1, 3
- Fixed `class_weight`: balanced_subsample

### Multilayer Perceptron — 18 combinations

- `hidden_layer_sizes`: (256,), (512,), (256, 128)
- `alpha`: 0.0001, 0.001, 0.01
- `learning_rate_init`: 0.001, 0.0003

Additional MLP settings include ReLU activation, Adam optimization, batch size 64, maximum 300 epochs, and manual early stopping with patience 15 using the designated clean validation partition.

## 4. PCA Search

Six feature representations are evaluated:

| Configuration | Feature dimensions |
|---|---:|
| No PCA | 2,048 |
| PCA-16 | 16 |
| PCA-32 | 32 |
| PCA-64 | 64 |
| PCA-128 | 128 |
| PCA-256 | 256 |

StandardScaler is fitted on clean training data only, including for the no-PCA configuration.

PCA is fitted using standardized clean training features, and the fitted transformation is reused without refitting on validation data.

For each partition, the largest PCA representation contains 256 components. Smaller representations are obtained using the required leading components.

### Cumulative Explained Variance — Five Selection Partitions

The cumulative explained variance was extracted from the fitted PCA preprocessing caches for all five frozen Stage 1 selection partitions (`p000`–`p004`).

Each PCA transformation was fitted independently using standardized clean training features from its corresponding speaker-disjoint partition.

| PCA components | p000 | p001 | p002 | p003 | p004 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 50.8473% | 51.3349% | 51.0395% | 51.3856% | 51.3420% | 51.1899% |
| 32 | 60.8280% | 61.1697% | 60.8676% | 61.1779% | 61.0847% | 61.0256% |
| 64 | 67.7401% | 68.0283% | 67.7793% | 67.9416% | 67.9420% | 67.8863% |
| 128 | 74.2878% | 74.5494% | 74.3175% | 74.4226% | 74.4663% | 74.4087% |
| 256 | 81.1124% | 81.3027% | 81.1036% | 81.2011% | 81.2397% | 81.1919% |

The mean values are arithmetic averages across the five selection partitions, calculated from the displayed four-decimal percentages.

The selected k-NN configuration uses PCA-64, retaining approximately **67.89%** of the standardized training-feature variance on average.

The selected Random Forest configuration uses PCA-256, retaining approximately **81.19%** on average.

SVM and MLP were selected without PCA and therefore retain all 2,048 standardized feature dimensions.

The relatively small variation between partitions indicates that the cumulative explained-variance characteristics are consistent across the five selection partitions. However, explained variance measures information retained in the feature representation, not classification performance directly. The optimal PCA dimensions were selected using validation macro-F1 rather than explained variance alone.

## 5. Search Volume

| Classifier | Hyperparameter combinations | With six PCA settings | Five-partition trials |
|---|---:|---:|---:|
| SVM | 16 | 96 | 480 |
| k-NN | 24 | 144 | 720 |
| Random Forest | 24 | 144 | 720 |
| MLP | 18 | 108 | 540 |
| **Total** | **82** | **492** | **2,460** |

All 2,460 planned trials were verified as complete before final configuration selection.

## 6. Selection and Tie-Breaking Procedure

Each configuration is evaluated on partitions `p000`–`p004`.

The primary score is the arithmetic mean of the five clean-validation macro-F1 scores.

The ranking follows this deterministic order:

1. Highest mean validation macro-F1
2. Highest mean validation accuracy
3. Fewest feature dimensions
4. Alphabetical ordering of the serialized hyperparameter JSON

A separate optimal configuration is selected for each classifier family. Test-set results do not influence this selection.

## 7. Selected Optimal Configurations

| Classifier | PCA | Mean validation macro-F1 | Mean validation accuracy | Macro-F1 standard deviation |
|---|---:|---:|---:|---:|
| MLP | None | 0.781967 | 0.780337 | 0.012811 |
| SVM | None | 0.773366 | 0.771388 | 0.020879 |
| Random Forest | 256 | 0.694043 | 0.696456 | 0.028012 |
| k-NN | 64 | 0.625694 | 0.636447 | 0.027518 |

### SVM

- `kernel`: rbf
- `C`: 10
- `gamma`: scale
- `class_weight`: balanced
- PCA: None

### k-NN

- `n_neighbors`: 21
- `weights`: distance
- `metric`: euclidean
- PCA: 64

### Random Forest

- `n_estimators`: 500
- `max_depth`: None
- `max_features`: sqrt
- `min_samples_leaf`: 1
- `class_weight`: balanced_subsample
- PCA: 256

### MLP

- `hidden_layer_sizes`: (512,)
- `alpha`: 0.001
- `learning_rate_init`: 0.0003
- PCA: None

## 8. Validation Scores by Partition

| Classifier | p000 | p001 | p002 | p003 | p004 |
|---|---:|---:|---:|---:|---:|
| MLP | 0.777659 | 0.772533 | 0.766029 | 0.799862 | 0.793751 |
| SVM | 0.774475 | 0.752888 | 0.747020 | 0.793058 | 0.799390 |
| Random Forest | 0.694928 | 0.674095 | 0.653021 | 0.728377 | 0.719792 |
| k-NN | 0.624211 | 0.636862 | 0.578183 | 0.663134 | 0.626081 |

These scores are clean-validation results for the selected configurations, not final test-set results.

## 9. Configuration Export and Verification

The Stage 1 selection report confirms:

- 492 configurations ranked
- 2,460 trials verified
- Four optimal configurations selected
- No test data used for selection
- Selection status: PASSED
- Export status: PASSED

The exported selection artifact is:

`outputs/TASK 5/selection/stage1_selected_configurations.json`

Supporting metadata and validation reports:

- `outputs/TASK 5/selection/stage1_search_metadata.json`
- `outputs/TASK 5/selection/stage1_selection_report.json`

The exported configurations were subsequently used in Stage 2, where configuration consistency passed final validation.

## 10. Methodological Limitations

Hyperparameter optimization uses five frozen partitions, while the final evaluation uses 100 partitions.

Therefore, the selected configurations are optimal within the predefined search grids under the five-partition mean validation macro-F1 criterion. They are not individually optimized for every Stage 2 partition.

The relative validation performance of the four classifiers does not guarantee their relative test performance under codec degradation.

The cumulative PCA explained-variance percentages reported in Section 4 refer to partition `p000`. They must not be interpreted as five-partition averages.

These limitations are retained explicitly to ensure transparent interpretation and reproducibility of the experiment.