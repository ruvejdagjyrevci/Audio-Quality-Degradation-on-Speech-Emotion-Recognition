# Task 5.8.1 — Classification Methodology

## 1. Experimental Objective

Task 5 evaluates the robustness of speech emotion recognition classifiers under audio quality degradation.

The implemented experiment follows a **mismatched evaluation protocol (X)**: classifiers are trained using clean speech features and subsequently evaluated using clean, identity-control, and codec-degraded speech features.

This design measures how audio degradation affects recognition performance without retraining classifiers for individual degraded conditions.

## 2. Dataset and Feature Representation

The experiment uses the CREMA-D dataset, containing 7,442 speech recordings from 91 speakers across six emotion categories.

The implemented classification pipeline uses pretrained XLS-R 300M speech representations, stored as 2,048-dimensional feature vectors.

Each audio condition has a corresponding feature array aligned with the original recording manifest.

## 3. Speaker-Disjoint Data Partitioning

The experiment uses 100 predefined, frozen data partitions, numbered `p000` through `p099`.

Each partition divides the 91 speakers into mutually exclusive groups:

- Training: 64 speakers
- Validation: 9 speakers
- Testing: 18 speakers

No speaker appears in more than one group within the same partition.

The partition definitions and associated random seeds are preserved throughout the experiment to support reproducibility and prevent speaker leakage.

## 4. Preprocessing

Preprocessing is performed independently for each frozen partition.

The StandardScaler is fitted exclusively on clean training features. The fitted scaler is subsequently reused for validation and test features without refitting.

PCA is fitted on standardized clean training features, producing up to 256 principal components.

The experiment supports the following feature representations:

- No PCA: 2,048 standardized features
- PCA: 16, 32, 64, 128, or 256 components

The same fitted transformations are applied to all evaluation conditions within the corresponding partition.

This prevents validation and test information from influencing preprocessing parameters.

## 5. Classifier Selection — Stage 1

Four classifier families are evaluated:

- Support Vector Machine (SVM)
- k-Nearest Neighbors (k-NN)
- Random Forest
- Multilayer Perceptron (MLP)

Stage 1 performs hyperparameter selection using five frozen partitions, `p000`–`p004`.

The predefined search consists of 492 unique classifier configurations, evaluated across five partitions, producing 2,460 validation trials.

Configurations are selected independently within each classifier family using **mean clean-validation macro-F1**.

The test sets are not used for hyperparameter selection.

One optimal configuration per classifier family is exported for Stage 2.

## 6. Final Classification and Evaluation — Stage 2

Stage 2 applies the four selected configurations across all 100 frozen partitions.

The implemented experimental design includes:

- 4 classifier families
- 100 speaker-disjoint partitions
- 400 clean-trained classifier instances
- 27 evaluation conditions per classifier instance

The 27 conditions consist of clean speech, an identity control, and 25 codec-degraded conditions.

This produces:

**400 × 27 = 10,800 evaluation records.**

Each classifier is trained using clean training features from its corresponding partition.

The MLP uses the designated clean validation split for manual early stopping, with the best model state restored.

Each trained model is evaluated on the corresponding partition's test recordings under every audio condition.

## 7. Evaluation Metrics

The primary model-selection metric is macro-averaged F1.

The evaluation pipeline records accuracy, macro-F1, per-class F1, and confusion matrices.

Macro-F1 gives equal weight to all six emotion classes, regardless of their relative frequency.

The evaluation also records relevant experimental metadata, including classifier configuration, PCA dimensionality, partition identifier, audio condition, and model fitting time.

## 8. Validation and Reproducibility

The completed experiment undergoes independent validation covering:

- Output completeness and uniqueness
- Speaker partition and label alignment
- Preprocessing isolation
- Selected configuration consistency
- Numerical and metric integrity
- Clean–identity consistency
- Recovery of interrupted processing
- Reproducibility through selected model retraining

The final validation confirms 10,800 evaluation records and 10,800 corresponding confusion matrices, with all nine reported validation checks passing.

## 9. Methodological Limitations

Hyperparameter selection uses five predefined partitions, while the selected configurations are reused across 100 partitions.

Consequently, the selected configurations are optimal according to the predefined Stage 1 search and selection criterion, but are not independently optimized for every Stage 2 partition.

The experiment evaluates the mismatched protocol only. Its conclusions therefore concern the robustness of clean-trained classifiers when exposed to degraded speech, rather than the effectiveness of retraining classifiers on degraded audio.

The results are based on the selected dataset, speech representation, classifier families, codec conditions, and frozen experimental design. Generalization beyond those settings requires additional evaluation.