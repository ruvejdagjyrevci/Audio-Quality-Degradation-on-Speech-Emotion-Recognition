# Task 7 - Figure Captions

Principal scientific figures: 39.

Supplementary confusion matrices: 108.

Inventory identifiers are not final research report figure numbers.

## Experimental Design

### F001 - emotion_class_distribution

Recording counts and corpus proportions for each emotion.

File: `outputs/TASK 7/figures/experimental_design/emotion_class_distribution.png`

### F002 - speaker_recording_distribution

Recording counts for all 91 speakers, ordered by count.

File: `outputs/TASK 7/figures/experimental_design/speaker_recording_distribution.png`

### F003 - recording_duration_distribution

Recording duration histogram with mean and median references.

File: `outputs/TASK 7/figures/experimental_design/recording_duration_distribution.png`

### F004 - speaker_disjoint_partition_design

Fixed speaker allocation within each frozen partition.

File: `outputs/TASK 7/figures/experimental_design/speaker_disjoint_partition_design.png`

### F005 - partition_recording_variability

Recording-count distributions across the 100 frozen partitions.

File: `outputs/TASK 7/figures/experimental_design/partition_recording_variability.png`

### F006 - experimental_pipeline

Clean-trained classifiers evaluated on clean, identity and codec-degraded test audio using frozen preprocessing.

File: `outputs/TASK 7/figures/experimental_design/experimental_pipeline.png`

## Hyperparameter Pca

### F007 - hyperparameter_search_rankings

All 492 configurations ranked by mean clean-validation macro-F1 across five selection partitions.

File: `outputs/TASK 7/figures/hyperparameter_pca/hyperparameter_search_rankings.png`

### F008 - selected_classifier_performance

Selected clean-validation configurations with individual partition-level scores.

File: `outputs/TASK 7/figures/hyperparameter_pca/selected_classifier_performance.png`

### F009 - pca_validation_performance

Best and median configuration performance at each PCA setting; no PCA retains 2,048 features.

File: `outputs/TASK 7/figures/hyperparameter_pca/pca_validation_performance.png`

### F010 - pca_vs_no_pca

Performance differences between PCA and no-PCA settings with identical classifier hyperparameters.

File: `outputs/TASK 7/figures/hyperparameter_pca/pca_vs_no_pca.png`

### F011 - pca_explained_variance

Cumulative explained variance of the existing clean-training PCA models for p000-p004.

File: `outputs/TASK 7/figures/hyperparameter_pca/pca_explained_variance.png`

## Performance

### F012 - clean_baseline_performance

Mean clean-test macro-F1 and accuracy across 100 partitions. Error bars represent sample standard deviations. Chance references apply to accuracy only.

File: `outputs/TASK 7/figures/performance/clean_baseline_performance.png`

### F013 - degradation_performance_heatmaps

Mean macro-F1 and accuracy for four classifiers across all 27 evaluation conditions and 100 frozen partitions.

File: `outputs/TASK 7/figures/performance/degradation_performance_heatmaps.png`

### F014 - degradation_baseline_difference_heatmaps

Mean paired performance differences relative to clean speech in percentage points. Negative values indicate deterioration. The clean reference is zero by definition.

File: `outputs/TASK 7/figures/performance/degradation_baseline_difference_heatmaps.png`

### F015 - codec_bitrate_macro_f1_curves

Mean Macro-F1 across the five codecs with multiple bitrate settings. Dashed lines represent classifier-specific clean baselines. Single-setting codecs are included in the overall heatmaps and degradation rankings.

File: `outputs/TASK 7/figures/performance/codec_bitrate_macro_f1_curves.png`

### F016 - codec_bitrate_accuracy_curves

Mean Accuracy across the five codecs with multiple bitrate settings. Dashed lines represent classifier-specific clean baselines. Single-setting codecs are included in the overall heatmaps and degradation rankings.

File: `outputs/TASK 7/figures/performance/codec_bitrate_accuracy_curves.png`

### F017 - codec_degradation_ranking

Ranking of all 25 codec conditions by mean macro-F1 loss, with equal weighting across the four classifiers. Positive loss indicates deterioration; negative loss indicates improvement. Individual classifier losses are shown as points.

File: `outputs/TASK 7/figures/performance/codec_degradation_ranking.png`

### F018 - partition_macro_f1_distributions

Macro-F1 distributions across 100 partitions for all classifiers and conditions. Boxes represent the interquartile range, central lines represent medians, whiskers follow the 1.5-IQR convention, and diamonds represent means.

File: `outputs/TASK 7/figures/performance/partition_macro_f1_distributions.png`

### F019 - partition_standard_deviation_heatmaps

Sample standard deviations of macro-F1 and accuracy across 100 partitions, calculated using ddof=1 and expressed in percentage points.

File: `outputs/TASK 7/figures/performance/partition_standard_deviation_heatmaps.png`

### F020 - partition_macro_f1_percentile_intervals

Mean Macro-F1 and empirical 2.5th-97.5th percentile intervals across 100 partitions. These intervals describe the observed partition-level distribution and are not confidence intervals for the mean.

File: `outputs/TASK 7/figures/performance/partition_macro_f1_percentile_intervals.png`

### F021 - partition_accuracy_percentile_intervals

Mean Accuracy and empirical 2.5th-97.5th percentile intervals across 100 partitions. These intervals describe the observed partition-level distribution and are not confidence intervals for the mean.

File: `outputs/TASK 7/figures/performance/partition_accuracy_percentile_intervals.png`

## Robustness

### F022 - classifier_absolute_degradation_losses

Mean absolute performance losses across the 25 codec conditions. Vertical lines represent the minimum-to-maximum condition-level loss range, not confidence intervals.

File: `outputs/TASK 7/figures/robustness/classifier_absolute_degradation_losses.png`

### F023 - classifier_retained_performance

Retained performance calculated as the condition mean divided by the corresponding classifier's clean mean. Each point represents one codec condition; 100% indicates unchanged performance.

File: `outputs/TASK 7/figures/robustness/classifier_retained_performance.png`

### F024 - condition_specific_classifier_rankings

Condition-specific rankings based on absolute degraded recognition performance. Rank 1 indicates the highest performance.

File: `outputs/TASK 7/figures/robustness/condition_specific_classifier_rankings.png`

### F025 - condition_specific_robustness_rankings

Condition-specific rankings based on absolute performance loss relative to each classifier's clean baseline. Rank 1 indicates the smallest loss.

File: `outputs/TASK 7/figures/robustness/condition_specific_robustness_rankings.png`

### F026 - codec_specific_classifier_robustness

Mean absolute performance losses within each codec type. Conditions are equally weighted within each type. The number of evaluated settings differs between codecs.

File: `outputs/TASK 7/figures/robustness/codec_specific_classifier_robustness.png`

### F027 - baseline_robustness_relationship

Descriptive relationships between clean performance and mean absolute loss or retained performance. Each point represents one classifier. Correlations are descriptive and are not inferential tests.

File: `outputs/TASK 7/figures/robustness/baseline_robustness_relationship.png`

## Statistical Significance

### F028 - paired_macro_f1_differences

Mean paired Macro-F1 differences and empirical percentile intervals across the 100 frozen partitions. Intervals describe observed variability, not confidence intervals.

File: `outputs/TASK 7/figures/statistical_significance/paired_macro_f1_differences.png`

### F029 - paired_accuracy_differences

Mean paired Accuracy differences and empirical percentile intervals across the 100 frozen partitions. Intervals describe observed variability, not confidence intervals.

File: `outputs/TASK 7/figures/statistical_significance/paired_accuracy_differences.png`

### F030 - macro_f1_statistical_significance_heatmaps

Raw and Holm-adjusted Macro-F1 p-values from paired Wilcoxon signed-rank tests. Classifier-wise correction covers 25 codec comparisons; global correction covers 100 comparisons separately for each metric.

File: `outputs/TASK 7/figures/statistical_significance/macro_f1_statistical_significance_heatmaps.png`

### F031 - accuracy_statistical_significance_heatmaps

Raw and Holm-adjusted Accuracy p-values from paired Wilcoxon signed-rank tests. Classifier-wise correction covers 25 codec comparisons; global correction covers 100 comparisons separately for each metric.

File: `outputs/TASK 7/figures/statistical_significance/accuracy_statistical_significance_heatmaps.png`

### F032 - performance_loss_vs_statistical_significance

Mean paired performance loss compared with globally Holm-adjusted p-values. Each point represents one classifier-codec comparison. Statistical significance does not establish practical importance.

File: `outputs/TASK 7/figures/statistical_significance/performance_loss_vs_statistical_significance.png`

## Emotion Level

### F033 - clean_emotion_f1_heatmap

Mean per-emotion F1 across 100 clean-test partitions.

File: `outputs/TASK 7/figures/emotion_level/clean_emotion_f1_heatmap.png`

### F034 - emotion_condition_f1_heatmaps

Per-emotion F1 across all classifiers and 27 evaluation conditions.

File: `outputs/TASK 7/figures/emotion_level/emotion_condition_f1_heatmaps.png`

### F035 - emotion_degradation_loss_heatmaps

Mean emotion F1 losses relative to clean speech. Positive values indicate deterioration and negative values indicate improvement.

File: `outputs/TASK 7/figures/emotion_level/emotion_degradation_loss_heatmaps.png`

### F036 - emotion_vulnerability_ranking

Emotions ranked by their mean F1 loss across four classifiers and 25 codec conditions. Individual classifier averages are shown as points.

File: `outputs/TASK 7/figures/emotion_level/emotion_vulnerability_ranking.png`

### F037 - emotion_vulnerability_bitrate_curves

Mean emotion F1 losses across the four classifiers for each multi-bitrate codec. Positive values represent deterioration relative to clean speech.

File: `outputs/TASK 7/figures/emotion_level/emotion_vulnerability_bitrate_curves.png`

### F038 - clean_confusion_matrices_overview

Clean confusion matrices obtained by averaging row-normalized matrices across 100 partitions.

File: `outputs/TASK 7/figures/emotion_level/clean_confusion_matrices_overview.png`

## Confusion Matrices

### F039 - svm_clean_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under Clean, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_clean_confusion_matrix.png`

### F040 - svm_identity_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under Identity, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_identity_confusion_matrix.png`

### F041 - svm_g711_alaw_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under G.711 A-law, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_g711_alaw_confusion_matrix.png`

### F042 - svm_g711_ulaw_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under G.711 mu-law, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_g711_ulaw_confusion_matrix.png`

### F043 - svm_g722_64k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under G.722 64k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_g722_64k_confusion_matrix.png`

### F044 - svm_g726_16k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under G.726 16k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_g726_16k_confusion_matrix.png`

### F045 - svm_g726_24k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under G.726 24k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_g726_24k_confusion_matrix.png`

### F046 - svm_g726_32k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under G.726 32k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_g726_32k_confusion_matrix.png`

### F047 - svm_g726_40k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under G.726 40k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_g726_40k_confusion_matrix.png`

### F048 - svm_gsm_fr_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under GSM-FR, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_gsm_fr_confusion_matrix.png`

### F049 - svm_opus_6k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under Opus 6k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_opus_6k_confusion_matrix.png`

### F050 - svm_opus_8k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under Opus 8k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_opus_8k_confusion_matrix.png`

### F051 - svm_opus_12k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under Opus 12k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_opus_12k_confusion_matrix.png`

### F052 - svm_opus_16k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under Opus 16k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_opus_16k_confusion_matrix.png`

### F053 - svm_opus_24k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under Opus 24k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_opus_24k_confusion_matrix.png`

### F054 - svm_opus_32k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under Opus 32k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_opus_32k_confusion_matrix.png`

### F055 - svm_opus_64k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under Opus 64k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_opus_64k_confusion_matrix.png`

### F056 - svm_speex_nb_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under Speex NB, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_speex_nb_confusion_matrix.png`

### F057 - svm_codec2_1600_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under Codec2 1.6k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_codec2_1600_confusion_matrix.png`

### F058 - svm_codec2_2400_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under Codec2 2.4k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_codec2_2400_confusion_matrix.png`

### F059 - svm_codec2_3200_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under Codec2 3.2k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_codec2_3200_confusion_matrix.png`

### F060 - svm_mp3_32k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under MP3 32k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_mp3_32k_confusion_matrix.png`

### F061 - svm_mp3_64k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under MP3 64k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_mp3_64k_confusion_matrix.png`

### F062 - svm_mp3_128k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under MP3 128k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_mp3_128k_confusion_matrix.png`

### F063 - svm_aac_32k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under AAC 32k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_aac_32k_confusion_matrix.png`

### F064 - svm_aac_64k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under AAC 64k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_aac_64k_confusion_matrix.png`

### F065 - svm_aac_128k_confusion_matrix

Mean partition-row-normalized confusion matrix for SVM under AAC 128k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/svm_aac_128k_confusion_matrix.png`

### F066 - mlp_clean_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under Clean, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_clean_confusion_matrix.png`

### F067 - mlp_identity_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under Identity, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_identity_confusion_matrix.png`

### F068 - mlp_g711_alaw_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under G.711 A-law, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_g711_alaw_confusion_matrix.png`

### F069 - mlp_g711_ulaw_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under G.711 mu-law, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_g711_ulaw_confusion_matrix.png`

### F070 - mlp_g722_64k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under G.722 64k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_g722_64k_confusion_matrix.png`

### F071 - mlp_g726_16k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under G.726 16k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_g726_16k_confusion_matrix.png`

### F072 - mlp_g726_24k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under G.726 24k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_g726_24k_confusion_matrix.png`

### F073 - mlp_g726_32k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under G.726 32k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_g726_32k_confusion_matrix.png`

### F074 - mlp_g726_40k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under G.726 40k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_g726_40k_confusion_matrix.png`

### F075 - mlp_gsm_fr_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under GSM-FR, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_gsm_fr_confusion_matrix.png`

### F076 - mlp_opus_6k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under Opus 6k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_opus_6k_confusion_matrix.png`

### F077 - mlp_opus_8k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under Opus 8k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_opus_8k_confusion_matrix.png`

### F078 - mlp_opus_12k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under Opus 12k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_opus_12k_confusion_matrix.png`

### F079 - mlp_opus_16k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under Opus 16k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_opus_16k_confusion_matrix.png`

### F080 - mlp_opus_24k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under Opus 24k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_opus_24k_confusion_matrix.png`

### F081 - mlp_opus_32k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under Opus 32k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_opus_32k_confusion_matrix.png`

### F082 - mlp_opus_64k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under Opus 64k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_opus_64k_confusion_matrix.png`

### F083 - mlp_speex_nb_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under Speex NB, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_speex_nb_confusion_matrix.png`

### F084 - mlp_codec2_1600_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under Codec2 1.6k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_codec2_1600_confusion_matrix.png`

### F085 - mlp_codec2_2400_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under Codec2 2.4k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_codec2_2400_confusion_matrix.png`

### F086 - mlp_codec2_3200_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under Codec2 3.2k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_codec2_3200_confusion_matrix.png`

### F087 - mlp_mp3_32k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under MP3 32k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_mp3_32k_confusion_matrix.png`

### F088 - mlp_mp3_64k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under MP3 64k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_mp3_64k_confusion_matrix.png`

### F089 - mlp_mp3_128k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under MP3 128k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_mp3_128k_confusion_matrix.png`

### F090 - mlp_aac_32k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under AAC 32k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_aac_32k_confusion_matrix.png`

### F091 - mlp_aac_64k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under AAC 64k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_aac_64k_confusion_matrix.png`

### F092 - mlp_aac_128k_confusion_matrix

Mean partition-row-normalized confusion matrix for MLP under AAC 128k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/mlp_aac_128k_confusion_matrix.png`

### F093 - random_forest_clean_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under Clean, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_clean_confusion_matrix.png`

### F094 - random_forest_identity_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under Identity, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_identity_confusion_matrix.png`

### F095 - random_forest_g711_alaw_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under G.711 A-law, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_g711_alaw_confusion_matrix.png`

### F096 - random_forest_g711_ulaw_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under G.711 mu-law, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_g711_ulaw_confusion_matrix.png`

### F097 - random_forest_g722_64k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under G.722 64k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_g722_64k_confusion_matrix.png`

### F098 - random_forest_g726_16k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under G.726 16k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_g726_16k_confusion_matrix.png`

### F099 - random_forest_g726_24k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under G.726 24k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_g726_24k_confusion_matrix.png`

### F100 - random_forest_g726_32k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under G.726 32k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_g726_32k_confusion_matrix.png`

### F101 - random_forest_g726_40k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under G.726 40k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_g726_40k_confusion_matrix.png`

### F102 - random_forest_gsm_fr_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under GSM-FR, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_gsm_fr_confusion_matrix.png`

### F103 - random_forest_opus_6k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under Opus 6k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_opus_6k_confusion_matrix.png`

### F104 - random_forest_opus_8k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under Opus 8k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_opus_8k_confusion_matrix.png`

### F105 - random_forest_opus_12k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under Opus 12k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_opus_12k_confusion_matrix.png`

### F106 - random_forest_opus_16k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under Opus 16k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_opus_16k_confusion_matrix.png`

### F107 - random_forest_opus_24k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under Opus 24k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_opus_24k_confusion_matrix.png`

### F108 - random_forest_opus_32k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under Opus 32k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_opus_32k_confusion_matrix.png`

### F109 - random_forest_opus_64k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under Opus 64k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_opus_64k_confusion_matrix.png`

### F110 - random_forest_speex_nb_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under Speex NB, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_speex_nb_confusion_matrix.png`

### F111 - random_forest_codec2_1600_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under Codec2 1.6k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_codec2_1600_confusion_matrix.png`

### F112 - random_forest_codec2_2400_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under Codec2 2.4k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_codec2_2400_confusion_matrix.png`

### F113 - random_forest_codec2_3200_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under Codec2 3.2k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_codec2_3200_confusion_matrix.png`

### F114 - random_forest_mp3_32k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under MP3 32k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_mp3_32k_confusion_matrix.png`

### F115 - random_forest_mp3_64k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under MP3 64k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_mp3_64k_confusion_matrix.png`

### F116 - random_forest_mp3_128k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under MP3 128k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_mp3_128k_confusion_matrix.png`

### F117 - random_forest_aac_32k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under AAC 32k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_aac_32k_confusion_matrix.png`

### F118 - random_forest_aac_64k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under AAC 64k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_aac_64k_confusion_matrix.png`

### F119 - random_forest_aac_128k_confusion_matrix

Mean partition-row-normalized confusion matrix for Random Forest under AAC 128k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/random_forest_aac_128k_confusion_matrix.png`

### F120 - knn_clean_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under Clean, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_clean_confusion_matrix.png`

### F121 - knn_identity_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under Identity, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_identity_confusion_matrix.png`

### F122 - knn_g711_alaw_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under G.711 A-law, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_g711_alaw_confusion_matrix.png`

### F123 - knn_g711_ulaw_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under G.711 mu-law, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_g711_ulaw_confusion_matrix.png`

### F124 - knn_g722_64k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under G.722 64k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_g722_64k_confusion_matrix.png`

### F125 - knn_g726_16k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under G.726 16k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_g726_16k_confusion_matrix.png`

### F126 - knn_g726_24k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under G.726 24k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_g726_24k_confusion_matrix.png`

### F127 - knn_g726_32k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under G.726 32k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_g726_32k_confusion_matrix.png`

### F128 - knn_g726_40k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under G.726 40k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_g726_40k_confusion_matrix.png`

### F129 - knn_gsm_fr_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under GSM-FR, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_gsm_fr_confusion_matrix.png`

### F130 - knn_opus_6k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under Opus 6k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_opus_6k_confusion_matrix.png`

### F131 - knn_opus_8k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under Opus 8k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_opus_8k_confusion_matrix.png`

### F132 - knn_opus_12k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under Opus 12k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_opus_12k_confusion_matrix.png`

### F133 - knn_opus_16k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under Opus 16k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_opus_16k_confusion_matrix.png`

### F134 - knn_opus_24k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under Opus 24k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_opus_24k_confusion_matrix.png`

### F135 - knn_opus_32k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under Opus 32k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_opus_32k_confusion_matrix.png`

### F136 - knn_opus_64k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under Opus 64k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_opus_64k_confusion_matrix.png`

### F137 - knn_speex_nb_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under Speex NB, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_speex_nb_confusion_matrix.png`

### F138 - knn_codec2_1600_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under Codec2 1.6k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_codec2_1600_confusion_matrix.png`

### F139 - knn_codec2_2400_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under Codec2 2.4k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_codec2_2400_confusion_matrix.png`

### F140 - knn_codec2_3200_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under Codec2 3.2k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_codec2_3200_confusion_matrix.png`

### F141 - knn_mp3_32k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under MP3 32k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_mp3_32k_confusion_matrix.png`

### F142 - knn_mp3_64k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under MP3 64k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_mp3_64k_confusion_matrix.png`

### F143 - knn_mp3_128k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under MP3 128k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_mp3_128k_confusion_matrix.png`

### F144 - knn_aac_32k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under AAC 32k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_aac_32k_confusion_matrix.png`

### F145 - knn_aac_64k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under AAC 64k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_aac_64k_confusion_matrix.png`

### F146 - knn_aac_128k_confusion_matrix

Mean partition-row-normalized confusion matrix for k-NN under AAC 128k, based on 100 frozen partitions. Rows denote true emotions and columns denote predictions.

File: `outputs/TASK 7/figures/confusion_matrices/knn_aac_128k_confusion_matrix.png`

## Emotion Level

### F147 - classification_error_shift_heatmaps

Mean changes in row-normalized confusion matrices relative to clean speech, averaged across the 25 codec conditions for each classifier. Off-diagonal increases indicate more frequent misclassification.

File: `outputs/TASK 7/figures/emotion_level/classification_error_shift_heatmaps.png`

