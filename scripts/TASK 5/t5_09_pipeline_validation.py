# The complete Task 5 classification pipeline is validated using real XLS-R features.

# 1. Required libraries are imported
import csv
import json
import tempfile
import time

from pathlib import Path

import numpy as np

from threadpoolctl import threadpool_limits

from t5_03_mismatched_data import (
    prepare_clean_partition,
    load_condition_test,
)

from t5_04_standard_scaler import (
    fit_clean_scaler,
    transform_features,
)

from t5_05_pca import (
    fit_clean_pca,
    project_features,
    select_pca_configuration,
    get_explained_variance,
)

from t5_06_classifier_factory import (
    build_classifier,
    get_classifier_grids,
)

from t5_07_mlp_early_stopping import (
    fit_mlp_with_early_stopping,
)

from t5_08_result_recorder import (
    EMOTIONS,
    ResultRecorder,
    evaluate_classifier,
    validate_result_record,
)


# 2. Integration test configurations are defined
PARTITION_ID = 0

TRAIN_PER_CLASS = 50
VAL_PER_CLASS = 15
TEST_PER_CLASS = 20

TEST_CONDITIONS = (
    "clean",
    "identity",
    "g711_ulaw",
    "opus_6k",
    "codec2_1600",
)

PCA_DIMENSIONS = (None, 16, 32, 64, 128, 256)


# 3. Approved classifier configurations are selected for testing
MODEL_CONFIGURATIONS = {
    "SVM": {
        "parameters": {
            "kernel": "linear",
            "C": 1,
            "class_weight": "balanced",
        },
        "pca_dim": 32,
    },

    "k-NN": {
        "parameters": {
            "n_neighbors": 5,
            "weights": "distance",
            "metric": "euclidean",
        },
        "pca_dim": None,
    },

    "Random Forest": {
        "parameters": {
            "n_estimators": 300,
            "max_depth": 10,
            "max_features": "sqrt",
            "min_samples_leaf": 3,
            "class_weight": "balanced_subsample",
        },
        "pca_dim": 64,
    },

    "MLP": {
        "parameters": {
            "hidden_layer_sizes": (256,),
            "alpha": 1e-4,
            "learning_rate_init": 1e-3,
        },
        "pca_dim": 16,
    },
}


# 4. A function for selecting deterministic class-balanced rows is defined
def select_balanced_positions(labels, samples_per_class):

    selected = []

    for emotion in EMOTIONS:

        positions = np.flatnonzero(
            labels == emotion
        )

        if len(positions) < samples_per_class:
            raise ValueError(
                f"Insufficient {emotion} recordings."
            )

        selected.extend(
            positions[:samples_per_class]
        )

    # The original split ordering is preserved.
    return np.sort(
        np.asarray(selected, dtype=np.int64)
    )


# 5. A function for verifying the integrated pipeline is defined
def verify_pipeline():

    print("\nTASK 5.3.9 - PIPELINE INTEGRATION VERIFICATION")
    print("=" * 65)

    checks = {}

    # 6. Frozen partition p000 is loaded
    prepared = prepare_clean_partition(PARTITION_ID)

    train_positions = select_balanced_positions(
        prepared.y_train,
        TRAIN_PER_CLASS,
    )

    val_positions = select_balanced_positions(
        prepared.y_val,
        VAL_PER_CLASS,
    )

    test_positions = select_balanced_positions(
        prepared.y_test,
        TEST_PER_CLASS,
    )

    X_train = prepared.X_train[train_positions]
    y_train = prepared.y_train[train_positions]

    X_val = prepared.X_val[val_positions]
    y_val = prepared.y_val[val_positions]

    y_test = prepared.y_test[test_positions]

    checks["Frozen partition p000 is loaded correctly"] = (
        prepared.partition_id == 0
        and prepared.seed == 1000
        and len(prepared.train_idx) == 5234
        and len(prepared.val_idx) == 732
        and len(prepared.test_idx) == 1476
    )

    checks["Balanced subsets contain all six classes"] = (
        len(y_train) == 300
        and len(y_val) == 90
        and len(y_test) == 120
        and all(
            np.sum(y_train == emotion) == TRAIN_PER_CLASS
            and np.sum(y_val == emotion) == VAL_PER_CLASS
            and np.sum(y_test == emotion) == TEST_PER_CLASS
            for emotion in EMOTIONS
        )
    )

    # 7. The original manifest row assignments are verified
    train_rows = prepared.train_idx[train_positions]
    val_rows = prepared.val_idx[val_positions]
    test_rows = prepared.test_idx[test_positions]

    checks["Sampled manifest rows remain disjoint and ordered"] = (
        len(set(train_rows) & set(val_rows)) == 0
        and len(set(train_rows) & set(test_rows)) == 0
        and len(set(val_rows) & set(test_rows)) == 0
        and np.all(np.diff(train_rows) > 0)
        and np.all(np.diff(val_rows) > 0)
        and np.all(np.diff(test_rows) > 0)
    )

    # 8. Condition-specific test features are loaded
    test_features = {}

    for condition in TEST_CONDITIONS:

        full_test_features = load_condition_test(
            prepared,
            condition,
        )

        test_features[condition] = full_test_features[
            test_positions
        ]

    checks["All five test conditions have aligned dimensions"] = (
        all(
            features.shape == (120, 2048)
            and features.dtype == np.float32
            and np.isfinite(features).all()
            for features in test_features.values()
        )
    )

    checks["Clean and identity inputs are identical"] = (
        np.array_equal(
            test_features["clean"],
            test_features["identity"],
        )
    )

    checks["All representative codecs differ from clean"] = (
        all(
            not np.array_equal(
                test_features[condition],
                test_features["clean"],
            )
            for condition in TEST_CONDITIONS[2:]
        )
    )

    # 9. Original clean feature arrays are preserved
    original_train = X_train.copy()
    original_val = X_val.copy()

    # 10. StandardScaler is fitted only on clean training data
    with threadpool_limits(limits=1):

        scaler = fit_clean_scaler(X_train)

        X_train_scaled = transform_features(
            scaler,
            X_train,
        )

        X_val_scaled = transform_features(
            scaler,
            X_val,
        )

        checks["Scaler uses only clean training samples"] = (
            scaler.n_samples_seen_ == len(X_train)
        )

        # 11. PCA is fitted only on standardized clean training data
        pca = fit_clean_pca(
            X_train_scaled
        )

        checks["PCA uses only clean training samples"] = (
            pca.n_samples_ == len(X_train)
            and pca.n_features_in_ == 2048
            and pca.n_components_ == 256
        )

        # 12. The training and validation PCA projections are prepared
        X_train_pca = project_features(
            pca,
            X_train_scaled,
        )

        X_val_pca = project_features(
            pca,
            X_val_scaled,
        )

        # 13. Every PCA configuration is checked
        pca_shapes_valid = True

        for dimension in PCA_DIMENSIONS:

            train_selected = select_pca_configuration(
                X_train_scaled,
                X_train_pca,
                dimension,
            )

            val_selected = select_pca_configuration(
                X_val_scaled,
                X_val_pca,
                dimension,
            )

            expected_dimension = (
                2048 if dimension is None else dimension
            )

            pca_shapes_valid &= (
                train_selected.shape
                == (len(y_train), expected_dimension)
                and val_selected.shape
                == (len(y_val), expected_dimension)
            )

        checks["All six PCA configurations are compatible"] = (
            pca_shapes_valid
        )

        explained_variance = get_explained_variance(pca)

        checks["All five PCA variance values are valid"] = (
            set(explained_variance) == {16, 32, 64, 128, 256}
            and all(
                0 <= value <= 1
                for value in explained_variance.values()
            )
            and list(explained_variance.values())
            == sorted(explained_variance.values())
        )

        # 14. The clean-training preprocessing parameters are preserved
        original_scaler_mean = scaler.mean_.copy()
        original_pca_components = pca.components_.copy()

        # 15. All test conditions are transformed without refitting
        scaled_tests = {}
        projected_tests = {}

        for condition, features in test_features.items():

            scaled_tests[condition] = transform_features(
                scaler,
                features,
            )

            projected_tests[condition] = project_features(
                pca,
                scaled_tests[condition],
            )

        checks["Scaled clean and identity remain identical"] = (
            np.array_equal(
                scaled_tests["clean"],
                scaled_tests["identity"],
            )
        )

        checks["Projected clean and identity remain identical"] = (
            np.array_equal(
                projected_tests["clean"],
                projected_tests["identity"],
            )
        )

        # 16. The selected configurations are checked against the grids
        approved_grids = get_classifier_grids()

        checks["Classifier configurations match approved grids"] = (
            set(MODEL_CONFIGURATIONS) == set(approved_grids)
            and all(
                specification["parameters"]
                in approved_grids[name]
                for name, specification
                in MODEL_CONFIGURATIONS.items()
            )
        )

        # 17. The four classifiers are fitted and evaluated
        trained_models = 0
        evaluation_rows = []
        matrices_valid = True
        metrics_valid = True

        identity_predictions_valid = True
        identity_metrics_valid = True
        identity_matrices_valid = True
        validation_reuse_valid = True
        mlp_training_valid = False

        with tempfile.TemporaryDirectory() as temporary_dir:

            recorder = ResultRecorder(
                Path(temporary_dir) / "results"
            )

            for classifier_name, specification in (
                MODEL_CONFIGURATIONS.items()
            ):

                parameters = specification["parameters"]
                dimension = specification["pca_dim"]

                X_train_selected = select_pca_configuration(
                    X_train_scaled,
                    X_train_pca,
                    dimension,
                )

                X_val_selected = select_pca_configuration(
                    X_val_scaled,
                    X_val_pca,
                    dimension,
                )

                model = build_classifier(
                    classifier_name,
                    parameters,
                )

                fit_start = time.perf_counter()

                if classifier_name == "MLP":

                    # A short training run verifies the existing
                    # manual early-stopping implementation.
                    training_result = fit_mlp_with_early_stopping(
                        model,
                        X_train_selected,
                        y_train,
                        X_val_selected,
                        y_val,
                        max_epochs=8,
                        patience=4,
                    )

                    model = training_result.model

                    mlp_training_valid = (
                        1 <= training_result.best_epoch
                        <= training_result.epochs_trained
                        <= 8
                        and len(training_result.history)
                        == training_result.epochs_trained
                    )

                else:
                    model.fit(
                        X_train_selected,
                        y_train,
                    )

                fit_seconds = time.perf_counter() - fit_start

                trained_models += 1

                clean_predictions = None
                clean_row = None
                clean_matrix = None
                validation_results = []

                # 18. Each fitted model is tested on five conditions
                for condition in TEST_CONDITIONS:

                    X_test_selected = select_pca_configuration(
                        scaled_tests[condition],
                        projected_tests[condition],
                        dimension,
                    )

                    predictions = model.predict(
                        X_test_selected
                    )

                    family = (
                        condition
                        if condition in ("clean", "identity")
                        else "family_b"
                    )

                    # Severity is left blank for this temporary
                    # integration test, not for production results.
                    row, matrix = evaluate_classifier(
                        model=model,
                        X_val=X_val_selected,
                        y_val=y_val,
                        X_test=X_test_selected,
                        y_test=y_test,
                        classifier=classifier_name,
                        partition=PARTITION_ID,
                        condition=condition,
                        family=family,
                        severity="",
                        pca_dim=dimension,
                        hyperparams=parameters,
                        fit_seconds=fit_seconds,
                    )

                    validate_result_record(
                        row,
                        matrix,
                    )

                    validation_results.append((
                        row["val_accuracy"],
                        row["val_macro_f1"],
                    ))

                    # 19. Clean and identity predictions are compared
                    if condition == "clean":

                        clean_predictions = predictions.copy()
                        clean_row = row
                        clean_matrix = matrix.copy()

                    elif condition == "identity":

                        identity_predictions_valid &= np.array_equal(
                            predictions,
                            clean_predictions,
                        )

                        identity_metrics_valid &= (
                            row["test_accuracy"]
                            == clean_row["test_accuracy"]
                            and row["test_macro_f1"]
                            == clean_row["test_macro_f1"]
                            and row["test_f1_per_class_json"]
                            == clean_row["test_f1_per_class_json"]
                        )

                        identity_matrices_valid &= np.array_equal(
                            matrix,
                            clean_matrix,
                        )

                    # 20. Result records and confusion matrices are saved
                    matrix_file = recorder.append(
                        row,
                        matrix,
                    )

                    matrices_valid &= (
                        matrix_file.is_file()
                        and matrix.shape == (6, 6)
                        and matrix.sum() == len(y_test)
                    )

                    metrics_valid &= (
                        0 <= row["test_accuracy"] <= 1
                        and 0 <= row["test_macro_f1"] <= 1
                        and list(
                            json.loads(
                                row["test_f1_per_class_json"]
                            )
                        ) == list(EMOTIONS)
                    )

                    evaluation_rows.append(row)

                validation_reuse_valid &= (
                    len(set(validation_results)) == 1
                )

            # 21. The result recorder is reopened and checked
            reopened = ResultRecorder(
                Path(temporary_dir) / "results"
            )

            with reopened.csv_file.open(
                "r",
                encoding="utf-8",
                newline="",
            ) as file:

                saved_rows = list(
                    csv.DictReader(file)
                )

            checks["All 20 evaluation results are recorded"] = (
                len(evaluation_rows) == 20
                and len(saved_rows) == 20
            )

            checks["Recorded result keys are unique"] = (
                len(reopened.recorded_keys) == 20
            )

            checks["All confusion matrices are valid"] = (
                matrices_valid
            )

            checks["All recorded evaluation metrics are valid"] = (
                metrics_valid
            )

        # 22. Classifier integration results are verified
        checks["All four classifiers train successfully"] = (
            trained_models == 4
        )

        checks["MLP manual early stopping integrates correctly"] = (
            mlp_training_valid
        )

        checks["Clean and identity predictions match exactly"] = (
            identity_predictions_valid
        )

        checks["Clean and identity evaluation metrics match"] = (
            identity_metrics_valid
        )

        checks["Clean and identity confusion matrices match"] = (
            identity_matrices_valid
        )

        checks["Clean validation scores are reused consistently"] = (
            validation_reuse_valid
        )

        # 23. Fitted preprocessing parameters are checked
        checks["Preprocessing remains unchanged during evaluation"] = (
            np.array_equal(
                scaler.mean_,
                original_scaler_mean,
            )
            and np.array_equal(
                pca.components_,
                original_pca_components,
            )
        )

        checks["Original clean input arrays remain unchanged"] = (
            np.array_equal(
                X_train,
                original_train,
            )
            and np.array_equal(
                X_val,
                original_val,
            )
        )

    # 24. Integration verification results are reported
    print("Partition: p000")
    print("Training samples:", len(y_train))
    print("Validation samples:", len(y_val))
    print("Test samples:", len(y_test))
    print("Original feature dimensions: 2048")
    print("Fitted PCA components:", pca.n_components_)

    print()
    print("INTEGRATION TEST")
    print("-" * 65)

    print("Classifiers trained:", trained_models)
    print("Conditions evaluated:", len(TEST_CONDITIONS))
    print("Evaluation records:", len(evaluation_rows))
    print("Experiment results saved permanently: No")

    # 25. Individual verification checks are reported
    print()
    print("VALIDATION RESULTS")
    print("-" * 65)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status:<6} {name}")

    print("-" * 65)

    print(
        f"Checks passed: {sum(checks.values())}/{len(checks)}"
    )

    # 26. The verification outcome is determined
    if all(checks.values()):
        print("\nTASK 5.3.9 VERIFICATION: PASSED")

    else:
        print("\nTASK 5.3.9 VERIFICATION: FAILED")
        raise SystemExit(1)


# 27. The complete pipeline verification is executed
if __name__ == "__main__":
    verify_pipeline()
