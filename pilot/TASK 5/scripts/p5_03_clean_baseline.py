# Saved pilot classifiers are evaluated on the complete clean test split.

# 1. Required libraries are imported
import csv
import json
import sys

from pathlib import Path

import joblib
import numpy as np

from threadpoolctl import threadpool_limits


# 2. Project paths are defined
PROJECT_ROOT = Path(__file__).resolve().parents[3]

TASK5_SCRIPTS = PROJECT_ROOT / "scripts/TASK 5"

sys.path.insert(0, str(TASK5_SCRIPTS))


# 3. Existing pilot and classification functions are imported
from p5_02_pilot_training import (
    PILOT_CONFIGURATIONS,
    OUTPUT_DIR,
    MODEL_DIR,
    PREPROCESSING_FILE,
    SUMMARY_FILE,
)

from t5_03_mismatched_data import (
    prepare_clean_partition,
    load_condition_test,
)

from t5_05_pca import (
    project_features,
    select_pca_configuration,
)

from t5_08_result_recorder import (
    EMOTIONS,
    ResultRecorder,
    evaluate_classifier,
    validate_result_record,
)


# 4. Expected clean-baseline properties are defined
PILOT_PARTITION = 5
PILOT_SEED = 1005

EXPECTED_TRAIN = 5235
EXPECTED_VAL = 731
EXPECTED_TEST = 1476

EXPECTED_DIMENSIONS = 2048
EXPECTED_CLASSIFIERS = 4

RESULT_DIR = OUTPUT_DIR / "evaluations"


# 5. A function for loading existing pilot training records is defined
def load_training_summary():

    if not SUMMARY_FILE.is_file():
        raise FileNotFoundError(
            "Pilot training summary is missing. Run Task 5.4.2 first."
        )

    with SUMMARY_FILE.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:

        rows = list(csv.DictReader(file))

    names = [row["classifier"] for row in rows]

    if (
        len(rows) != EXPECTED_CLASSIFIERS
        or len(set(names)) != EXPECTED_CLASSIFIERS
        or set(names) != set(PILOT_CONFIGURATIONS)
    ):
        raise ValueError(
            "Pilot training summary is incomplete or inconsistent."
        )

    return {
        row["classifier"]: row
        for row in rows
    }


# 6. A function for loading previously recorded evaluations is defined
def load_recorded_results(recorder):

    if not recorder.csv_file.is_file():
        return {}

    with recorder.csv_file.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:

        rows = list(csv.DictReader(file))

    return {
        (
            row["classifier"],
            int(row["partition"]),
            row["condition"],
        ): row
        for row in rows
    }


# 7. A function for comparing an existing result with a new evaluation is defined
def verify_existing_result(saved, current, matrix, matrix_file):

    if saved is None or not matrix_file.is_file():
        raise ValueError(
            "A completed evaluation has missing result artifacts."
        )

    text_columns = (
        "arm",
        "condition",
        "family",
        "severity",
        "extractor",
        "classifier",
        "pca_dim",
        "hyperparams_json",
        "partition",
        "test_f1_per_class_json",
    )

    for column in text_columns:

        if str(saved[column]) != str(current[column]):
            raise ValueError(
                f"Existing baseline mismatch in {column}."
            )

    metric_columns = (
        "val_accuracy",
        "val_macro_f1",
        "test_accuracy",
        "test_macro_f1",
        "fit_seconds",
    )

    for column in metric_columns:

        if not np.isclose(
            float(saved[column]),
            float(current[column]),
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError(
                f"Existing baseline metric mismatch in {column}."
            )

    saved_matrix = np.load(
        matrix_file,
        allow_pickle=False,
    )

    if not np.array_equal(saved_matrix, matrix):
        raise ValueError(
            "Existing baseline confusion matrix does not match."
        )


# 8. A function for evaluating the clean pilot baseline is defined
def verify_clean_baseline():

    print("\nTASK 5.4.3 - CLEAN BASELINE VERIFICATION")
    print("=" * 65)

    checks = {}

    # 9. The original clean pilot partition is prepared
    prepared = prepare_clean_partition(
        PILOT_PARTITION
    )

    checks["Correct frozen pilot partition is loaded"] = (
        prepared.partition_id == PILOT_PARTITION
        and prepared.seed == PILOT_SEED
    )

    checks["Complete pilot splits are available"] = (
        len(prepared.y_train) == EXPECTED_TRAIN
        and len(prepared.y_val) == EXPECTED_VAL
        and len(prepared.y_test) == EXPECTED_TEST
    )

    checks["All six emotions are present in testing"] = (
        set(prepared.y_test.tolist()) == set(EMOTIONS)
    )

    # 10. The previously fitted preprocessing artifact is loaded
    if not PREPROCESSING_FILE.is_file():
        raise FileNotFoundError(
            "Pilot preprocessing is missing. Run Task 5.4.2 first."
        )

    preprocessing = joblib.load(
        PREPROCESSING_FILE
    )

    scaler = preprocessing["scaler"]
    pca = preprocessing["pca"]

    partition_signature = preprocessing["signature"]

    checks["Cached preprocessing matches pilot p005"] = (
        preprocessing["partition"] == PILOT_PARTITION
        and preprocessing["seed"] == PILOT_SEED
        and isinstance(partition_signature, str)
        and len(partition_signature) == 64
    )

    checks["Scaler was fitted on clean training only"] = (
        scaler.n_samples_seen_ == EXPECTED_TRAIN
        and scaler.n_features_in_ == EXPECTED_DIMENSIONS
    )

    checks["PCA was fitted on clean training only"] = (
        pca.n_samples_ == EXPECTED_TRAIN
        and pca.n_features_in_ == EXPECTED_DIMENSIONS
        and pca.n_components_ == 256
    )

    # 11. The original preprocessing parameters are preserved
    scaler_mean_before = scaler.mean_.copy()
    scaler_variance_before = scaler.var_.copy()

    pca_mean_before = pca.mean_.copy()
    pca_components_before = pca.components_.copy()

    # 12. All clean test recordings are loaded
    X_clean_test = load_condition_test(
        prepared,
        "clean",
    )

    checks["Complete clean test features are available"] = (
        X_clean_test.shape
        == (EXPECTED_TEST, EXPECTED_DIMENSIONS)
        and X_clean_test.dtype == np.float32
        and np.isfinite(X_clean_test).all()
    )

    # 13. Clean validation and test data are transformed without refitting
    with threadpool_limits(limits=1):

        X_val_scaled = scaler.transform(
            prepared.X_val
        )

        X_test_scaled = scaler.transform(
            X_clean_test
        )

        X_val_pca = project_features(
            pca,
            X_val_scaled,
        )

        X_test_pca = project_features(
            pca,
            X_test_scaled,
        )

    checks["Clean test preprocessing is numerically valid"] = (
        X_test_pca.shape == (EXPECTED_TEST, 256)
        and np.isfinite(X_test_pca).all()
    )

    # 14. The original pilot training summary is loaded
    training_summary = load_training_summary()

    checks["All four training summary records are available"] = (
        len(training_summary) == EXPECTED_CLASSIFIERS
    )

    # 15. The pilot result recorder is initialized
    recorder = ResultRecorder(
        RESULT_DIR
    )

    existing_results = load_recorded_results(
        recorder
    )

    results = []

    artifacts_valid = True
    classes_valid = True
    validation_valid = True
    metrics_valid = True
    matrices_valid = True
    persistence_valid = True

    # 16. The four saved classifiers are evaluated on clean testing
    for classifier_name, configuration in PILOT_CONFIGURATIONS.items():

        model_file = (
            MODEL_DIR / configuration["filename"]
        )

        if not model_file.is_file():
            raise FileNotFoundError(
                f"Missing pilot model: {model_file}"
            )

        artifact = joblib.load(
            model_file
        )

        parameters = configuration["parameters"]
        pca_dim = configuration["pca_dim"]

        artifacts_valid &= (
            artifact["partition"] == PILOT_PARTITION
            and artifact["seed"] == PILOT_SEED
            and artifact["signature"] == partition_signature
            and artifact["parameters"] == parameters
            and artifact["pca_dim"] == pca_dim
        )

        model = artifact["model"]

        classes_valid &= np.array_equal(
            np.asarray(model.classes_),
            np.asarray(EMOTIONS),
        )

        # 17. The appropriate saved PCA configuration is selected
        X_val_selected = select_pca_configuration(
            X_val_scaled,
            X_val_pca,
            pca_dim,
        )

        X_test_selected = select_pca_configuration(
            X_test_scaled,
            X_test_pca,
            pca_dim,
        )

        if X_test_selected.shape != (
            EXPECTED_TEST,
            pca_dim,
        ):
            raise ValueError(
                f"Incorrect clean test shape for {classifier_name}."
            )

        # 18. Validation and clean test metrics are calculated
        with threadpool_limits(limits=1):

            row, matrix = evaluate_classifier(
                model=model,
                X_val=X_val_selected,
                y_val=prepared.y_val,
                X_test=X_test_selected,
                y_test=prepared.y_test,
                classifier=classifier_name,
                partition=PILOT_PARTITION,
                condition="clean",
                family="clean",
                severity="",
                pca_dim=pca_dim,
                hyperparams=parameters,
                fit_seconds=artifact["fit_seconds"],
            )

        validate_result_record(
            row,
            matrix,
        )

        # 19. Validation results are compared with the training summary
        summary = training_summary[classifier_name]

        validation_valid &= (
            np.isclose(
                row["val_accuracy"],
                float(summary["val_accuracy"]),
                rtol=0,
                atol=1e-12,
            )
            and np.isclose(
                row["val_macro_f1"],
                float(summary["val_macro_f1"]),
                rtol=0,
                atol=1e-12,
            )
            and int(summary["pca_dim"]) == pca_dim
            and json.loads(summary["hyperparams_json"])
            == json.loads(row["hyperparams_json"])
        )

        metrics_valid &= (
            np.isfinite(row["test_accuracy"])
            and np.isfinite(row["test_macro_f1"])
            and 0 <= row["test_accuracy"] <= 1
            and 0 <= row["test_macro_f1"] <= 1
        )

        matrices_valid &= (
            matrix.shape == (6, 6)
            and matrix.dtype == np.int32
            and matrix.sum() == EXPECTED_TEST
            and np.array_equal(
                matrix.sum(axis=1),
                np.asarray([
                    np.sum(prepared.y_test == emotion)
                    for emotion in EMOTIONS
                ]),
            )
        )

        # 20. The clean baseline is saved or verified if already present
        key = (
            classifier_name,
            PILOT_PARTITION,
            "clean",
        )

        matrix_file = (
            recorder.confusion_dir
            / {
                "SVM": "svm",
                "k-NN": "knn",
                "Random Forest": "random_forest",
                "MLP": "mlp",
            }[classifier_name]
            / f"p{PILOT_PARTITION:03d}"
            / "clean.npy"
        )

        if key in recorder.recorded_keys:

            verify_existing_result(
                existing_results.get(key),
                row,
                matrix,
                matrix_file,
            )

            print(f"{classifier_name}: Existing clean baseline verified")

        else:

            matrix_file = recorder.append(
                row,
                matrix,
            )

            print(f"{classifier_name}: Clean baseline recorded")

        persistence_valid &= (
            matrix_file.is_file()
            and np.array_equal(
                np.load(
                    matrix_file,
                    allow_pickle=False,
                ),
                matrix,
            )
        )

        results.append(row)

    # 21. The persisted clean baseline is checked for completeness
    reopened = ResultRecorder(
        RESULT_DIR
    )

    saved_results = load_recorded_results(
        reopened
    )

    clean_keys = [
        key
        for key in saved_results
        if key[1] == PILOT_PARTITION
        and key[2] == "clean"
    ]

    checks["All saved model artifacts match the pilot"] = (
        artifacts_valid
    )

    checks["All fitted classifiers have six emotion classes"] = (
        classes_valid
    )

    checks["Validation metrics reproduce training results"] = (
        validation_valid
    )

    checks["All four clean test metrics are valid"] = (
        metrics_valid
        and len(results) == EXPECTED_CLASSIFIERS
    )

    checks["All four confusion matrices are valid"] = (
        matrices_valid
    )

    checks["All four baseline result files are valid"] = (
        persistence_valid
    )

    checks["Exactly four clean baseline records are available"] = (
        len(clean_keys) == EXPECTED_CLASSIFIERS
        and len(set(clean_keys)) == EXPECTED_CLASSIFIERS
    )

    # 22. Fitted preprocessing parameters are checked for changes
    checks["Scaler parameters remain unchanged"] = (
        np.array_equal(
            scaler.mean_,
            scaler_mean_before,
        )
        and np.array_equal(
            scaler.var_,
            scaler_variance_before,
        )
    )

    checks["PCA parameters remain unchanged"] = (
        np.array_equal(
            pca.mean_,
            pca_mean_before,
        )
        and np.array_equal(
            pca.components_,
            pca_components_before,
        )
    )

    # 23. Clean baseline results are reported
    print()
    print("CLEAN TEST BASELINE - PARTITION p005")
    print("-" * 65)

    print(f"Test recordings: {EXPECTED_TEST}")
    print(f"Classifiers evaluated: {len(results)}")
    print("Models retrained: 0")

    print()
    print(
        f"{'Classifier':<18}"
        f"{'PCA':>6}"
        f"{'Accuracy':>12}"
        f"{'Macro-F1':>12}"
    )

    for row in results:

        print(
            f"{row['classifier']:<18}"
            f"{row['pca_dim']:>6}"
            f"{row['test_accuracy']:>12.4f}"
            f"{row['test_macro_f1']:>12.4f}"
        )

    # 24. Individual verification checks are reported
    print()
    print("VALIDATION RESULTS")
    print("-" * 65)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL':<6} {name}")

    print("-" * 65)
    print(f"Checks passed: {sum(checks.values())}/{len(checks)}")

    # 25. The verification outcome is determined
    if all(checks.values()):
        print("\nTASK 5.4.3 VERIFICATION: PASSED")

    else:
        print("\nTASK 5.4.3 VERIFICATION: FAILED")
        raise SystemExit(1)


# 26. The clean baseline verification is executed
if __name__ == "__main__":
    verify_clean_baseline()
