# Saved pilot evaluations are reproduced without retraining or modifying artifacts.

# 1. Required libraries are imported
import hashlib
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
    MODEL_DIR,
    OUTPUT_DIR,
    PREPROCESSING_FILE,
    SUMMARY_FILE,
)

from p5_03_clean_baseline import (
    load_training_summary,
    load_recorded_results,
    verify_existing_result,
)

from p5_04_identity_control import (
    get_partition_signature,
    get_matrix_path,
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


# 4. Expected pilot settings and conditions are defined
PILOT_PARTITION = 5
PILOT_SEED = 1005

EXPECTED_TRAIN = 5235
EXPECTED_VAL = 731
EXPECTED_TEST = 1476

EXPECTED_DIMENSIONS = 2048
EXPECTED_CLASSIFIERS = 4
EXPECTED_CONDITIONS = 5
EXPECTED_EVALUATIONS = 20

CONDITIONS = (
    "clean",
    "identity",
    "g711_ulaw",
    "opus_6k",
    "codec2_1600",
)

RESULT_DIR = OUTPUT_DIR / "evaluations"


# 5. A function for calculating artifact checksums is defined
def calculate_file_hash(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


# 6. A function for collecting expected pilot artifacts is defined
def get_expected_artifacts(recorder):

    files = [
        PREPROCESSING_FILE,
        SUMMARY_FILE,
        recorder.csv_file,
    ]

    for classifier, configuration in PILOT_CONFIGURATIONS.items():

        files.append(
            MODEL_DIR / configuration["filename"]
        )

        for condition in CONDITIONS:

            files.append(
                get_matrix_path(
                    recorder,
                    classifier,
                    condition,
                )
            )

    return files


# 7. A function for verifying pilot reproducibility is defined
def verify_pilot_reproducibility():

    print("\nTASK 5.4.6 - PILOT REPRODUCIBILITY VERIFICATION")
    print("=" * 65)

    checks = {}

    # 8. The original frozen pilot partition is prepared
    prepared = prepare_clean_partition(
        PILOT_PARTITION
    )

    checks["Correct frozen pilot partition is loaded"] = (
        prepared.partition_id == PILOT_PARTITION
        and prepared.seed == PILOT_SEED
    )

    checks["Complete pilot splits are preserved"] = (
        len(prepared.y_train) == EXPECTED_TRAIN
        and len(prepared.y_val) == EXPECTED_VAL
        and len(prepared.y_test) == EXPECTED_TEST
    )

    partition_signature = get_partition_signature(
        prepared
    )

    # 9. Previously saved preprocessing is loaded
    if not PREPROCESSING_FILE.is_file():
        raise FileNotFoundError(
            "Pilot preprocessing artifact is missing."
        )

    preprocessing = joblib.load(
        PREPROCESSING_FILE
    )

    scaler = preprocessing["scaler"]
    pca = preprocessing["pca"]

    checks["Preprocessing matches frozen partition p005"] = (
        preprocessing["partition"] == PILOT_PARTITION
        and preprocessing["seed"] == PILOT_SEED
        and preprocessing["signature"] == partition_signature
    )

    checks["Scaler and PCA use only clean training samples"] = (
        scaler.n_samples_seen_ == EXPECTED_TRAIN
        and scaler.n_features_in_ == EXPECTED_DIMENSIONS
        and pca.n_samples_ == EXPECTED_TRAIN
        and pca.n_features_in_ == EXPECTED_DIMENSIONS
        and pca.n_components_ == 256
    )

    if not all(checks.values()):
        raise RuntimeError(
            "Frozen partition or preprocessing verification failed."
        )

    # 10. Previously recorded pilot evaluations are loaded
    recorder = ResultRecorder(
        RESULT_DIR
    )

    recorded_results = load_recorded_results(
        recorder
    )

    training_summary = load_training_summary()

    expected_keys = {
        (
            classifier,
            PILOT_PARTITION,
            condition,
        )
        for classifier in PILOT_CONFIGURATIONS
        for condition in CONDITIONS
    }

    checks["All 20 expected evaluation records are available"] = (
        expected_keys.issubset(recorded_results)
    )

    checks["No duplicate or unexpected result keys exist"] = (
        recorder.recorded_keys == expected_keys
        and len(recorded_results) == EXPECTED_EVALUATIONS
    )

    # 11. All expected model and evaluation files are identified
    artifact_paths = get_expected_artifacts(
        recorder
    )

    checks["All expected pilot artifact files exist"] = (
        len(artifact_paths) == 27
        and all(path.is_file() for path in artifact_paths)
    )

    saved_matrix_paths = list(
        recorder.confusion_dir.rglob("*.npy")
    )

    checks["Exactly 20 confusion matrix files exist"] = (
        len(saved_matrix_paths) == EXPECTED_EVALUATIONS
    )

    if not all(checks.values()):
        raise RuntimeError(
            "Saved pilot result artifacts are incomplete."
        )

    # 12. File hashes are recorded before verification
    original_hashes = {
        str(path): calculate_file_hash(path)
        for path in artifact_paths
    }

    # 13. All five test conditions are loaded
    test_features = {}

    for condition in CONDITIONS:

        test_features[condition] = load_condition_test(
            prepared,
            condition,
        )

    checks["All five condition feature arrays are valid"] = all(
        features.shape == (
            EXPECTED_TEST,
            EXPECTED_DIMENSIONS,
        )
        and features.dtype == np.float32
        and np.isfinite(features).all()
        for features in test_features.values()
    )

    checks["Clean and identity features match exactly"] = (
        np.array_equal(
            test_features["clean"],
            test_features["identity"],
        )
    )

    # 14. Clean validation and test conditions are transformed
    scaled_tests = {}
    projected_tests = {}

    with threadpool_limits(limits=1):

        X_val_scaled = scaler.transform(
            prepared.X_val
        )

        X_val_pca = project_features(
            pca,
            X_val_scaled,
        )

        for condition, features in test_features.items():

            scaled_tests[condition] = scaler.transform(
                features
            )

            projected_tests[condition] = project_features(
                pca,
                scaled_tests[condition],
            )

    checks["Clean and identity scaled features match"] = (
        np.array_equal(
            scaled_tests["clean"],
            scaled_tests["identity"],
        )
    )

    checks["Clean and identity PCA projections match"] = (
        np.array_equal(
            projected_tests["clean"],
            projected_tests["identity"],
        )
    )

    # 15. Classifier verification flags are initialized
    artifacts_valid = True
    class_order_valid = True
    validation_valid = True
    parameters_valid = True

    repeat_predictions_valid = True
    identity_predictions_valid = True
    records_valid = True
    matrices_valid = True
    control_metrics_valid = True

    reproduced_evaluations = 0

    # 16. The four saved classifiers are loaded without retraining
    with threadpool_limits(limits=1):

        for classifier, configuration in (
            PILOT_CONFIGURATIONS.items()
        ):

            model_file = (
                MODEL_DIR / configuration["filename"]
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

            class_order_valid &= np.array_equal(
                np.asarray(model.classes_),
                np.asarray(EMOTIONS),
            )

            # 17. Clean validation results are reproduced
            X_val_selected = select_pca_configuration(
                X_val_scaled,
                X_val_pca,
                pca_dim,
            )

            validation_predictions = model.predict(
                X_val_selected
            )

            from t5_08_result_recorder import calculate_metrics

            validation_metrics = calculate_metrics(
                prepared.y_val,
                validation_predictions,
            )

            summary = training_summary[classifier]

            validation_valid &= (
                np.isclose(
                    validation_metrics["accuracy"],
                    float(summary["val_accuracy"]),
                    rtol=0,
                    atol=1e-12,
                )
                and np.isclose(
                    validation_metrics["macro_f1"],
                    float(summary["val_macro_f1"]),
                    rtol=0,
                    atol=1e-12,
                )
            )

            parameters_valid &= (
                json.loads(summary["hyperparams_json"])
                == json.loads(json.dumps(parameters, sort_keys=True))
                and int(summary["pca_dim"]) == pca_dim
            )

            clean_predictions = None
            clean_metrics = None
            clean_matrix = None

            # 18. Each saved condition evaluation is reproduced
            for condition in CONDITIONS:

                X_test_selected = select_pca_configuration(
                    scaled_tests[condition],
                    projected_tests[condition],
                    pca_dim,
                )

                # Predictions are repeated to verify determinism.
                predictions_first = model.predict(
                    X_test_selected
                )

                predictions_second = model.predict(
                    X_test_selected
                )

                repeat_predictions_valid &= np.array_equal(
                    predictions_first,
                    predictions_second,
                )

                family = (
                    condition
                    if condition in ("clean", "identity")
                    else "family_b"
                )

                row, matrix = evaluate_classifier(
                    model=model,
                    X_val=X_val_selected,
                    y_val=prepared.y_val,
                    X_test=X_test_selected,
                    y_test=prepared.y_test,
                    classifier=classifier,
                    partition=PILOT_PARTITION,
                    condition=condition,
                    family=family,
                    severity="",
                    pca_dim=pca_dim,
                    hyperparams=parameters,
                    fit_seconds=artifact["fit_seconds"],
                )

                validate_result_record(
                    row,
                    matrix,
                )

                # 19. The recalculated evaluation is compared with disk
                key = (
                    classifier,
                    PILOT_PARTITION,
                    condition,
                )

                matrix_file = get_matrix_path(
                    recorder,
                    classifier,
                    condition,
                )

                verify_existing_result(
                    recorded_results[key],
                    row,
                    matrix,
                    matrix_file,
                )

                records_valid &= (
                    key in recorded_results
                )

                matrices_valid &= (
                    matrix.shape == (6, 6)
                    and matrix.dtype == np.int32
                    and matrix.sum() == EXPECTED_TEST
                    and np.array_equal(
                        matrix.sum(axis=1),
                        np.asarray([
                            np.sum(
                                prepared.y_test == emotion
                            )
                            for emotion in EMOTIONS
                        ]),
                    )
                )

                # 20. Clean and identity equivalence is checked again
                if condition == "clean":

                    clean_predictions = predictions_first.copy()
                    clean_metrics = row.copy()
                    clean_matrix = matrix.copy()

                elif condition == "identity":

                    identity_predictions_valid &= np.array_equal(
                        clean_predictions,
                        predictions_first,
                    )

                    control_metrics_valid &= (
                        clean_metrics["test_accuracy"]
                        == row["test_accuracy"]
                        and clean_metrics["test_macro_f1"]
                        == row["test_macro_f1"]
                        and clean_metrics["test_f1_per_class_json"]
                        == row["test_f1_per_class_json"]
                        and np.array_equal(
                            clean_matrix,
                            matrix,
                        )
                    )

                reproduced_evaluations += 1

    # 21. Reproducibility checks are collected
    checks["All saved model artifacts match pilot settings"] = (
        artifacts_valid
    )

    checks["All classifiers preserve fixed emotion ordering"] = (
        class_order_valid
    )

    checks["Clean validation scores reproduce exactly"] = (
        validation_valid
    )

    checks["Pilot hyperparameters are unchanged"] = (
        parameters_valid
    )

    checks["Repeated predictions are identical"] = (
        repeat_predictions_valid
    )

    checks["Clean and identity predictions remain identical"] = (
        identity_predictions_valid
    )

    checks["Clean and identity metrics remain identical"] = (
        control_metrics_valid
    )

    checks["All 20 stored evaluation records reproduce"] = (
        records_valid
        and reproduced_evaluations == EXPECTED_EVALUATIONS
    )

    checks["All 20 confusion matrices reproduce correctly"] = (
        matrices_valid
    )

    # 22. File hashes are compared after verification
    checks["All saved artifacts remain unchanged"] = all(
        calculate_file_hash(path)
        == original_hashes[str(path)]
        for path in artifact_paths
    )

    # 23. Reproducibility results are reported
    print("Partition: p005")
    print("Classifiers:", EXPECTED_CLASSIFIERS)
    print("Conditions:", EXPECTED_CONDITIONS)
    print("Evaluations reproduced:", reproduced_evaluations)
    print("Models retrained: 0")
    print("Saved artifacts modified: 0")

    print()
    print("VALIDATION RESULTS")
    print("-" * 65)

    # 24. Individual verification checks are reported
    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status:<6} {name}")

    print("-" * 65)

    print(
        f"Checks passed: {sum(checks.values())}/{len(checks)}"
    )

    # 25. The verification outcome is determined
    if all(checks.values()):

        print("\nTASK 5.4.6 VERIFICATION: PASSED")

    else:

        print("\nTASK 5.4.6 VERIFICATION: FAILED")
        raise SystemExit(1)


# 26. The pilot reproducibility verification is executed
if __name__ == "__main__":
    verify_pilot_reproducibility()
