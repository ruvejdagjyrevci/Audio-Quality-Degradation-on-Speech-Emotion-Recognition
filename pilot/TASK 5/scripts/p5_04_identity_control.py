# Clean and identity predictions are compared using the saved pilot classifiers.

# 1. Required libraries are imported
import hashlib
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
)

from p5_03_clean_baseline import (
    load_recorded_results,
    verify_existing_result,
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
    CLASSIFIER_FILENAMES,
    EMOTIONS,
    ResultRecorder,
    evaluate_classifier,
    validate_result_record,
)


# 4. Expected pilot and evaluation properties are defined
PILOT_PARTITION = 5
PILOT_SEED = 1005

EXPECTED_TRAIN = 5235
EXPECTED_VAL = 731
EXPECTED_TEST = 1476

EXPECTED_DIMENSIONS = 2048
EXPECTED_CLASSIFIERS = 4

RESULT_DIR = OUTPUT_DIR / "evaluations"


# 5. A function for reconstructing the frozen partition signature is defined
def get_partition_signature(prepared):

    signature_builder = hashlib.sha256()

    for values in (
        prepared.train_idx,
        prepared.val_idx,
        prepared.y_train,
        prepared.y_val,
    ):
        signature_builder.update(
            np.asarray(values).tobytes()
        )

    return signature_builder.hexdigest()


# 6. A function for locating a saved confusion matrix is defined
def get_matrix_path(recorder, classifier, condition):

    return (
        recorder.confusion_dir
        / CLASSIFIER_FILENAMES[classifier]
        / f"p{PILOT_PARTITION:03d}"
        / f"{condition}.npy"
    )


# 7. A function for verifying identity control equivalence is defined
def verify_identity_control():

    print("\nTASK 5.4.4 - IDENTITY CONTROL VERIFICATION")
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

    # 9. Previously fitted preprocessing is loaded and verified
    if not PREPROCESSING_FILE.is_file():
        raise FileNotFoundError(
            "Pilot preprocessing is missing. Run Task 5.4.2 first."
        )

    preprocessing = joblib.load(
        PREPROCESSING_FILE
    )

    scaler = preprocessing["scaler"]
    pca = preprocessing["pca"]

    checks["Cached preprocessing matches frozen partition"] = (
        preprocessing["partition"] == PILOT_PARTITION
        and preprocessing["seed"] == PILOT_SEED
        and preprocessing["signature"] == partition_signature
    )

    checks["Scaler and PCA were fitted on clean training only"] = (
        scaler.n_samples_seen_ == EXPECTED_TRAIN
        and scaler.n_features_in_ == EXPECTED_DIMENSIONS
        and pca.n_samples_ == EXPECTED_TRAIN
        and pca.n_features_in_ == EXPECTED_DIMENSIONS
        and pca.n_components_ == 256
    )

    if not all(checks.values()):
        raise RuntimeError(
            "Frozen pilot or preprocessing validation failed."
        )

    # 10. Existing preprocessing parameters are preserved
    scaler_mean_before = scaler.mean_.copy()
    scaler_variance_before = scaler.var_.copy()

    pca_mean_before = pca.mean_.copy()
    pca_components_before = pca.components_.copy()

    # 11. Complete clean and identity test features are loaded
    X_clean = load_condition_test(
        prepared,
        "clean",
    )

    X_identity = load_condition_test(
        prepared,
        "identity",
    )

    checks["Complete test feature arrays are valid"] = (
        X_clean.shape == (
            EXPECTED_TEST,
            EXPECTED_DIMENSIONS,
        )
        and X_identity.shape == X_clean.shape
        and X_clean.dtype == np.float32
        and X_identity.dtype == np.float32
        and np.isfinite(X_clean).all()
        and np.isfinite(X_identity).all()
    )

    checks["Clean and identity features match exactly"] = (
        np.array_equal(
            X_clean,
            X_identity,
        )
    )

    if not all(checks.values()):
        raise RuntimeError(
            "Clean and identity feature validation failed."
        )

    # 12. Validation and both test conditions are transformed
    with threadpool_limits(limits=1):

        X_val_scaled = scaler.transform(
            prepared.X_val
        )

        X_clean_scaled = scaler.transform(
            X_clean
        )

        X_identity_scaled = scaler.transform(
            X_identity
        )

        X_val_pca = project_features(
            pca,
            X_val_scaled,
        )

        X_clean_pca = project_features(
            pca,
            X_clean_scaled,
        )

        X_identity_pca = project_features(
            pca,
            X_identity_scaled,
        )

    checks["Scaled clean and identity features match"] = (
        np.array_equal(
            X_clean_scaled,
            X_identity_scaled,
        )
    )

    checks["PCA clean and identity features match"] = (
        np.array_equal(
            X_clean_pca,
            X_identity_pca,
        )
    )

    # 13. Existing pilot results are loaded
    recorder = ResultRecorder(
        RESULT_DIR
    )

    existing_results = load_recorded_results(
        recorder
    )

    clean_keys = {
        (
            classifier,
            PILOT_PARTITION,
            "clean",
        )
        for classifier in PILOT_CONFIGURATIONS
    }

    checks["All four clean baselines already exist"] = (
        clean_keys.issubset(recorder.recorded_keys)
    )

    if not all(checks.values()):
        raise RuntimeError(
            "Complete clean baselines are required before identity testing."
        )

    # 14. Classifier evaluation checks are initialized
    artifacts_valid = True
    class_order_valid = True
    clean_baselines_valid = True

    predictions_equal = True
    accuracy_equal = True
    macro_f1_equal = True
    per_class_equal = True
    matrices_equal = True
    validation_equal = True

    persistence_valid = True

    comparisons = []

    # 15. Every saved pilot classifier is evaluated without retraining
    with threadpool_limits(limits=1):

        for classifier_name, configuration in (
            PILOT_CONFIGURATIONS.items()
        ):

            model_file = (
                MODEL_DIR / configuration["filename"]
            )

            if not model_file.is_file():
                raise FileNotFoundError(
                    f"Missing fitted model: {model_file}"
                )

            artifact = joblib.load(
                model_file
            )

            parameters = configuration["parameters"]
            pca_dim = configuration["pca_dim"]

            artifact_matches = (
                artifact["partition"] == PILOT_PARTITION
                and artifact["seed"] == PILOT_SEED
                and artifact["signature"] == partition_signature
                and artifact["parameters"] == parameters
                and artifact["pca_dim"] == pca_dim
            )

            artifacts_valid &= artifact_matches

            if not artifact_matches:
                raise ValueError(
                    f"Incorrect saved artifact: {classifier_name}"
                )

            model = artifact["model"]

            class_order_valid &= np.array_equal(
                np.asarray(model.classes_),
                np.asarray(EMOTIONS),
            )

            # 16. The classifier's original PCA dimensions are selected
            X_val_selected = select_pca_configuration(
                X_val_scaled,
                X_val_pca,
                pca_dim,
            )

            X_clean_selected = select_pca_configuration(
                X_clean_scaled,
                X_clean_pca,
                pca_dim,
            )

            X_identity_selected = select_pca_configuration(
                X_identity_scaled,
                X_identity_pca,
                pca_dim,
            )

            # 17. Individual clean and identity predictions are compared
            clean_predictions = model.predict(
                X_clean_selected
            )

            identity_predictions = model.predict(
                X_identity_selected
            )

            mismatches = int(
                np.count_nonzero(
                    clean_predictions != identity_predictions
                )
            )

            predictions_equal &= (
                mismatches == 0
            )

            if mismatches != 0:
                raise ValueError(
                    f"{classifier_name}: {mismatches} identity "
                    "prediction mismatches detected."
                )

            # 18. The existing clean baseline is recalculated
            clean_row, clean_matrix = evaluate_classifier(
                model=model,
                X_val=X_val_selected,
                y_val=prepared.y_val,
                X_test=X_clean_selected,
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
                clean_row,
                clean_matrix,
            )

            clean_key = (
                classifier_name,
                PILOT_PARTITION,
                "clean",
            )

            clean_matrix_file = get_matrix_path(
                recorder,
                classifier_name,
                "clean",
            )

            verify_existing_result(
                existing_results.get(clean_key),
                clean_row,
                clean_matrix,
                clean_matrix_file,
            )

            clean_baselines_valid &= (
                clean_matrix_file.is_file()
            )

            # 19. Identity evaluation uses the same fitted classifier
            identity_row, identity_matrix = evaluate_classifier(
                model=model,
                X_val=X_val_selected,
                y_val=prepared.y_val,
                X_test=X_identity_selected,
                y_test=prepared.y_test,
                classifier=classifier_name,
                partition=PILOT_PARTITION,
                condition="identity",
                family="identity",
                severity="",
                pca_dim=pca_dim,
                hyperparams=parameters,
                fit_seconds=artifact["fit_seconds"],
            )

            validate_result_record(
                identity_row,
                identity_matrix,
            )

            # 20. Clean and identity evaluation metrics are compared
            accuracy_equal &= (
                clean_row["test_accuracy"]
                == identity_row["test_accuracy"]
            )

            macro_f1_equal &= (
                clean_row["test_macro_f1"]
                == identity_row["test_macro_f1"]
            )

            per_class_equal &= (
                clean_row["test_f1_per_class_json"]
                == identity_row["test_f1_per_class_json"]
            )

            matrices_equal &= np.array_equal(
                clean_matrix,
                identity_matrix,
            )

            validation_equal &= (
                clean_row["val_accuracy"]
                == identity_row["val_accuracy"]
                and clean_row["val_macro_f1"]
                == identity_row["val_macro_f1"]
            )

            # 21. Identity results are recorded or verified on rerun
            identity_key = (
                classifier_name,
                PILOT_PARTITION,
                "identity",
            )

            identity_matrix_file = get_matrix_path(
                recorder,
                classifier_name,
                "identity",
            )

            if identity_key in recorder.recorded_keys:

                verify_existing_result(
                    existing_results.get(identity_key),
                    identity_row,
                    identity_matrix,
                    identity_matrix_file,
                )

                print(
                    f"{classifier_name}: Existing identity result verified"
                )

            else:

                identity_matrix_file = recorder.append(
                    identity_row,
                    identity_matrix,
                )

                print(
                    f"{classifier_name}: Identity result recorded"
                )

            persistence_valid &= (
                identity_matrix_file.is_file()
                and np.array_equal(
                    np.load(
                        identity_matrix_file,
                        allow_pickle=False,
                    ),
                    identity_matrix,
                )
            )

            comparisons.append({
                "classifier": classifier_name,
                "clean_macro_f1": clean_row["test_macro_f1"],
                "identity_macro_f1": identity_row["test_macro_f1"],
                "prediction_mismatches": mismatches,
            })

    # 22. All recorded identity results are verified after reopening
    reopened = ResultRecorder(
        RESULT_DIR
    )

    recorded_rows = load_recorded_results(
        reopened
    )

    identity_keys = {
        (
            classifier,
            PILOT_PARTITION,
            "identity",
        )
        for classifier in PILOT_CONFIGURATIONS
    }

    checks["All model artifacts match the pilot configuration"] = (
        artifacts_valid
    )

    checks["All classifiers preserve the six-class ordering"] = (
        class_order_valid
    )

    checks["Stored clean baselines reproduce exactly"] = (
        clean_baselines_valid
    )

    checks["All individual identity predictions match clean"] = (
        predictions_equal
    )

    checks["Clean and identity accuracy match exactly"] = (
        accuracy_equal
    )

    checks["Clean and identity macro-F1 match exactly"] = (
        macro_f1_equal
    )

    checks["Clean and identity per-class F1 match exactly"] = (
        per_class_equal
    )

    checks["Clean and identity confusion matrices match"] = (
        matrices_equal
    )

    checks["Clean validation scores are unchanged"] = (
        validation_equal
    )

    checks["Identity confusion matrices are saved correctly"] = (
        persistence_valid
    )

    checks["Four clean and four identity results are recorded"] = (
        clean_keys.issubset(reopened.recorded_keys)
        and identity_keys.issubset(reopened.recorded_keys)
        and all(
            key in recorded_rows
            for key in clean_keys | identity_keys
        )
    )

    # 23. Fitted preprocessing parameters are checked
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

    # 24. Identity equivalence results are reported
    print()
    print("IDENTITY CONTROL - PARTITION p005")
    print("-" * 65)

    print(f"Test recordings: {EXPECTED_TEST}")
    print(f"Classifiers evaluated: {len(comparisons)}")
    print("Models retrained: 0")

    print()
    print(
        f"{'Classifier':<18}"
        f"{'Clean F1':>12}"
        f"{'Identity F1':>14}"
        f"{'Mismatches':>12}"
    )

    for item in comparisons:

        print(
            f"{item['classifier']:<18}"
            f"{item['clean_macro_f1']:>12.4f}"
            f"{item['identity_macro_f1']:>14.4f}"
            f"{item['prediction_mismatches']:>12}"
        )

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

        print("\nTASK 5.4.4 VERIFICATION: PASSED")

    else:

        print("\nTASK 5.4.4 VERIFICATION: FAILED")
        raise SystemExit(1)


# 27. Identity control verification is executed
if __name__ == "__main__":
    verify_identity_control()
