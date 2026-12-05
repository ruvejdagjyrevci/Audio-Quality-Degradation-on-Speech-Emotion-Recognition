# Representative codec conditions are evaluated using the saved pilot classifiers.

# 1. Required libraries are imported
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
)

from p5_03_clean_baseline import (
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


# 4. Expected pilot properties and codec conditions are defined
PILOT_PARTITION = 5
PILOT_SEED = 1005

EXPECTED_TRAIN = 5235
EXPECTED_VAL = 731
EXPECTED_TEST = 1476
EXPECTED_DIMENSIONS = 2048

CODEC_CONDITIONS = (
    "g711_ulaw",
    "opus_6k",
    "codec2_1600",
)

EXPECTED_CLASSIFIERS = 4
EXPECTED_EVALUATIONS = 12

RESULT_DIR = OUTPUT_DIR / "evaluations"


# 5. A function for validating the saved clean and identity results is defined
def verify_baseline_records(recorder, recorded_results):

    for classifier_name in PILOT_CONFIGURATIONS:

        clean_key = (
            classifier_name,
            PILOT_PARTITION,
            "clean",
        )

        identity_key = (
            classifier_name,
            PILOT_PARTITION,
            "identity",
        )

        if (
            clean_key not in recorded_results
            or identity_key not in recorded_results
        ):
            raise ValueError(
                f"Missing baseline results for {classifier_name}."
            )

        clean = recorded_results[clean_key]
        identity = recorded_results[identity_key]

        if not (
            clean["test_accuracy"] == identity["test_accuracy"]
            and clean["test_macro_f1"] == identity["test_macro_f1"]
            and clean["test_f1_per_class_json"]
            == identity["test_f1_per_class_json"]
        ):
            raise ValueError(
                f"Baseline and identity mismatch for {classifier_name}."
            )

        for condition in ("clean", "identity"):

            matrix_file = get_matrix_path(
                recorder,
                classifier_name,
                condition,
            )

            if not matrix_file.is_file():
                raise FileNotFoundError(
                    f"Missing baseline confusion matrix: {matrix_file}"
                )

            matrix = np.load(
                matrix_file,
                allow_pickle=False,
            )

            if (
                matrix.shape != (6, 6)
                or matrix.sum() != EXPECTED_TEST
            ):
                raise ValueError(
                    f"Invalid {condition} matrix for {classifier_name}."
                )


# 6. A function for evaluating representative codecs is defined
def run_codec_pilot():

    print("\nTASK 5.4.5 - REPRESENTATIVE CODEC PILOT VERIFICATION")
    print("=" * 65)

    checks = {}

    # 7. The frozen pilot partition is prepared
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

    checks["All six emotion classes are present in testing"] = (
        set(prepared.y_test.tolist()) == set(EMOTIONS)
    )

    partition_signature = get_partition_signature(
        prepared
    )

    # 8. Previously fitted preprocessing is loaded
    if not PREPROCESSING_FILE.is_file():
        raise FileNotFoundError(
            "Pilot preprocessing is missing. Run Task 5.4.2 first."
        )

    preprocessing = joblib.load(
        PREPROCESSING_FILE
    )

    scaler = preprocessing["scaler"]
    pca = preprocessing["pca"]

    checks["Saved preprocessing matches frozen p005"] = (
        preprocessing["partition"] == PILOT_PARTITION
        and preprocessing["seed"] == PILOT_SEED
        and preprocessing["signature"] == partition_signature
    )

    checks["Scaler and PCA use clean training only"] = (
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

    # 9. Original preprocessing parameters are preserved
    scaler_mean_before = scaler.mean_.copy()
    scaler_variance_before = scaler.var_.copy()

    pca_mean_before = pca.mean_.copy()
    pca_components_before = pca.components_.copy()

    # 10. Clean test and validation features are prepared
    X_clean = load_condition_test(
        prepared,
        "clean",
    )

    with threadpool_limits(limits=1):

        X_val_scaled = scaler.transform(
            prepared.X_val
        )

        X_val_pca = project_features(
            pca,
            X_val_scaled,
        )

        X_clean_scaled = scaler.transform(
            X_clean
        )

        X_clean_pca = project_features(
            pca,
            X_clean_scaled,
        )

    checks["Clean reference features are valid"] = (
        X_clean.shape == (
            EXPECTED_TEST,
            EXPECTED_DIMENSIONS,
        )
        and X_clean_pca.shape == (EXPECTED_TEST, 256)
        and np.isfinite(X_clean_pca).all()
    )

    # 11. All representative codec features are loaded
    codec_features = {}
    scaled_codecs = {}
    projected_codecs = {}

    for condition in CODEC_CONDITIONS:

        X_codec = load_condition_test(
            prepared,
            condition,
        )

        codec_features[condition] = X_codec

        # The clean-training scaler and PCA are reused.
        with threadpool_limits(limits=1):

            scaled_codecs[condition] = scaler.transform(
                X_codec
            )

            projected_codecs[condition] = project_features(
                pca,
                scaled_codecs[condition],
            )

    checks["Three representative codec conditions are loaded"] = (
        len(CODEC_CONDITIONS) == 3
        and len(codec_features) == 3
    )

    checks["Codec feature shapes and data types are valid"] = all(
        features.shape == (
            EXPECTED_TEST,
            EXPECTED_DIMENSIONS,
        )
        and features.dtype == np.float32
        and np.isfinite(features).all()
        for features in codec_features.values()
    )

    checks["Codec features differ from clean recordings"] = all(
        not np.array_equal(
            codec_features[condition],
            X_clean,
        )
        for condition in CODEC_CONDITIONS
    )

    checks["Scaled codec features are valid"] = all(
        features.shape == (
            EXPECTED_TEST,
            EXPECTED_DIMENSIONS,
        )
        and np.isfinite(features).all()
        for features in scaled_codecs.values()
    )

    checks["PCA codec projections are valid"] = all(
        features.shape == (EXPECTED_TEST, 256)
        and np.isfinite(features).all()
        for features in projected_codecs.values()
    )

    if not all(checks.values()):
        raise RuntimeError(
            "Representative codec feature validation failed."
        )

    # 12. Existing clean and identity records are verified
    recorder = ResultRecorder(
        RESULT_DIR
    )

    existing_results = load_recorded_results(
        recorder
    )

    verify_baseline_records(
        recorder,
        existing_results,
    )

    checks["All clean and identity baselines are available"] = (
        all(
            (
                classifier,
                PILOT_PARTITION,
                condition,
            ) in existing_results
            for classifier in PILOT_CONFIGURATIONS
            for condition in ("clean", "identity")
        )
    )

    # 13. Evaluation verification flags are initialized
    artifacts_valid = True
    class_order_valid = True
    validation_valid = True
    metrics_valid = True
    matrices_valid = True
    persistence_valid = True

    evaluations = []
    prediction_changes = []

    # 14. The four saved classifiers are loaded without retraining
    with threadpool_limits(limits=1):

        for classifier_name, configuration in (
            PILOT_CONFIGURATIONS.items()
        ):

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
                    f"Saved artifact mismatch: {classifier_name}"
                )

            model = artifact["model"]

            class_order_valid &= np.array_equal(
                np.asarray(model.classes_),
                np.asarray(EMOTIONS),
            )

            # 15. The classifier's selected feature dimensions are used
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

            clean_predictions = model.predict(
                X_clean_selected
            )

            clean_key = (
                classifier_name,
                PILOT_PARTITION,
                "clean",
            )

            clean_row = existing_results[clean_key]
            clean_macro_f1 = float(
                clean_row["test_macro_f1"]
            )

            # 16. Each codec is evaluated using the same fitted model
            for condition in CODEC_CONDITIONS:

                X_codec_selected = select_pca_configuration(
                    scaled_codecs[condition],
                    projected_codecs[condition],
                    pca_dim,
                )

                codec_predictions = model.predict(
                    X_codec_selected
                )

                changed_predictions = int(
                    np.count_nonzero(
                        codec_predictions != clean_predictions
                    )
                )

                row, matrix = evaluate_classifier(
                    model=model,
                    X_val=X_val_selected,
                    y_val=prepared.y_val,
                    X_test=X_codec_selected,
                    y_test=prepared.y_test,
                    classifier=classifier_name,
                    partition=PILOT_PARTITION,
                    condition=condition,
                    family="family_b",
                    severity="",
                    pca_dim=pca_dim,
                    hyperparams=parameters,
                    fit_seconds=artifact["fit_seconds"],
                )

                validate_result_record(
                    row,
                    matrix,
                )

                # 17. Clean validation metrics are verified as unchanged
                validation_valid &= (
                    np.isclose(
                        row["val_accuracy"],
                        float(clean_row["val_accuracy"]),
                        rtol=0,
                        atol=1e-12,
                    )
                    and np.isclose(
                        row["val_macro_f1"],
                        float(clean_row["val_macro_f1"]),
                        rtol=0,
                        atol=1e-12,
                    )
                )

                # 18. Test metrics and confusion matrices are checked
                metrics_valid &= (
                    0 <= row["test_accuracy"] <= 1
                    and 0 <= row["test_macro_f1"] <= 1
                    and np.isfinite(row["test_accuracy"])
                    and np.isfinite(row["test_macro_f1"])
                    and list(
                        json.loads(
                            row["test_f1_per_class_json"]
                        )
                    ) == list(EMOTIONS)
                )

                expected_class_counts = np.asarray([
                    np.sum(prepared.y_test == emotion)
                    for emotion in EMOTIONS
                ])

                matrices_valid &= (
                    matrix.shape == (6, 6)
                    and matrix.dtype == np.int32
                    and matrix.sum() == EXPECTED_TEST
                    and np.array_equal(
                        matrix.sum(axis=1),
                        expected_class_counts,
                    )
                )

                # 19. Existing evaluations are verified on rerun
                key = (
                    classifier_name,
                    PILOT_PARTITION,
                    condition,
                )

                matrix_file = get_matrix_path(
                    recorder,
                    classifier_name,
                    condition,
                )

                if key in recorder.recorded_keys:

                    verify_existing_result(
                        existing_results.get(key),
                        row,
                        matrix,
                        matrix_file,
                    )

                    print(
                        f"{classifier_name} / {condition}: "
                        "Existing result verified"
                    )

                else:

                    matrix_file = recorder.append(
                        row,
                        matrix,
                    )

                    print(
                        f"{classifier_name} / {condition}: "
                        "Codec result recorded"
                    )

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

                # 20. Codec performance and prediction changes are recorded
                evaluations.append({
                    "classifier": classifier_name,
                    "condition": condition,
                    "clean_macro_f1": clean_macro_f1,
                    "codec_macro_f1": row["test_macro_f1"],
                    "delta_macro_f1": (
                        row["test_macro_f1"] - clean_macro_f1
                    ),
                    "changed_predictions": changed_predictions,
                })

                prediction_changes.append(
                    changed_predictions
                )

    # 21. All result files are checked after reopening
    reopened = ResultRecorder(
        RESULT_DIR
    )

    recorded_results = load_recorded_results(
        reopened
    )

    expected_keys = {
        (
            classifier,
            PILOT_PARTITION,
            condition,
        )
        for classifier in PILOT_CONFIGURATIONS
        for condition in CODEC_CONDITIONS
    }

    checks["All model artifacts match frozen pilot p005"] = (
        artifacts_valid
    )

    checks["All classifiers preserve six-class ordering"] = (
        class_order_valid
    )

    checks["Clean validation scores remain unchanged"] = (
        validation_valid
    )

    checks["All codec accuracy and F1 results are valid"] = (
        metrics_valid
    )

    checks["All codec confusion matrices are valid"] = (
        matrices_valid
    )

    checks["All codec confusion matrices are saved correctly"] = (
        persistence_valid
    )

    checks["All twelve codec evaluations are completed"] = (
        len(evaluations) == EXPECTED_EVALUATIONS
        and len(prediction_changes) == EXPECTED_EVALUATIONS
    )

    checks["All codec result keys are recorded"] = (
        expected_keys.issubset(reopened.recorded_keys)
        and expected_keys.issubset(recorded_results)
    )

    checks["All four classifiers and three codecs are represented"] = (
        set(
            item["classifier"]
            for item in evaluations
        ) == set(PILOT_CONFIGURATIONS)
        and set(
            item["condition"]
            for item in evaluations
        ) == set(CODEC_CONDITIONS)
    )

    # 22. Existing preprocessing parameters are checked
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

    # 23. Representative codec pilot results are reported
    print()
    print("REPRESENTATIVE CODEC RESULTS - PARTITION p005")
    print("-" * 85)

    print("Test recordings:", EXPECTED_TEST)
    print("Classifiers evaluated:", EXPECTED_CLASSIFIERS)
    print("Codec conditions:", len(CODEC_CONDITIONS))
    print("Codec evaluations:", len(evaluations))
    print("Models retrained: 0")

    print()
    print(
        f"{'Classifier':<17}"
        f"{'Codec':<15}"
        f"{'Clean F1':>10}"
        f"{'Codec F1':>10}"
        f"{'Delta F1':>11}"
        f"{'Changed':>10}"
    )

    for item in evaluations:

        print(
            f"{item['classifier']:<17}"
            f"{item['condition']:<15}"
            f"{item['clean_macro_f1']:>10.4f}"
            f"{item['codec_macro_f1']:>10.4f}"
            f"{item['delta_macro_f1']:>+11.4f}"
            f"{item['changed_predictions']:>10}"
        )

    # 24. Individual verification checks are reported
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

    # 25. The verification outcome is determined
    if all(checks.values()):

        print("\nTASK 5.4.5 VERIFICATION: PASSED")

    else:

        print("\nTASK 5.4.5 VERIFICATION: FAILED")
        raise SystemExit(1)


# 26. The representative codec pilot is executed
if __name__ == "__main__":
    run_codec_pilot()
