
# The completed pilot is audited before Stage 1 hyperparameter selection.

# 1. Required libraries are imported
import csv
import hashlib
import json
import os
import sys
import tempfile

from pathlib import Path

import joblib
import numpy as np


# 2. Project paths are defined
ROOT = Path(__file__).resolve().parents[3]
TASK5_SCRIPTS = ROOT / "scripts/TASK 5"

sys.path.insert(0, str(TASK5_SCRIPTS))

# The pilot uses output (singular).
OUTPUT_DIR = ROOT / "pilot/TASK 5/output/p005"

MODEL_DIR = OUTPUT_DIR / "models"
PREPROCESSING_FILE = OUTPUT_DIR / "preprocessing.joblib"
SUMMARY_FILE = OUTPUT_DIR / "pilot_training_summary.csv"

RESULT_DIR = OUTPUT_DIR / "evaluations"
RESULT_FILE = RESULT_DIR / "mismatched_results.csv"

REPORT_FILE = OUTPUT_DIR / "pilot_readiness_report.json"


# 3. Existing verified project functions are imported
from p5_02_pilot_training import PILOT_CONFIGURATIONS

from p5_04_identity_control import (
    get_partition_signature,
    get_matrix_path,
)

from t5_03_mismatched_data import prepare_clean_partition

from t5_08_result_recorder import (
    EMOTIONS,
    ResultRecorder,
)


# 4. Frozen pilot settings are defined
PARTITION = 5
SEED = 1005

TRAIN_COUNT = 5235
VAL_COUNT = 731
TEST_COUNT = 1476

FEATURE_DIMENSIONS = 2048

CONDITIONS = (
    "clean",
    "identity",
    "g711_ulaw",
    "opus_6k",
    "codec2_1600",
)

EXPECTED_MODELS = 4
EXPECTED_EVALUATIONS = 20


# 5. A function for finding the required pilot artifacts is defined
def verify_required_files():

    required_files = [
        PREPROCESSING_FILE,
        SUMMARY_FILE,
        RESULT_FILE,
    ]

    recorder = ResultRecorder(RESULT_DIR)

    for classifier, configuration in PILOT_CONFIGURATIONS.items():

        required_files.append(
            MODEL_DIR / configuration["filename"]
        )

        for condition in CONDITIONS:

            required_files.append(
                get_matrix_path(
                    recorder,
                    classifier,
                    condition,
                )
            )

    missing = [
        path
        for path in required_files
        if not path.is_file()
    ]

    if missing:

        print("\nMISSING PILOT ARTIFACTS")
        print("-" * 65)

        for path in missing:

            print(
                path.relative_to(ROOT)
            )

        print("-" * 65)

        print(
            "Existing pilot artifacts must be restored "
            "before the readiness audit can run."
        )

        print(
            "Expected location:",
            OUTPUT_DIR.relative_to(ROOT),
        )

        raise SystemExit(1)

    return required_files


# 6. A function for loading existing pilot records is defined
def load_csv_records(path):

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:

        return list(
            csv.DictReader(file)
        )


# 7. A function for calculating artifact checksums is defined
def calculate_file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


# 8. A function for saving the final report is defined
def save_report(report):

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".tmp",
            dir=REPORT_FILE.parent,
            delete=False,
        ) as file:

            temporary_path = Path(file.name)

            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
            )

            file.write("\n")

            file.flush()
            os.fsync(file.fileno())

        os.replace(
            temporary_path,
            REPORT_FILE,
        )

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):

            temporary_path.unlink()


# 9. A function for verifying the final pilot is defined
def verify_pilot_readiness():

    print("\nTASK 5.4.7 - FINAL PILOT READINESS VERIFICATION")
    print("=" * 65)

    # 10. Required pilot artifacts are located before validation
    required_files = verify_required_files()

    original_hashes = {
        str(path): calculate_file_hash(path)
        for path in required_files
    }

    checks = {}

    # 11. The frozen pilot partition is prepared
    prepared = prepare_clean_partition(
        PARTITION
    )

    signature = get_partition_signature(
        prepared
    )

    checks["Correct frozen pilot partition is preserved"] = (
        prepared.partition_id == PARTITION
        and prepared.seed == SEED
    )

    checks["All pilot recording counts are correct"] = (
        len(prepared.y_train) == TRAIN_COUNT
        and len(prepared.y_val) == VAL_COUNT
        and len(prepared.y_test) == TEST_COUNT
    )

    checks["Pilot partition is excluded from Stage 1"] = (
        PARTITION not in range(5)
    )

    class_support = np.asarray([
        np.sum(prepared.y_test == emotion)
        for emotion in EMOTIONS
    ])

    checks["All six emotion classes are present"] = (
        len(EMOTIONS) == 6
        and np.all(class_support > 0)
        and class_support.sum() == TEST_COUNT
    )

    # 12. Previously saved preprocessing is verified
    preprocessing = joblib.load(
        PREPROCESSING_FILE
    )

    scaler = preprocessing["scaler"]
    pca = preprocessing["pca"]

    checks["Saved preprocessing matches frozen partition"] = (
        preprocessing["partition"] == PARTITION
        and preprocessing["seed"] == SEED
        and preprocessing["signature"] == signature
    )

    checks["Scaler uses the complete clean training partition"] = (
        scaler.n_samples_seen_ == TRAIN_COUNT
        and scaler.n_features_in_ == FEATURE_DIMENSIONS
    )

    checks["PCA uses the complete clean training partition"] = (
        pca.n_samples_ == TRAIN_COUNT
        and pca.n_features_in_ == FEATURE_DIMENSIONS
        and pca.n_components_ == 256
    )

    # 13. Saved training summaries are loaded
    summary_rows = load_csv_records(
        SUMMARY_FILE
    )

    summary_names = [
        row["classifier"]
        for row in summary_rows
    ]

    summaries = {
        row["classifier"]: row
        for row in summary_rows
    }

    checks["Four unique training summaries are available"] = (
        len(summary_rows) == EXPECTED_MODELS
        and len(set(summary_names)) == EXPECTED_MODELS
        and set(summaries) == set(PILOT_CONFIGURATIONS)
    )

    # 14. All previously saved evaluation records are loaded
    evaluation_rows = load_csv_records(
        RESULT_FILE
    )

    evaluation_keys = [
        (
            row["classifier"],
            int(row["partition"]),
            row["condition"],
        )
        for row in evaluation_rows
    ]

    evaluations = {
        (
            row["classifier"],
            int(row["partition"]),
            row["condition"],
        ): row
        for row in evaluation_rows
    }

    expected_keys = {
        (
            classifier,
            PARTITION,
            condition,
        )
        for classifier in PILOT_CONFIGURATIONS
        for condition in CONDITIONS
    }

    checks["Exactly twenty expected evaluations are saved"] = (
        len(evaluation_rows) == EXPECTED_EVALUATIONS
        and len(set(evaluation_keys)) == EXPECTED_EVALUATIONS
        and set(evaluations) == expected_keys
    )

    recorder = ResultRecorder(
        RESULT_DIR
    )

    saved_matrices = list(
        recorder.confusion_dir.rglob("*.npy")
    )

    checks["Exactly twenty confusion matrices are saved"] = (
        len(saved_matrices) == EXPECTED_EVALUATIONS
    )

    if not all(checks.values()):

        raise RuntimeError(
            "Pilot metadata or saved evaluation records are invalid."
        )

    # 15. Classifier verification flags are initialized
    models_valid = True
    classes_valid = True
    parameters_valid = True
    metadata_valid = True
    validation_valid = True

    matrices_valid = True
    accuracy_valid = True
    f1_valid = True

    identity_metrics_valid = True
    identity_matrices_valid = True

    report_models = {}

    # 16. The four saved classifiers are checked
    for classifier, configuration in PILOT_CONFIGURATIONS.items():

        artifact = joblib.load(
            MODEL_DIR / configuration["filename"]
        )

        models_valid &= (
            artifact["partition"] == PARTITION
            and artifact["seed"] == SEED
            and artifact["signature"] == signature
            and artifact["parameters"]
            == configuration["parameters"]
            and artifact["pca_dim"]
            == configuration["pca_dim"]
        )

        classes_valid &= np.array_equal(
            np.asarray(artifact["model"].classes_),
            np.asarray(EMOTIONS),
        )

        summary = summaries[classifier]

        expected_parameters = json.loads(
            json.dumps(
                configuration["parameters"],
                sort_keys=True,
            )
        )

        parameters_valid &= (
            json.loads(summary["hyperparams_json"])
            == expected_parameters
            and int(summary["pca_dim"])
            == configuration["pca_dim"]
        )

        condition_results = {}
        condition_matrices = {}

        # 17. All five saved conditions are audited
        for condition in CONDITIONS:

            key = (
                classifier,
                PARTITION,
                condition,
            )

            row = evaluations[key]

            expected_family = (
                condition
                if condition in ("clean", "identity")
                else "family_b"
            )

            metadata_valid &= (
                row["arm"] == "X"
                and row["extractor"] == "xlsr_300m"
                and row["classifier"] == classifier
                and row["condition"] == condition
                and row["family"] == expected_family
                and row["severity"] == ""
                and int(row["partition"]) == PARTITION
                and int(row["pca_dim"])
                == configuration["pca_dim"]
            )

            parameters_valid &= (
                json.loads(row["hyperparams_json"])
                == expected_parameters
            )

            validation_valid &= (
                np.isclose(
                    float(row["val_accuracy"]),
                    float(summary["val_accuracy"]),
                    rtol=0,
                    atol=1e-12,
                )
                and np.isclose(
                    float(row["val_macro_f1"]),
                    float(summary["val_macro_f1"]),
                    rtol=0,
                    atol=1e-12,
                )
            )

            # 18. The existing confusion matrix is loaded
            matrix_path = get_matrix_path(
                recorder,
                classifier,
                condition,
            )

            matrix = np.load(
                matrix_path,
                allow_pickle=False,
            )

            if matrix.shape != (6, 6):

                raise ValueError(
                    f"Invalid confusion matrix: {matrix_path}"
                )

            matrices_valid &= (
                np.issubdtype(
                    matrix.dtype,
                    np.integer,
                )
                and np.all(matrix >= 0)
                and np.array_equal(
                    matrix.sum(axis=1),
                    class_support,
                )
            )

            # 19. Test accuracy is independently reconstructed
            reconstructed_accuracy = (
                np.trace(matrix) / TEST_COUNT
            )

            accuracy_valid &= np.isclose(
                reconstructed_accuracy,
                float(row["test_accuracy"]),
                rtol=0,
                atol=1e-12,
            )

            # 20. Per-class F1 and macro-F1 are reconstructed
            true_counts = matrix.sum(axis=1)
            predicted_counts = matrix.sum(axis=0)

            denominators = (
                true_counts + predicted_counts
            )

            reconstructed_f1 = np.divide(
                2 * np.diag(matrix),
                denominators,
                out=np.zeros(6, dtype=np.float64),
                where=denominators != 0,
            )

            recorded_f1 = json.loads(
                row["test_f1_per_class_json"]
            )

            f1_valid &= (
                list(recorded_f1) == list(EMOTIONS)
                and np.allclose(
                    reconstructed_f1,
                    [
                        recorded_f1[emotion]
                        for emotion in EMOTIONS
                    ],
                    rtol=0,
                    atol=1e-12,
                )
                and np.isclose(
                    np.mean(reconstructed_f1),
                    float(row["test_macro_f1"]),
                    rtol=0,
                    atol=1e-12,
                )
            )

            condition_matrices[condition] = matrix

            condition_results[condition] = {
                "accuracy": float(row["test_accuracy"]),
                "macro_f1": float(row["test_macro_f1"]),
            }

        # 21. Clean and identity controls are checked
        clean = condition_results["clean"]
        identity = condition_results["identity"]

        identity_metrics_valid &= (
            clean == identity
            and evaluations[
                (classifier, PARTITION, "clean")
            ]["test_f1_per_class_json"]
            == evaluations[
                (classifier, PARTITION, "identity")
            ]["test_f1_per_class_json"]
        )

        identity_matrices_valid &= np.array_equal(
            condition_matrices["clean"],
            condition_matrices["identity"],
        )

        # 22. Codec performance differences are documented
        for condition in CONDITIONS:

            condition_results[condition]["delta_macro_f1"] = (
                condition_results[condition]["macro_f1"]
                - clean["macro_f1"]
            )

        report_models[classifier] = {
            "pca_dim": configuration["pca_dim"],
            "hyperparameters": expected_parameters,
            "validation_macro_f1": float(
                summary["val_macro_f1"]
            ),
            "conditions": condition_results,
        }

    # 23. Final verification flags are collected
    checks["All four saved model artifacts are valid"] = (
        models_valid
    )

    checks["All classifiers preserve fixed emotion ordering"] = (
        classes_valid
    )

    checks["All pilot hyperparameters are unchanged"] = (
        parameters_valid
    )

    checks["All evaluation metadata are consistent"] = (
        metadata_valid
    )

    checks["All clean validation scores are consistent"] = (
        validation_valid
    )

    checks["All confusion matrices have correct test support"] = (
        matrices_valid
    )

    checks["All test accuracy values reconstruct correctly"] = (
        accuracy_valid
    )

    checks["All per-class and macro-F1 scores reconstruct"] = (
        f1_valid
    )

    checks["Clean and identity metrics remain identical"] = (
        identity_metrics_valid
    )

    checks["Clean and identity confusion matrices match"] = (
        identity_matrices_valid
    )

    # 24. Original pilot artifacts are checked for modifications
    checks["All original pilot artifacts remain unchanged"] = all(
        calculate_file_hash(path)
        == original_hashes[str(path)]
        for path in required_files
    )

    # 25. The final pilot readiness report is prepared
    report = {
        "activity": "5.4.7",
        "status": (
            "PASSED"
            if all(checks.values())
            else "FAILED"
        ),
        "partition": PARTITION,
        "seed": SEED,
        "training_recordings": TRAIN_COUNT,
        "validation_recordings": VAL_COUNT,
        "testing_recordings": TEST_COUNT,
        "emotion_order": list(EMOTIONS),
        "classifiers": EXPECTED_MODELS,
        "conditions": list(CONDITIONS),
        "evaluations": EXPECTED_EVALUATIONS,
        "models": report_models,
        "checks": {
            name: bool(passed)
            for name, passed in checks.items()
        },
        "methodology": (
            "Models trained on clean recordings; "
            "clean validation used for model selection and "
            "MLP early stopping; codec evaluation uses "
            "the same frozen models and preprocessing."
        ),
        "research_note": (
            "Pilot results are technical verification results. "
            "They must not be used for Stage 1 "
            "hyperparameter selection or final research estimates."
        ),
    }

    # 26. The report is saved only when all checks pass
    if all(checks.values()):

        save_report(report)

        with REPORT_FILE.open(
            "r",
            encoding="utf-8",
        ) as file:

            saved_report = json.load(file)

        checks["Final pilot report is saved correctly"] = (
            saved_report == report
            and saved_report["status"] == "PASSED"
        )

    else:

        checks["Final pilot report is saved correctly"] = False

    # 27. Pilot performance is summarized
    print("Partition: p005")
    print("Output:", OUTPUT_DIR.relative_to(ROOT))
    print("Classifiers:", EXPECTED_MODELS)
    print("Conditions:", len(CONDITIONS))
    print("Evaluations:", EXPECTED_EVALUATIONS)
    print("Models retrained: 0")

    print()
    print("PILOT PERFORMANCE SUMMARY")
    print("-" * 75)

    print(
        f"{'Classifier':<17}"
        f"{'Clean F1':>11}"
        f"{'G.711 F1':>11}"
        f"{'Opus F1':>11}"
        f"{'Codec2 F1':>12}"
    )

    for classifier, model_data in report_models.items():

        values = model_data["conditions"]

        print(
            f"{classifier:<17}"
            f"{values['clean']['macro_f1']:>11.4f}"
            f"{values['g711_ulaw']['macro_f1']:>11.4f}"
            f"{values['opus_6k']['macro_f1']:>11.4f}"
            f"{values['codec2_1600']['macro_f1']:>12.4f}"
        )

    # 28. Individual verification results are reported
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

    # 29. The final readiness status is determined
    if all(checks.values()):

        print("\nTASK 5.4.7 VERIFICATION: PASSED")
        print("Stage 1 readiness: CONFIRMED")

        print(
            "Report:",
            REPORT_FILE.relative_to(ROOT),
        )

    else:

        print("\nTASK 5.4.7 VERIFICATION: FAILED")
        raise SystemExit(1)


# 30. The final pilot readiness audit is executed
if __name__ == "__main__":
    verify_pilot_readiness()
