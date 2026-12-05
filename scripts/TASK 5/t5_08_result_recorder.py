
# Classification predictions, evaluation metrics, and results are recorded consistently.

# 1. Required libraries are imported
import csv
import json
import os
import re
import tempfile

from pathlib import Path

import numpy as np

from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
)

from t5_01_partition_loader import EXPECTED_CLASS_COUNTS


# 2. Expected emotion labels and classifiers are defined
EMOTIONS = tuple(EXPECTED_CLASS_COUNTS.keys())

CLASSIFIERS = (
    "SVM",
    "k-NN",
    "Random Forest",
    "MLP",
)

PCA_DIMENSIONS = (None, 16, 32, 64, 128, 256)

EXTRACTOR = "xlsr_300m"
EXPERIMENT_ARM = "X"


# 3. Required result columns and classifier filenames are defined
RESULT_COLUMNS = [
    "arm",
    "condition",
    "family",
    "severity",
    "extractor",
    "classifier",
    "pca_dim",
    "hyperparams_json",
    "partition",
    "val_accuracy",
    "val_macro_f1",
    "test_accuracy",
    "test_macro_f1",
    "test_f1_per_class_json",
    "fit_seconds",
]

CLASSIFIER_FILENAMES = {
    "SVM": "svm",
    "k-NN": "knn",
    "Random Forest": "random_forest",
    "MLP": "mlp",
}


# 4. A function for validating prediction labels is defined
def validate_predictions(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError(
            "Prediction labels must be one-dimensional."
        )

    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError(
            "Prediction and reference label counts do not match."
        )

    if not set(y_true.tolist()).issubset(EMOTIONS):
        raise ValueError(
            "Unexpected reference emotion labels."
        )

    if not set(y_pred.tolist()).issubset(EMOTIONS):
        raise ValueError(
            "Unexpected predicted emotion labels."
        )

    return y_true, y_pred


# 5. A function for calculating classification metrics is defined
def calculate_metrics(y_true, y_pred):

    y_true, y_pred = validate_predictions(
        y_true,
        y_pred,
    )

    accuracy = float(
        accuracy_score(y_true, y_pred)
    )

    macro_f1 = float(
        f1_score(
            y_true,
            y_pred,
            labels=EMOTIONS,
            average="macro",
            zero_division=0,
        )
    )

    class_scores = f1_score(
        y_true,
        y_pred,
        labels=EMOTIONS,
        average=None,
        zero_division=0,
    )

    per_class_f1 = {
        emotion: float(score)
        for emotion, score in zip(
            EMOTIONS,
            class_scores,
        )
    }

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=EMOTIONS,
    ).astype(np.int32)

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "confusion_matrix": matrix,
    }


# 6. A function for constructing one evaluation result is defined
def evaluate_classifier(
    model,
    X_val,
    y_val,
    X_test,
    y_test,
    classifier,
    partition,
    condition,
    family,
    severity,
    pca_dim,
    hyperparams,
    fit_seconds,
):

    if classifier not in CLASSIFIERS:
        raise ValueError(
            "Unsupported classifier."
        )

    if not isinstance(partition, (int, np.integer)):
        raise ValueError(
            "Invalid partition identifier."
        )

    if not 0 <= partition < 100:
        raise ValueError(
            "Partition must be between 0 and 99."
        )

    if pca_dim not in PCA_DIMENSIONS:
        raise ValueError(
            "Unsupported PCA configuration."
        )

    if (
        not isinstance(condition, str)
        or re.fullmatch(r"[a-z0-9_]+", condition) is None
    ):
        raise ValueError(
            "Invalid condition identifier."
        )

    if condition in ("clean", "identity"):

        if family != condition or severity not in ("", None):
            raise ValueError(
                "Invalid control metadata."
            )

    elif family != "family_b":
        raise ValueError(
            "Codec conditions must use family_b."
        )

    if not isinstance(hyperparams, dict):
        raise TypeError(
            "Hyperparameters must be a dictionary."
        )

    if (
        not np.isfinite(fit_seconds)
        or fit_seconds < 0
    ):
        raise ValueError(
            "Invalid model fitting duration."
        )

    if len(X_val) != len(y_val):
        raise ValueError(
            "Validation feature-label mismatch."
        )

    if len(X_test) != len(y_test):
        raise ValueError(
            "Test feature-label mismatch."
        )

    # Validation and test predictions use the already-fitted model.
    val_predictions = model.predict(X_val)
    test_predictions = model.predict(X_test)

    val_metrics = calculate_metrics(
        y_val,
        val_predictions,
    )

    test_metrics = calculate_metrics(
        y_test,
        test_predictions,
    )

    # The complete parameter dictionary is serialized for reproducibility.
    hyperparams_json = json.dumps(
        hyperparams,
        sort_keys=True,
    )

    per_class_json = json.dumps(
        test_metrics["per_class_f1"],
    )

    row = {
        "arm": EXPERIMENT_ARM,
        "condition": condition,
        "family": family,
        "severity": "" if severity is None else str(severity),
        "extractor": EXTRACTOR,
        "classifier": classifier,
        "pca_dim": "" if pca_dim is None else int(pca_dim),
        "hyperparams_json": hyperparams_json,
        "partition": int(partition),
        "val_accuracy": val_metrics["accuracy"],
        "val_macro_f1": val_metrics["macro_f1"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_f1_per_class_json": per_class_json,
        "fit_seconds": float(fit_seconds),
    }

    return row, test_metrics["confusion_matrix"]


# 7. A function for validating result records is defined
def validate_result_record(row, matrix):

    if list(row.keys()) != RESULT_COLUMNS:
        raise ValueError(
            "Result columns do not match the schema."
        )

    if row["arm"] != "X" or row["extractor"] != EXTRACTOR:
        raise ValueError(
            "Incorrect experiment metadata."
        )

    if row["classifier"] not in CLASSIFIERS:
        raise ValueError(
            "Unsupported classifier."
        )

    if re.fullmatch(
        r"[a-z0-9_]+",
        str(row["condition"]),
    ) is None:
        raise ValueError(
            "Invalid condition identifier."
        )

    if row["pca_dim"] not in (
        "",
        16,
        32,
        64,
        128,
        256,
    ):
        raise ValueError(
            "Invalid PCA dimension."
        )

    if not 0 <= int(row["partition"]) < 100:
        raise ValueError(
            "Invalid partition."
        )

    if not isinstance(
        json.loads(row["hyperparams_json"]),
        dict,
    ):
        raise ValueError(
            "Invalid hyperparameter JSON."
        )

    class_scores = json.loads(
        row["test_f1_per_class_json"]
    )

    if list(class_scores) != list(EMOTIONS):
        raise ValueError(
            "Incorrect emotion ordering."
        )

    metrics = [
        row["val_accuracy"],
        row["val_macro_f1"],
        row["test_accuracy"],
        row["test_macro_f1"],
    ]

    if not all(
        np.isfinite(float(value))
        and 0 <= float(value) <= 1
        for value in metrics
    ):
        raise ValueError(
            "Invalid evaluation metrics."
        )

    if not (
        np.isfinite(float(row["fit_seconds"]))
        and float(row["fit_seconds"]) >= 0
    ):
        raise ValueError(
            "Invalid fitting duration."
        )

    if not all(
        np.isfinite(float(score))
        and 0 <= float(score) <= 1
        for score in class_scores.values()
    ):
        raise ValueError(
            "Invalid per-class F1 scores."
        )

    if not np.isclose(
        np.mean(list(class_scores.values())),
        float(row["test_macro_f1"]),
        rtol=1e-10,
        atol=1e-10,
    ):
        raise ValueError(
            "Macro-F1 and per-class scores disagree."
        )

    matrix = np.asarray(matrix)

    if (
        matrix.shape != (6, 6)
        or not np.issubdtype(matrix.dtype, np.integer)
        or np.any(matrix < 0)
    ):
        raise ValueError(
            "Invalid confusion matrix."
        )


# 8. A result recorder with duplicate detection is defined
class ResultRecorder:

    def __init__(self, output_dir):

        self.output_dir = Path(output_dir)

        self.csv_file = (
            self.output_dir / "mismatched_results.csv"
        )

        self.confusion_dir = (
            self.output_dir / "confusions"
        )

        self.recorded_keys = set()

        # Previously recorded results are identified for safe reuse.
        if self.csv_file.is_file():

            with self.csv_file.open(
                "r",
                encoding="utf-8",
                newline="",
            ) as file:

                reader = csv.DictReader(file)

                if reader.fieldnames != RESULT_COLUMNS:
                    raise ValueError(
                        "Existing result CSV has an incorrect schema."
                    )

                for row in reader:

                    key = (
                        row["classifier"],
                        int(row["partition"]),
                        row["condition"],
                    )

                    if key in self.recorded_keys:
                        raise ValueError(
                            "Duplicate result found in existing CSV."
                        )

                    self.recorded_keys.add(key)


    # 9. A function for recording one evaluation is defined
    def append(self, row, matrix):

        validate_result_record(row, matrix)

        key = (
            row["classifier"],
            int(row["partition"]),
            row["condition"],
        )

        # A completed CSV result cannot be recorded twice.
        if key in self.recorded_keys:
            raise ValueError(
                f"Duplicate evaluation result: {key}"
            )

        classifier_folder = CLASSIFIER_FILENAMES[
            row["classifier"]
        ]

        matrix_dir = (
            self.confusion_dir
            / classifier_folder
            / f"p{int(row['partition']):03d}"
        )

        matrix_file = (
            matrix_dir / f"{row['condition']}.npy"
        )

        # 10. Required output directories are prepared
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        matrix_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # 11. The confusion matrix is written to a temporary file
        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                suffix=".tmp",
                dir=matrix_dir,
                delete=False,
            ) as file:

                temporary_path = Path(file.name)

                np.save(
                    file,
                    np.asarray(matrix, dtype=np.int32),
                    allow_pickle=False,
                )

                file.flush()
                os.fsync(file.fileno())

            # An orphaned matrix can be replaced when its CSV row
            # was not recorded before a previous interruption.
            os.replace(
                temporary_path,
                matrix_file,
            )

        finally:
            if (
                temporary_path is not None
                and temporary_path.exists()
            ):
                temporary_path.unlink()

        # 12. The result CSV is updated by the designated writer process
        new_csv = (
            not self.csv_file.exists()
            or self.csv_file.stat().st_size == 0
        )

        with self.csv_file.open(
            "a",
            encoding="utf-8",
            newline="",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=RESULT_COLUMNS,
            )

            if new_csv:
                writer.writeheader()

            writer.writerow(row)

            file.flush()
            os.fsync(file.fileno())

        # 13. The completed result key is registered
        self.recorded_keys.add(key)

        return matrix_file


# 14. A function for verifying prediction and result recording is defined
def verify_result_recording():

    print("\nTASK 5.3.8 - PREDICTION AND RESULT RECORDING VERIFICATION")
    print("=" * 65)

    checks = {}

    # 15. The fixed emotion order and result schema are verified
    checks["Fixed six-class emotion order is correct"] = (
        EMOTIONS == (
            "ANG", "DIS", "FEA",
            "HAP", "NEU", "SAD"
        )
    )

    checks["Required result schema contains 15 columns"] = (
        len(RESULT_COLUMNS) == 15
        and len(set(RESULT_COLUMNS)) == 15
    )

    # 16. Synthetic classification data are prepared
    rng = np.random.default_rng(42)

    X_train = rng.normal(
        size=(12, 8)
    ).astype(np.float32)

    X_val = rng.normal(
        size=(6, 8)
    ).astype(np.float32)

    X_test = rng.normal(
        size=(12, 8)
    ).astype(np.float32)

    y_train = np.asarray(
        list(EMOTIONS) * 2
    )

    y_val = np.asarray(EMOTIONS)

    y_test = np.asarray(
        list(EMOTIONS) * 2
    )

    # 17. A deterministic test classifier is fitted on synthetic data
    model = DummyClassifier(
        strategy="constant",
        constant="ANG",
    )

    model.fit(
        X_train,
        y_train,
    )

    # 18. Predictions and evaluation results are calculated
    row, matrix = evaluate_classifier(
        model=model,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        classifier="SVM",
        partition=0,
        condition="clean",
        family="clean",
        severity="",
        pca_dim=None,
        hyperparams={"verification": True},
        fit_seconds=0.25,
    )

    checks["Result columns follow the required schema"] = (
        list(row) == RESULT_COLUMNS
    )

    checks["Experiment metadata are correct"] = (
        row["arm"] == "X"
        and row["extractor"] == "xlsr_300m"
        and row["partition"] == 0
        and row["condition"] == "clean"
    )

    # 19. Accuracy and macro-F1 are checked analytically
    checks["Validation accuracy is correct"] = (
        np.isclose(
            row["val_accuracy"],
            1 / 6,
        )
    )

    checks["Test accuracy is correct"] = (
        np.isclose(
            row["test_accuracy"],
            1 / 6,
        )
    )

    checks["Test macro-F1 is correct"] = (
        np.isclose(
            row["test_macro_f1"],
            1 / 21,
        )
    )

    # 20. Per-class F1 scores are checked in fixed order
    class_scores = json.loads(
        row["test_f1_per_class_json"]
    )

    checks["Per-class F1 follows the fixed emotion order"] = (
        list(class_scores) == list(EMOTIONS)
    )

    checks["Unpredicted classes receive zero F1"] = (
        np.isclose(class_scores["ANG"], 2 / 7)
        and all(
            class_scores[emotion] == 0.0
            for emotion in EMOTIONS
            if emotion != "ANG"
        )
    )

    # 21. The confusion matrix is validated
    checks["Confusion matrix has six rows and columns"] = (
        matrix.shape == (6, 6)
        and matrix.dtype == np.int32
    )

    checks["Confusion matrix uses the correct class order"] = (
        np.array_equal(
            matrix[:, 0],
            np.full(6, 2),
        )
        and np.count_nonzero(matrix[:, 1:]) == 0
        and matrix.sum() == len(y_test)
    )

    # 22. The complete result record is validated
    record_valid = True

    try:
        validate_result_record(row, matrix)

    except Exception:
        record_valid = False

    checks["Result record passes schema validation"] = (
        record_valid
    )

    checks["No-PCA is represented by an empty CSV field"] = (
        row["pca_dim"] == ""
    )

    checks["Hyperparameters are valid JSON"] = (
        json.loads(row["hyperparams_json"])
        == {"verification": True}
    )

    # 23. CSV and confusion-matrix persistence are tested temporarily
    with tempfile.TemporaryDirectory() as temporary_dir:

        results_dir = Path(temporary_dir) / "results"

        recorder = ResultRecorder(results_dir)

        matrix_file = recorder.append(
            row,
            matrix,
        )

        checks["Confusion matrix is saved correctly"] = (
            matrix_file.is_file()
            and np.array_equal(
                np.load(
                    matrix_file,
                    allow_pickle=False,
                ),
                matrix,
            )
        )

        with recorder.csv_file.open(
            "r",
            encoding="utf-8",
            newline="",
        ) as file:

            reader = csv.DictReader(file)
            saved_rows = list(reader)

            csv_valid = (
                reader.fieldnames == RESULT_COLUMNS
                and len(saved_rows) == 1
                and saved_rows[0]["arm"] == "X"
                and saved_rows[0]["pca_dim"] == ""
                and saved_rows[0]["condition"] == "clean"
            )

        checks["Result CSV round-trip is valid"] = (
            csv_valid
        )

        # 24. Duplicate evaluations are rejected
        duplicate_rejected = False

        try:
            recorder.append(
                row,
                matrix,
            )

        except ValueError:
            duplicate_rejected = True

        checks["Duplicate result keys are rejected"] = (
            duplicate_rejected
        )

        # 25. Identity is saved as a separate evaluation condition
        identity_row = row.copy()

        identity_row["condition"] = "identity"
        identity_row["family"] = "identity"

        identity_matrix_file = recorder.append(
            identity_row,
            matrix,
        )

        checks["Identity uses a distinct result key"] = (
            identity_matrix_file.is_file()
            and len(recorder.recorded_keys) == 2
        )

        # 26. Existing results are detected after recorder reopening
        reopened = ResultRecorder(results_dir)

        checks["Existing results are detected after reopening"] = (
            len(reopened.recorded_keys) == 2
        )

        # 27. An interrupted matrix-first write is simulated
        recovery_dir = Path(temporary_dir) / "recovery_results"

        orphaned_matrix = (
            recovery_dir
            / "confusions"
            / "svm"
            / "p000"
            / "clean.npy"
        )

        orphaned_matrix.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # An invalid matrix represents a previous incomplete write.
        # No corresponding result CSV is created.
        np.save(
            orphaned_matrix,
            np.full(
                (6, 6),
                -1,
                dtype=np.int32,
            ),
            allow_pickle=False,
        )

        checks["Orphaned confusion matrix is created"] = (
            orphaned_matrix.is_file()
            and not (
                recovery_dir / "mismatched_results.csv"
            ).exists()
        )

        # 28. The recorder is reopened after the simulated interruption
        recovery_recorder = ResultRecorder(
            recovery_dir
        )

        checks["Missing CSV result is detected"] = (
            len(recovery_recorder.recorded_keys) == 0
        )

        # 29. The interrupted evaluation is recorded again
        recovered_matrix_file = recovery_recorder.append(
            row,
            matrix,
        )

        checks["Orphaned matrix is safely replaced"] = (
            recovered_matrix_file == orphaned_matrix
            and recovered_matrix_file.is_file()
            and np.array_equal(
                np.load(
                    recovered_matrix_file,
                    allow_pickle=False,
                ),
                matrix,
            )
        )

        # 30. The recovered CSV result is validated
        with recovery_recorder.csv_file.open(
            "r",
            encoding="utf-8",
            newline="",
        ) as file:

            recovery_reader = csv.DictReader(file)
            recovered_rows = list(recovery_reader)

        checks["Recovered CSV contains exactly one result"] = (
            len(recovered_rows) == 1
            and recovered_rows[0]["classifier"] == "SVM"
            and recovered_rows[0]["partition"] == "0"
            and recovered_rows[0]["condition"] == "clean"
        )

        # 31. Duplicate recording is rejected after recovery
        reopened_recovery = ResultRecorder(
            recovery_dir
        )

        recovered_duplicate_rejected = False

        try:
            reopened_recovery.append(
                row,
                matrix,
            )

        except ValueError:
            recovered_duplicate_rejected = True

        checks["Recovered evaluation cannot be duplicated"] = (
            recovered_duplicate_rejected
            and len(reopened_recovery.recorded_keys) == 1
        )

    # 32. Invalid reference labels are rejected
    invalid_labels_rejected = False

    try:
        calculate_metrics(
            ["UNKNOWN"],
            ["ANG"],
        )

    except ValueError:
        invalid_labels_rejected = True

    checks["Unknown emotion labels are rejected"] = (
        invalid_labels_rejected
    )

    # 33. Prediction length mismatches are rejected
    invalid_lengths_rejected = False

    try:
        calculate_metrics(
            ["ANG", "DIS"],
            ["ANG"],
        )

    except ValueError:
        invalid_lengths_rejected = True

    checks["Prediction length mismatches are rejected"] = (
        invalid_lengths_rejected
    )

    # 34. Prediction and recording results are reported
    print("Experiment arm: X")
    print("Feature extractor:", EXTRACTOR)
    print("Emotion order:", EMOTIONS)
    print("Required CSV columns:", len(RESULT_COLUMNS))

    print()
    print("SYNTHETIC CLASSIFICATION TEST")
    print("-" * 65)

    print(f"Validation accuracy: {row['val_accuracy']:.4f}")
    print(f"Validation macro-F1: {row['val_macro_f1']:.4f}")
    print(f"Test accuracy: {row['test_accuracy']:.4f}")
    print(f"Test macro-F1: {row['test_macro_f1']:.4f}")
    print(f"Confusion matrix shape: {matrix.shape}")

    print()
    print("INTERRUPTED-WRITE RECOVERY")
    print("-" * 65)

    print("Scenario: Matrix exists without CSV result")
    print("Orphaned matrix replacement: Tested")
    print("Duplicate protection after recovery: Tested")

    # 35. Individual verification checks are reported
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

    # 36. The verification outcome is determined
    if all(checks.values()):
        print("\nTASK 5.3.8 VERIFICATION: PASSED")

    else:
        print("\nTASK 5.3.8 VERIFICATION: FAILED")
        raise SystemExit(1)


# 37. The prediction and result-recording verification is executed
if __name__ == "__main__":
    verify_result_recording()
