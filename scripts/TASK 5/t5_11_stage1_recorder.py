# Stage 1 validation results are recorded safely and without duplicate trials.

# 1. Required libraries are imported
import csv
import hashlib
import io
import json
import math
import os
import tempfile

from pathlib import Path


# 2. Project paths and output columns are defined
ROOT = Path(__file__).resolve().parents[2]

SELECTION_DIR = ROOT / "outputs/TASK 5/selection"

PLAN_FILE = SELECTION_DIR / "stage1_search_plan.csv"
RESULTS_FILE = SELECTION_DIR / "stage1_validation_results.csv"

PLAN_COLUMNS = (
    "classifier",
    "partition",
    "seed",
    "pca_dim",
    "hyperparams_json",
)

RESULT_COLUMNS = (
    *PLAN_COLUMNS,
    "val_accuracy",
    "val_macro_f1",
    "fit_seconds",
    "best_epoch",
    "epochs_trained",
)

EXPECTED_TRIALS = 2460

CLASSIFIERS = (
    "SVM",
    "k-NN",
    "Random Forest",
    "MLP",
)


# 3. A function for normalizing hyperparameters is defined
def normalize_parameters(value):

    parameters = (
        json.loads(value)
        if isinstance(value, str)
        else value
    )

    if not isinstance(parameters, dict):
        raise ValueError(
            "Hyperparameters must be a JSON object."
        )

    return json.dumps(
        parameters,
        sort_keys=True,
        separators=(",", ":"),
    )


# 4. A function for normalizing PCA dimensions is defined
def normalize_pca(value):

    if value is None or value == "":
        return ""

    if isinstance(value, bool):
        raise ValueError("Invalid PCA dimension.")

    dimension = int(value)

    if str(value) != str(dimension):
        raise ValueError("Invalid PCA dimension.")

    if dimension not in (16, 32, 64, 128, 256):
        raise ValueError(
            "PCA dimension is outside the approved grid."
        )

    return str(dimension)


# 5. A function for identifying a unique search trial is defined
def get_trial_key(row):

    return (
        str(row["classifier"]),
        int(row["partition"]),
        normalize_pca(row["pca_dim"]),
        normalize_parameters(row["hyperparams_json"]),
    )


# 6. A function for reading the frozen search plan is defined
def load_search_plan():

    if not PLAN_FILE.is_file():
        raise FileNotFoundError(
            f"Stage 1 search plan is missing: {PLAN_FILE}"
        )

    with PLAN_FILE.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        if tuple(reader.fieldnames or ()) != PLAN_COLUMNS:
            raise ValueError(
                "Stage 1 search plan columns are incorrect."
            )

        rows = list(reader)

    if len(rows) != EXPECTED_TRIALS:
        raise ValueError(
            "Stage 1 search plan must contain 2460 trials."
        )

    keys = set()

    for row in rows:

        key = get_trial_key(row)

        if key in keys:
            raise ValueError(
                "Duplicate trial found in frozen search plan."
            )

        if (
            row["classifier"] not in CLASSIFIERS
            or int(row["partition"]) not in range(5)
            or int(row["seed"]) != 1000 + int(row["partition"])
        ):
            raise ValueError(
                "Invalid frozen search plan metadata."
            )

        keys.add(key)

    return rows, keys


# 7. A function for validating numerical scores is defined
def normalize_score(value, field, minimum, maximum=None):

    number = float(value)

    if not math.isfinite(number):
        raise ValueError(
            f"{field} must be finite."
        )

    if number < minimum:
        raise ValueError(
            f"{field} is below its valid range."
        )

    if maximum is not None and number > maximum:
        raise ValueError(
            f"{field} exceeds its valid range."
        )

    return repr(number)


# 8. A function for validating an individual result is defined
def normalize_result(row, planned_keys):

    if set(row) != set(RESULT_COLUMNS):
        raise ValueError(
            "Stage 1 result has incorrect columns."
        )

    key = get_trial_key(row)

    if key not in planned_keys:
        raise ValueError(
            "Result is not part of the frozen Stage 1 plan."
        )

    classifier, partition, dimension, parameters = key

    if int(row["seed"]) != 1000 + partition:
        raise ValueError(
            "Result seed does not match the frozen partition."
        )

    accuracy = normalize_score(
        row["val_accuracy"],
        "Validation accuracy",
        0.0,
        1.0,
    )

    macro_f1 = normalize_score(
        row["val_macro_f1"],
        "Validation macro-F1",
        0.0,
        1.0,
    )

    fit_seconds = normalize_score(
        row["fit_seconds"],
        "Fit duration",
        0.0,
    )

    best_epoch = row["best_epoch"]
    epochs_trained = row["epochs_trained"]

    if classifier == "MLP":

        if (
            best_epoch is None
            or best_epoch == ""
            or epochs_trained is None
            or epochs_trained == ""
        ):
            raise ValueError(
                "MLP early-stopping metadata are required."
            )

        best_epoch = int(best_epoch)
        epochs_trained = int(epochs_trained)

        if not (
            1 <= best_epoch <= epochs_trained <= 300
        ):
            raise ValueError(
                "Invalid MLP early-stopping epoch metadata."
            )

    else:

        if best_epoch not in ("", None):
            raise ValueError(
                "Non-MLP classifiers must not store best_epoch."
            )

        if epochs_trained not in ("", None):
            raise ValueError(
                "Non-MLP classifiers must not store epochs_trained."
            )

        best_epoch = ""
        epochs_trained = ""

    return {
        "classifier": classifier,
        "partition": str(partition),
        "seed": str(1000 + partition),
        "pca_dim": dimension,
        "hyperparams_json": parameters,
        "val_accuracy": accuracy,
        "val_macro_f1": macro_f1,
        "fit_seconds": fit_seconds,
        "best_epoch": str(best_epoch),
        "epochs_trained": str(epochs_trained),
    }


# 9. A class for recording Stage 1 validation results is defined
class Stage1Recorder:

    def __init__(self, path=RESULTS_FILE):

        self.path = Path(path)

        self.plan_rows, self.planned_keys = load_search_plan()

        self.plan_order = {
            get_trial_key(row): position
            for position, row in enumerate(self.plan_rows)
        }

        self.records = {}

        if self.path.is_file():
            self._load_existing()

    # 10. Previously saved results are checked during recovery
    def _load_existing(self):

        with self.path.open(
            "r",
            encoding="utf-8",
            newline="",
        ) as file:

            reader = csv.DictReader(file)

            if tuple(reader.fieldnames or ()) != RESULT_COLUMNS:
                raise ValueError(
                    "Saved Stage 1 result columns are incorrect."
                )

            for raw_row in reader:

                row = normalize_result(
                    raw_row,
                    self.planned_keys,
                )

                key = get_trial_key(row)

                if key in self.records:
                    raise ValueError(
                        "Duplicate result found during recovery."
                    )

                self.records[key] = row

    # 11. Previously completed trials are identified
    def is_completed(self, planned_row):

        key = get_trial_key(planned_row)

        if key not in self.planned_keys:
            raise ValueError(
                "Trial is not present in the frozen plan."
            )

        return key in self.records

    # 12. Updated results are saved atomically
    def _save(self, records):

        output = io.StringIO(newline="")

        writer = csv.DictWriter(
            output,
            fieldnames=RESULT_COLUMNS,
            lineterminator="\n",
        )

        writer.writeheader()

        ordered_keys = sorted(
            records,
            key=lambda key: self.plan_order[key],
        )

        for key in ordered_keys:
            writer.writerow(records[key])

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path = None

        try:

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                suffix=".tmp",
                dir=self.path.parent,
                delete=False,
            ) as file:

                temporary_path = Path(file.name)

                file.write(output.getvalue())
                file.flush()
                os.fsync(file.fileno())

            os.replace(
                temporary_path,
                self.path,
            )

        finally:

            if (
                temporary_path is not None
                and temporary_path.exists()
            ):
                temporary_path.unlink()

    # 13. A completed validation trial is recorded
    def append(self, result):

        row = normalize_result(
            result,
            self.planned_keys,
        )

        key = get_trial_key(row)

        if key in self.records:
            raise ValueError(
                "This Stage 1 trial has already been recorded."
            )

        updated = dict(self.records)
        updated[key] = row

        self._save(updated)

        self.records = updated

        return len(self.records)

    # 14. The number of completed and remaining trials is reported
    def get_progress(self):

        completed = len(self.records)

        return {
            "completed": completed,
            "remaining": EXPECTED_TRIALS - completed,
            "total": EXPECTED_TRIALS,
        }


# 15. A function for creating verification-only example results is defined
def make_example_result(
    planned_row,
    accuracy,
    macro_f1,
    best_epoch="",
    epochs_trained="",
):

    return {
        **planned_row,
        "val_accuracy": accuracy,
        "val_macro_f1": macro_f1,
        "fit_seconds": 1.5,
        "best_epoch": best_epoch,
        "epochs_trained": epochs_trained,
    }


# 16. A function for confirming rejected invalid results is defined
def rejects_result(recorder, row):

    try:
        recorder.append(row)

    except ValueError:
        return True

    return False


# 17. A function for calculating a file checksum is defined
def file_checksum(path):

    if not path.is_file():
        return None

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# 18. The Stage 1 result recorder is independently verified
def verify_stage1_recorder():

    print("\nTASK 5.5.2 - STAGE 1 RESULT RECORDER VERIFICATION")
    print("=" * 65)

    checks = {}

    original_plan_hash = file_checksum(PLAN_FILE)
    original_results_hash = file_checksum(RESULTS_FILE)

    plan_rows, planned_keys = load_search_plan()

    checks["Frozen search plan contains 2460 trials"] = (
        len(plan_rows) == EXPECTED_TRIALS
    )

    checks["All frozen search keys are unique"] = (
        len(planned_keys) == EXPECTED_TRIALS
    )

    checks["All four classifier families are represented"] = (
        set(row["classifier"] for row in plan_rows)
        == set(CLASSIFIERS)
    )

    # 19. Example SVM and MLP trials are selected
    svm_plan = next(
        row for row in plan_rows
        if row["classifier"] == "SVM"
    )

    mlp_plan = next(
        row for row in plan_rows
        if row["classifier"] == "MLP"
    )

    svm_result = make_example_result(
        svm_plan,
        accuracy=0.75,
        macro_f1=0.74,
    )

    mlp_result = make_example_result(
        mlp_plan,
        accuracy=0.76,
        macro_f1=0.75,
        best_epoch=23,
        epochs_trained=38,
    )

    # 20. Recovery behavior is tested in an isolated temporary folder
    with tempfile.TemporaryDirectory() as directory:

        test_file = (
            Path(directory)
            / "stage1_validation_results.csv"
        )

        recorder = Stage1Recorder(test_file)

        checks["A new recorder starts with zero results"] = (
            recorder.get_progress()["completed"] == 0
            and recorder.get_progress()["remaining"]
            == EXPECTED_TRIALS
        )

        checks["A valid SVM result can be recorded"] = (
            recorder.append(svm_result) == 1
        )

        checks["A valid MLP result can be recorded"] = (
            recorder.append(mlp_result) == 2
        )

        # 21. Previously completed results are reloaded
        recovered = Stage1Recorder(test_file)

        checks["Both results survive recorder restart"] = (
            len(recovered.records) == 2
            and recovered.is_completed(svm_plan)
            and recovered.is_completed(mlp_plan)
        )

        checks["Recovery preserves validation metrics"] = (
            float(
                recovered.records[get_trial_key(svm_plan)][
                    "val_macro_f1"
                ]
            ) == 0.74
            and float(
                recovered.records[get_trial_key(mlp_plan)][
                    "val_macro_f1"
                ]
            ) == 0.75
        )

        # 22. Duplicate results are rejected
        checks["Duplicate completed trials are rejected"] = (
            rejects_result(
                recovered,
                svm_result,
            )
        )

        # 23. Trials outside the frozen plan are rejected
        invalid_partition = dict(svm_result)
        invalid_partition["partition"] = 99
        invalid_partition["seed"] = 1099

        checks["Unplanned partition trials are rejected"] = (
            rejects_result(
                recovered,
                invalid_partition,
            )
        )

        # 24. Invalid validation scores are rejected
        invalid_score = dict(svm_result)
        invalid_score["val_macro_f1"] = 1.5

        checks["Invalid validation metrics are rejected"] = (
            rejects_result(
                recovered,
                invalid_score,
            )
        )

        # 25. Invalid MLP early-stopping metadata are rejected
        invalid_epochs = dict(mlp_result)
        invalid_epochs["best_epoch"] = 40
        invalid_epochs["epochs_trained"] = 38

        checks["Invalid MLP epoch metadata are rejected"] = (
            rejects_result(
                recovered,
                invalid_epochs,
            )
        )

        # 26. Failed writes leave completed results unchanged
        final_recovery = Stage1Recorder(test_file)

        checks["Rejected trials do not alter saved results"] = (
            len(final_recovery.records) == 2
            and final_recovery.get_progress()["remaining"]
            == EXPECTED_TRIALS - 2
        )

    # 27. Live experiment artifacts must remain untouched
    checks["Frozen search plan remains unchanged"] = (
        file_checksum(PLAN_FILE) == original_plan_hash
    )

    checks["Live Stage 1 results remain unchanged"] = (
        file_checksum(RESULTS_FILE) == original_results_hash
    )

    checks["No test metrics are present in recorder fields"] = (
        not any(
            "test_" in field
            for field in RESULT_COLUMNS
        )
    )

    # 28. Verification results are reported
    print("Frozen plan: 2460 trials")
    print("Example results: 2")
    print("Test storage: Temporary directory")
    print("Models trained: 0")
    print("Live results modified: 0")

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

    # 29. The verification outcome is determined
    if all(checks.values()):

        print("\nTASK 5.5.2 VERIFICATION: PASSED")

    else:

        print("\nTASK 5.5.2 VERIFICATION: FAILED")
        raise SystemExit(1)


# 30. The recorder verification is executed
if __name__ == "__main__":
    verify_stage1_recorder()
