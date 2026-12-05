# The complete Stage 2 results are independently validated before analysis.

# 1. Required libraries are imported
import argparse
import csv
import json
import math
import os
import tempfile

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

from t5_01_partition_loader import (
    get_partition_indices,
    load_manifest,
)

from t5_02_feature_loader import (
    get_feature_path,
    load_feature_array,
    select_feature_rows,
)

from t5_08_result_recorder import (
    CLASSIFIER_FILENAMES,
    EMOTIONS,
    RESULT_COLUMNS,
    ResultRecorder,
)

from t5_20_stage2_schedule import (
    CLASSIFIER_IDS,
    file_sha256,
    load_selected_configurations,
)

from t5_21_stage2_preprocessing import STAGE2_CACHE_DIR

from t5_23_stage2_runner import (
    LOCK_FILE as STAGE2_LOCK,
    MODEL_PREFIX,
    STAGE2_DIR,
    execute_worker,
    load_schedules,
)


# 2. Project paths are defined
ROOT = Path(__file__).resolve().parents[2]

MANIFEST_FILE = ROOT / "outputs/TASK 1/manifest.csv"

PARTITION_DIR = ROOT / "outputs/TASK 2/partitions"

RESULTS_FILE = STAGE2_DIR / "mismatched_results.csv"

CONFUSION_DIR = STAGE2_DIR / "confusions"

VALIDATION_DIR = ROOT / "outputs/TASK 5/validation"

SUMMARY_JSON = VALIDATION_DIR / "final_validation_summary.json"

SUMMARY_MD = VALIDATION_DIR / "final_validation_summary.md"


# 3. Frozen validation settings are defined
EXPECTED_MODELS = 400
EXPECTED_EVALUATIONS = 10800
EXPECTED_PARTITIONS = 100
CONDITIONS_PER_MODEL = 27

REPRODUCIBILITY_PARTITION = 37

TOLERANCE = 1e-9

METRIC_COLUMNS = (
    "val_accuracy",
    "val_macro_f1",
    "test_accuracy",
    "test_macro_f1",
)


# 4. Command-line options are defined
def get_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--skip-reproducibility",
        action="store_true",
        help="Skips the four retraining checks of Task 5.7.8.",
    )

    return parser.parse_args()


# 5. Results, keys and confusion matrices are loaded
def load_results():

    with RESULTS_FILE.open("r", encoding="utf-8", newline="") as file:

        reader = csv.DictReader(file)

        if tuple(reader.fieldnames or ()) != tuple(RESULT_COLUMNS):
            raise RuntimeError("Stage 2 result columns are incorrect.")

        return list(reader)


def result_key(row):

    return (
        row["classifier"],
        int(row["partition"]),
        row["condition"],
    )


def matrix_path(row):

    return (
        CONFUSION_DIR
        / CLASSIFIER_FILENAMES[row["classifier"]]
        / f"p{int(row['partition']):03d}"
        / f"{row['condition']}.npy"
    )


def load_matrices(rows):

    matrices = {}
    missing = []

    for row in rows:

        path = matrix_path(row)

        if path.is_file():
            matrices[result_key(row)] = np.load(path, allow_pickle=False)

        else:
            missing.append(result_key(row))

    return matrices, missing


# 6. Task 5.7.1: output completeness is verified
def check_completeness(rows, matrices, missing_matrices):

    per_model = Counter(
        (row["classifier"], int(row["partition"]))
        for row in rows
    )

    passed = (
        len(rows) == EXPECTED_EVALUATIONS
        and len(per_model) == EXPECTED_MODELS
        and all(
            count == CONDITIONS_PER_MODEL
            for count in per_model.values()
        )
        and not missing_matrices
        and len(matrices) == EXPECTED_EVALUATIONS
    )

    detail = (
        f"{len(rows)}/{EXPECTED_EVALUATIONS} rows, "
        f"{len(per_model)}/{EXPECTED_MODELS} models, "
        f"{len(matrices)} confusion matrices, "
        f"{len(missing_matrices)} missing"
    )

    return passed, detail


# 7. Task 5.7.2: result uniqueness is verified
def check_uniqueness(rows, scheduled_keys):

    keys = [result_key(row) for row in rows]

    unique = set(keys)

    duplicates = len(keys) - len(unique)
    missing = len(scheduled_keys - unique)
    extra = len(unique - scheduled_keys)

    # 7.1 Every row carries the frozen arm and extractor labels
    labels_valid = all(
        row["arm"] == "X"
        and row["extractor"] == "xlsr_300m"
        for row in rows
    )

    passed = (
        duplicates == 0
        and missing == 0
        and extra == 0
        and labels_valid
    )

    detail = (
        f"{duplicates} duplicates, {missing} missing, "
        f"{extra} unscheduled, arm/extractor labels "
        f"{'valid' if labels_valid else 'invalid'}"
    )

    return passed, detail


# 8. Task 5.7.3: partition and label alignment is verified
def check_alignment(rows, matrices, models):

    speaker_ids, labels = load_manifest()

    expected_support = {}
    size_errors = 0

    # 8.1 True test-class counts are reconstructed from the manifest
    for partition_id in range(EXPECTED_PARTITIONS):

        indices = get_partition_indices(partition_id, speaker_ids)

        test_labels = labels[indices.test_idx]

        expected_support[partition_id] = np.asarray([
            int(np.sum(test_labels == emotion))
            for emotion in EMOTIONS
        ])

    for model_row in models.values():

        partition_id = int(model_row["partition"])

        if int(model_row["n_test"]) != expected_support[partition_id].sum():
            size_errors += 1

    # 8.2 Each confusion matrix must match its partition's true counts
    support_errors = sum(
        1
        for row in rows
        if not np.array_equal(
            matrices[result_key(row)].sum(axis=1),
            expected_support[int(row["partition"])],
        )
    )

    passed = support_errors == 0 and size_errors == 0

    detail = (
        f"{support_errors} matrices with incorrect class support, "
        f"{size_errors} models with incorrect test size"
    )

    return passed, detail


# 9. Task 5.7.4: preprocessing isolation is verified
def check_preprocessing():

    speaker_ids, _ = load_manifest()

    clean = load_feature_array("clean")

    common_hashes = {
        "manifest": file_sha256(MANIFEST_FILE),
        "clean_features": file_sha256(get_feature_path("clean")),
    }

    errors = []

    for partition_id in range(EXPECTED_PARTITIONS):

        cache_file = STAGE2_CACHE_DIR / f"p{partition_id:03d}.joblib"

        if not cache_file.is_file():
            errors.append(f"p{partition_id:03d}: missing cache")
            continue

        cache = joblib.load(cache_file)

        indices = get_partition_indices(partition_id, speaker_ids)

        n_train = len(indices.train_idx)

        expected_hashes = {
            **common_hashes,
            "partition": file_sha256(
                PARTITION_DIR / f"p{partition_id:03d}.json"
            ),
        }

        scaler = cache["scaler"]
        pca = cache["pca"]

        # 9.1 Transformers must be fitted on exactly the clean training rows
        if not (
            cache["partition"] == partition_id
            and cache["seed"] == 1000 + partition_id
            and cache["source_hashes"] == expected_hashes
            and scaler.n_samples_seen_ == n_train
            and pca.n_samples_ == n_train
            and pca.n_components_ == 256
        ):
            errors.append(f"p{partition_id:03d}: metadata mismatch")
            continue

        # 9.2 Scaler means must equal the clean training means
        training_mean = np.mean(
            select_feature_rows(clean, indices.train_idx),
            axis=0,
            dtype=np.float64,
        )

        if not np.allclose(
            scaler.mean_,
            training_mean,
            rtol=1e-10,
            atol=1e-7,
        ):
            errors.append(f"p{partition_id:03d}: scaler mean mismatch")

    passed = not errors

    detail = (
        f"{EXPECTED_PARTITIONS - len(errors)}/{EXPECTED_PARTITIONS} "
        f"partitions verified"
        + (f"; first issue: {errors[0]}" if errors else "")
    )

    return passed, detail


# 10. Task 5.7.5: configuration consistency is verified
def check_configurations(rows, scheduled_rows):

    selected = load_selected_configurations()

    errors = 0

    model_values = defaultdict(set)

    for row in rows:

        configuration = selected[row["classifier"]]

        expected_pca = (
            ""
            if configuration["pca_dim"] is None
            else str(configuration["pca_dim"])
        )

        expected_parameters = json.loads(
            json.dumps(configuration["hyperparameters"])
        )

        scheduled = scheduled_rows[result_key(row)]

        # 10.1 Every row must use the exported Stage 1 configuration
        if (
            row["pca_dim"] != expected_pca
            or json.loads(row["hyperparams_json"]) != expected_parameters
            or row["family"] != scheduled["family"]
            or row["severity"] != scheduled["severity"]
        ):
            errors += 1

        # 10.2 All 27 rows of a model must share one fit and validation
        model_values[
            (row["classifier"], int(row["partition"]))
        ].add(
            (row["fit_seconds"], row["val_accuracy"], row["val_macro_f1"])
        )

    inconsistent_models = sum(
        1
        for values in model_values.values()
        if len(values) != 1
    )

    passed = errors == 0 and inconsistent_models == 0

    detail = (
        f"{errors} rows deviate from the selected configuration, "
        f"{inconsistent_models} models with inconsistent fit records"
    )

    return passed, detail


# 11. Task 5.7.6: numerical and metric integrity is verified
def recompute_metrics(matrix):

    total = matrix.sum()

    true_counts = matrix.sum(axis=1)
    predicted_counts = matrix.sum(axis=0)

    denominators = true_counts + predicted_counts

    per_class = np.divide(
        2 * np.diag(matrix),
        denominators,
        out=np.zeros(len(EMOTIONS), dtype=np.float64),
        where=denominators != 0,
    )

    return np.trace(matrix) / total, per_class, float(np.mean(per_class))


def check_metrics(rows, matrices):

    errors = 0

    for row in rows:

        matrix = matrices[result_key(row)]

        # 11.1 Matrices must be non-negative 6x6 integer counts
        if (
            matrix.shape != (6, 6)
            or not np.issubdtype(matrix.dtype, np.integer)
            or np.any(matrix < 0)
        ):
            errors += 1
            continue

        accuracy, per_class, macro_f1 = recompute_metrics(matrix)

        recorded_per_class = json.loads(row["test_f1_per_class_json"])

        values = [float(row[column]) for column in METRIC_COLUMNS]

        # 11.2 Recorded metrics must equal metrics recomputed from matrices
        if not (
            all(math.isfinite(value) and 0 <= value <= 1 for value in values)
            and list(recorded_per_class) == list(EMOTIONS)
            and math.isclose(accuracy, float(row["test_accuracy"]), abs_tol=TOLERANCE)
            and math.isclose(macro_f1, float(row["test_macro_f1"]), abs_tol=TOLERANCE)
            and np.allclose(
                per_class,
                [recorded_per_class[emotion] for emotion in EMOTIONS],
                rtol=0,
                atol=TOLERANCE,
            )
            and math.isfinite(float(row["fit_seconds"]))
            and float(row["fit_seconds"]) >= 0
        ):
            errors += 1

    passed = errors == 0

    detail = f"{len(rows) - errors}/{len(rows)} rows reproduce from their matrices"

    return passed, detail


# 12. Task 5.7.7: clean-identity consistency is verified
def check_identity(rows, matrices):

    by_key = {result_key(row): row for row in rows}

    models = {
        (row["classifier"], int(row["partition"]))
        for row in rows
    }

    mismatches = 0

    for classifier, partition_id in models:

        clean_key = (classifier, partition_id, "clean")
        identity_key = (classifier, partition_id, "identity")

        clean = by_key.get(clean_key)
        identity = by_key.get(identity_key)

        if (
            clean is None
            or identity is None
            or clean["test_accuracy"] != identity["test_accuracy"]
            or clean["test_macro_f1"] != identity["test_macro_f1"]
            or clean["test_f1_per_class_json"]
            != identity["test_f1_per_class_json"]
            or not np.array_equal(
                matrices[clean_key],
                matrices[identity_key],
            )
        ):
            mismatches += 1

    passed = mismatches == 0

    detail = f"{len(models) - mismatches}/{len(models)} models with identical clean and identity results"

    return passed, detail


# 13. Task 5.7.8: reproducibility and recovery are verified
def check_recovery(results_hash_before):

    first = ResultRecorder(STAGE2_DIR)
    second = ResultRecorder(STAGE2_DIR)

    leftovers = list(STAGE2_DIR.rglob("*.tmp"))

    passed = (
        first.recorded_keys == second.recorded_keys
        and len(first.recorded_keys) == EXPECTED_EVALUATIONS
        and not leftovers
        and not STAGE2_LOCK.exists()
        and file_sha256(RESULTS_FILE) == results_hash_before
    )

    detail = (
        f"{len(first.recorded_keys)} keys recovered twice, "
        f"{len(leftovers)} temporary files, results file unchanged"
    )

    return passed, detail


def check_reproducibility(rows, matrices):

    by_key = {result_key(row): row for row in rows}

    errors = []

    for classifier, classifier_id in CLASSIFIER_IDS.items():

        model_id = f"{classifier_id}_p{REPRODUCIBILITY_PARTITION:03d}"

        print(f"Retraining {model_id} from scratch...", flush=True)

        # 13.1 The model is retrained by the same isolated worker code
        outcome = execute_worker(
            ["--action", "worker-model", "--model-id", model_id],
            7200,
            MODEL_PREFIX,
        )

        if outcome["status"] != "SUCCESS":
            errors.append(f"{model_id}: {outcome['status']}")
            continue

        payload = outcome["payload"]

        # 13.2 All 27 retrained results must match the recorded results
        for row, matrix in zip(payload["rows"], payload["matrices"]):

            key = result_key(row)
            saved = by_key[key]

            if not (
                all(
                    math.isclose(
                        float(row[column]),
                        float(saved[column]),
                        abs_tol=1e-12,
                    )
                    for column in METRIC_COLUMNS
                )
                and np.array_equal(
                    np.asarray(matrix, dtype=np.int32),
                    matrices[key],
                )
            ):
                errors.append(f"{model_id}: {row['condition']} differs")
                break

    passed = not errors

    detail = (
        f"{len(CLASSIFIER_IDS) - len(errors)}/{len(CLASSIFIER_IDS)} "
        f"retrained models (p{REPRODUCIBILITY_PARTITION:03d}) reproduce exactly"
        + (f"; first issue: {errors[0]}" if errors else "")
    )

    return passed, detail


# 14. Task 5.7.9: validation results are recorded atomically
def write_atomic(path, text):

    path.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        suffix=".tmp",
    )

    try:

        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(text)

        os.replace(temporary_name, path)

    finally:

        if Path(temporary_name).exists():
            Path(temporary_name).unlink()


def record_summary(checks, results_hash):

    status = "PASSED" if all(c["passed"] for c in checks.values()) else "FAILED"

    summary = {
        "activity": "5.7",
        "status": status,
        "validated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "results_file": str(RESULTS_FILE.relative_to(ROOT)),
        "results_sha256": results_hash,
        "checks": checks,
    }

    write_atomic(
        SUMMARY_JSON,
        json.dumps(summary, indent=2) + "\n",
    )

    lines = [
        "# Task 5.7 — Final Results Validation",
        "",
        f"**Status:** {status}  ",
        f"**Validated:** {summary['validated_at']}  ",
        f"**Results file:** `{summary['results_file']}`  ",
        f"**SHA-256:** `{results_hash}`",
        "",
        "| Item | Check | Result | Detail |",
        "|---|---|---|---|",
    ]

    for name, check in checks.items():

        item, title = name.split(" ", 1)

        lines.append(
            f"| {item} | {title} | "
            f"{'PASS' if check['passed'] else 'FAIL'} | {check['detail']} |"
        )

    write_atomic(SUMMARY_MD, "\n".join(lines) + "\n")

    return status


# 15. The complete validation is executed
def main():

    arguments = get_arguments()

    print("\nTASK 5.7 - FINAL RESULTS VALIDATION")
    print("=" * 65)

    if STAGE2_LOCK.exists():
        raise RuntimeError("The Stage 2 supervisor is still running.")

    results_hash = file_sha256(RESULTS_FILE)

    # 15.1 Inputs are loaded once
    models, evaluations = load_schedules()

    scheduled_rows = {
        (
            models[model_id]["classifier"],
            int(models[model_id]["partition"]),
            row["condition"],
        ): row
        for model_id in models
        for row in evaluations[model_id]
    }

    rows = load_results()

    matrices, missing_matrices = load_matrices(rows)

    checks = {}

    def run(name, function, *inputs):

        passed, detail = function(*inputs)

        checks[name] = {"passed": bool(passed), "detail": detail}

        print(f"{'PASS' if passed else 'FAIL':<6} {name} | {detail}", flush=True)

        return passed

    # 15.2 Completeness gates the remaining checks
    if not run(
        "5.7.1 Output completeness",
        check_completeness,
        rows,
        matrices,
        missing_matrices,
    ):
        record_summary(checks, results_hash)
        print("\nTASK 5.7 VERIFICATION: FAILED")
        raise SystemExit(1)

    run("5.7.2 Result uniqueness", check_uniqueness, rows, set(scheduled_rows))
    run("5.7.3 Partition and label alignment", check_alignment, rows, matrices, models)
    run("5.7.4 Preprocessing isolation", check_preprocessing)
    run("5.7.5 Configuration consistency", check_configurations, rows, scheduled_rows)
    run("5.7.6 Numerical and metric integrity", check_metrics, rows, matrices)
    run("5.7.7 Clean-identity consistency", check_identity, rows, matrices)
    run("5.7.8a Recovery", check_recovery, results_hash)

    if not arguments.skip_reproducibility:
        run("5.7.8b Reproducibility", check_reproducibility, rows, matrices)

    # 15.3 The final validation record is saved
    status = record_summary(checks, results_hash)

    print("-" * 65)
    print(f"Checks passed: {sum(c['passed'] for c in checks.values())}/{len(checks)}")
    print(f"Summary: {SUMMARY_MD.relative_to(ROOT)}")
    print(f"\nTASK 5.7 VERIFICATION: {status}")

    if status != "PASSED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()