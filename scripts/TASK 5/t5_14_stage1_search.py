
# Stage 1 hyperparameter searches are executed separately with safe recovery.

# 1. Required libraries are imported
import argparse
import json

from pathlib import Path

import joblib

from joblib import Parallel, delayed, parallel_config

from t5_02_feature_loader import get_feature_path

from t5_08_result_recorder import EMOTIONS

from t5_11_stage1_recorder import (
    PLAN_FILE,
    RESULTS_FILE,
    Stage1Recorder,
    get_trial_key,
    load_search_plan,
)

from t5_12_stage1_preprocessing import (
    CACHE_DIR,
    MANIFEST_FILE,
    file_checksum,
    get_source_hashes,
)

from t5_13_stage1_training_worker import fit_stage1_trial


# 2. Project paths and frozen settings are defined
ROOT = Path(__file__).resolve().parents[2]

METADATA_FILE = (
    ROOT / "outputs/TASK 5/selection/stage1_search_metadata.json"
)

PARTITIONS = tuple(range(5))

EXPECTED_TOTAL_TRIALS = 2460

CLASSIFIER_TRIALS = {
    "SVM": 480,
    "k-NN": 720,
    "Random Forest": 720,
    "MLP": 540,
}

TRIALS_PER_PARTITION = {
    "SVM": 96,
    "k-NN": 144,
    "Random Forest": 144,
    "MLP": 108,
}

ACTIVITY_NUMBERS = {
    "SVM": "5.5.3",
    "k-NN": "5.5.4",
    "Random Forest": "5.5.5",
    "MLP": "5.5.6",
}

FEATURE_DIMENSIONS = 2048
PCA_DIMENSIONS = 256

DEFAULT_WORKERS = 2
PRINT_INTERVAL = 10


# 3. Command-line options are defined
def get_arguments():

    parser = argparse.ArgumentParser(
        description="Execute a resumable classifier-specific Stage 1 search."
    )

    parser.add_argument(
        "--classifier",
        required=True,
        choices=tuple(CLASSIFIER_TRIALS),
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        choices=(1, 2, 3, 4),
    )

    parser.add_argument(
        "--max-new-trials",
        type=int,
        default=None,
    )

    arguments = parser.parse_args()

    if (
        arguments.max_new_trials is not None
        and arguments.max_new_trials < 1
    ):
        parser.error(
            "--max-new-trials must be a positive integer."
        )

    return arguments


# 4. The complete frozen search definition is verified
def verify_search_definition():

    rows, keys = load_search_plan()

    if (
        len(rows) != EXPECTED_TOTAL_TRIALS
        or len(keys) != EXPECTED_TOTAL_TRIALS
    ):
        raise RuntimeError(
            "Frozen Stage 1 search plan is incomplete."
        )

    if not METADATA_FILE.is_file():
        raise FileNotFoundError(
            f"Missing Stage 1 metadata: {METADATA_FILE}"
        )

    with METADATA_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        metadata = json.load(file)

    if not (
        metadata["selection_partitions"] == list(PARTITIONS)
        and metadata["total_search_trials"] == EXPECTED_TOTAL_TRIALS
        and metadata["classifier_trial_counts"] == CLASSIFIER_TRIALS
        and metadata["selection_metric"]
        == "clean_validation_macro_f1"
        and metadata["test_data_used_for_selection"] is False
    ):
        raise RuntimeError(
            "Frozen Stage 1 metadata are inconsistent."
        )

    for classifier, expected in CLASSIFIER_TRIALS.items():

        actual = sum(
            row["classifier"] == classifier
            for row in rows
        )

        if actual != expected:
            raise RuntimeError(
                f"Incorrect planned trial count for {classifier}."
            )

    return rows, keys


# 5. Current frozen source checksums are collected
def get_common_source_hashes():

    source_files = {
        "manifest": MANIFEST_FILE,
        "clean_features": get_feature_path("clean"),
        "search_plan": PLAN_FILE,
    }

    hashes = {
        name: file_checksum(path)
        for name, path in source_files.items()
    }

    if any(value is None for value in hashes.values()):
        raise FileNotFoundError(
            "A required frozen Stage 1 source file is missing."
        )

    return hashes


# 6. A frozen preprocessing cache is loaded and validated
def load_partition_cache(partition_id, common_hashes):

    cache_file = (
        CACHE_DIR / f"p{partition_id:03d}.joblib"
    )

    if not cache_file.is_file():
        raise FileNotFoundError(
            f"Missing preprocessing cache: {cache_file}"
        )

    cache = joblib.load(
        cache_file,
        mmap_mode="r",
    )

    expected_hashes = get_source_hashes(
        partition_id,
        common_hashes,
    )

    if not (
        cache["version"] == 1
        and cache["partition"] == partition_id
        and cache["seed"] == 1000 + partition_id
        and cache["source_hashes"] == expected_hashes
    ):
        raise RuntimeError(
            f"Frozen source mismatch for p{partition_id:03d}."
        )

    n_train = len(cache["y_train"])
    n_val = len(cache["y_val"])

    dimensions_valid = (
        cache["X_train_scaled"].shape
        == (n_train, FEATURE_DIMENSIONS)
        and cache["X_val_scaled"].shape
        == (n_val, FEATURE_DIMENSIONS)
        and cache["X_train_pca256"].shape
        == (n_train, PCA_DIMENSIONS)
        and cache["X_val_pca256"].shape
        == (n_val, PCA_DIMENSIONS)
    )

    preprocessing_valid = (
        cache["scaler"].n_samples_seen_ == n_train
        and cache["scaler"].n_features_in_ == FEATURE_DIMENSIONS
        and cache["pca"].n_samples_ == n_train
        and cache["pca"].n_components_ == PCA_DIMENSIONS
    )

    labels_valid = (
        set(cache["y_train"].tolist()) == set(EMOTIONS)
        and set(cache["y_val"].tolist()) == set(EMOTIONS)
    )

    test_excluded = not any(
        key.startswith("test_")
        or key in ("X_test", "y_test", "test_idx")
        for key in cache
    )

    if not all((
        dimensions_valid,
        preprocessing_valid,
        labels_valid,
        test_excluded,
    )):
        raise RuntimeError(
            f"Invalid cached clean data for p{partition_id:03d}."
        )

    data = {
        "X_train_scaled": cache["X_train_scaled"],
        "X_val_scaled": cache["X_val_scaled"],
        "X_train_pca256": cache["X_train_pca256"],
        "X_val_pca256": cache["X_val_pca256"],
        "y_train": cache["y_train"],
        "y_val": cache["y_val"],
    }

    return data, cache_file


# 7. A function for selecting unfinished classifier trials is defined
def get_pending_trials(
    plan_rows,
    recorder,
    partition_id,
    classifier,
):

    return [
        row
        for row in plan_rows
        if row["classifier"] == classifier
        and int(row["partition"]) == partition_id
        and not recorder.is_completed(row)
    ]


# 8. Completed classifier-partition results are verified
def verify_partition_results(
    plan_rows,
    recorder,
    partition_id,
    classifier,
):

    expected_keys = {
        get_trial_key(row)
        for row in plan_rows
        if row["classifier"] == classifier
        and int(row["partition"]) == partition_id
    }

    saved_keys = {
        key
        for key in recorder.records
        if key[0] == classifier
        and key[1] == partition_id
    }

    if (
        len(expected_keys) != TRIALS_PER_PARTITION[classifier]
        or saved_keys != expected_keys
    ):
        raise RuntimeError(
            f"Incomplete {classifier} results for p{partition_id:03d}."
        )

    return True


# 9. Completed trials for one classifier are counted
def count_classifier_results(recorder, classifier):

    return sum(
        key[0] == classifier
        for key in recorder.records
    )


# 10. The selected Stage 1 classifier search is executed
def run_stage1_search():

    args = get_arguments()

    classifier = args.classifier
    activity = ACTIVITY_NUMBERS[classifier]

    expected_classifier_trials = CLASSIFIER_TRIALS[classifier]

    print()
    print(
        f"TASK {activity} - {classifier.upper()} "
        "HYPERPARAMETER SEARCH"
    )
    print("=" * 65)

    # 11. Frozen search inputs are checked
    plan_rows, planned_keys = verify_search_definition()

    common_hashes = get_common_source_hashes()

    plan_hash_before = file_checksum(PLAN_FILE)
    metadata_hash_before = file_checksum(METADATA_FILE)

    recorder = Stage1Recorder(
        RESULTS_FILE
    )

    if not set(recorder.records).issubset(planned_keys):
        raise RuntimeError(
            "Existing results contain unplanned trials."
        )

    initial_total = len(recorder.records)

    initial_classifier = count_classifier_results(
        recorder,
        classifier,
    )

    remaining_classifier = (
        expected_classifier_trials - initial_classifier
    )

    if remaining_classifier < 0:
        raise RuntimeError(
            "Saved classifier trial count exceeds the frozen plan."
        )

    new_trial_limit = (
        remaining_classifier
        if args.max_new_trials is None
        else min(
            args.max_new_trials,
            remaining_classifier,
        )
    )

    print("Classifier:", classifier)
    print("Official activity:", activity)
    print("Selection partitions: p000-p004")
    print("Planned classifier trials:", expected_classifier_trials)
    print("Previously completed for classifier:", initial_classifier)
    print("Classifier trials remaining:", remaining_classifier)
    print("New trials requested:", new_trial_limit)
    print("Parallel workers:", args.workers)
    print("Internal numerical threads per worker: 1")
    print("Selection metric: clean-validation macro-F1")
    print("Test data used: No")
    print("Result writer: Main process only")
    print("Existing results retained:", initial_total)
    print("Result path:", RESULTS_FILE.relative_to(ROOT))

    newly_completed = 0

    # 12. The five partitions are processed sequentially
    for partition_id in PARTITIONS:

        if newly_completed >= new_trial_limit:
            break

        pending_rows = get_pending_trials(
            plan_rows,
            recorder,
            partition_id,
            classifier,
        )

        if not pending_rows:

            verify_partition_results(
                plan_rows,
                recorder,
                partition_id,
                classifier,
            )

            print(
                f"p{partition_id:03d}: "
                f"All {TRIALS_PER_PARTITION[classifier]} "
                f"{classifier} trials already complete."
            )

            continue

        remaining_budget = (
            new_trial_limit - newly_completed
        )

        selected_rows = pending_rows[:remaining_budget]

        print()
        print(
            f"TRAINING {classifier.upper()} - "
            f"PARTITION p{partition_id:03d}"
        )
        print("-" * 65)

        print(
            "Previously completed in partition:",
            TRIALS_PER_PARTITION[classifier] - len(pending_rows),
        )

        print(
            "New trials in this run:",
            len(selected_rows),
        )

        # 13. The existing clean preprocessing cache is loaded
        data, cache_file = load_partition_cache(
            partition_id,
            common_hashes,
        )

        cache_hash_before = file_checksum(
            cache_file
        )

        # 14. Classifier trials are distributed across workers
        with parallel_config(
            backend="loky",
            n_jobs=args.workers,
            inner_max_num_threads=1,
        ):

            parallel = Parallel(
                batch_size=1,
                pre_dispatch="2*n_jobs",
                max_nbytes="1M",
                mmap_mode="r",
                return_as="generator_unordered",
            )

            completed_generator = parallel(
                delayed(fit_stage1_trial)(
                    row,
                    data,
                )
                for row in selected_rows
            )

            # 15. Only the main process records completed trials
            for result in completed_generator:

                if (
                    result["classifier"] != classifier
                    or int(result["partition"]) != partition_id
                    or get_trial_key(result) not in planned_keys
                ):
                    raise RuntimeError(
                        "Worker returned an incorrect trial."
                    )

                recorder.append(
                    result
                )

                newly_completed += 1

                classifier_completed = count_classifier_results(
                    recorder,
                    classifier,
                )

                if (
                    newly_completed == 1
                    or newly_completed % PRINT_INTERVAL == 0
                    or newly_completed == new_trial_limit
                ):

                    print(
                        f"{classifier}: "
                        f"{classifier_completed}"
                        f"/{expected_classifier_trials} trials"
                        f" | Overall: "
                        f"{len(recorder.records)}/{EXPECTED_TOTAL_TRIALS}"
                        f" | p{partition_id:03d}"
                        f" | F1: {result['val_macro_f1']:.4f}",
                        flush=True,
                    )

        # 16. The preprocessing cache is checked after training
        if file_checksum(cache_file) != cache_hash_before:
            raise RuntimeError(
                f"Preprocessing cache p{partition_id:03d} changed."
            )

        pending_after = get_pending_trials(
            plan_rows,
            recorder,
            partition_id,
            classifier,
        )

        if not pending_after:

            verify_partition_results(
                plan_rows,
                recorder,
                partition_id,
                classifier,
            )

            print(
                f"p{partition_id:03d}: "
                f"All {TRIALS_PER_PARTITION[classifier]} "
                f"{classifier} trials completed."
            )

        else:

            print(
                f"p{partition_id:03d}: "
                f"{len(pending_after)} {classifier} trials remaining."
            )

        del data

    # 17. All recorded results are independently reloaded
    recovered = Stage1Recorder(
        RESULTS_FILE
    )

    final_total = len(recovered.records)

    final_classifier = count_classifier_results(
        recovered,
        classifier,
    )

    if final_total != initial_total + newly_completed:
        raise RuntimeError(
            "Recovered total trial count is inconsistent."
        )

    if final_classifier != initial_classifier + newly_completed:
        raise RuntimeError(
            "Recovered classifier trial count is inconsistent."
        )

    # 18. Frozen search definitions are checked for changes
    if (
        file_checksum(PLAN_FILE) != plan_hash_before
        or file_checksum(METADATA_FILE) != metadata_hash_before
    ):
        raise RuntimeError(
            "The frozen Stage 1 search definition was modified."
        )

    # 19. The classifier search summary is reported
    remaining = (
        expected_classifier_trials - final_classifier
    )

    print()
    print("STAGE 1 CLASSIFIER SEARCH SUMMARY")
    print("-" * 65)

    print("Classifier:", classifier)
    print("Previously completed:", initial_classifier)
    print("Newly completed:", newly_completed)
    print("Classifier trials saved:", final_classifier)
    print("Classifier trials remaining:", remaining)
    print("Overall Stage 1 trials saved:", final_total)
    print("Overall Stage 1 trials planned:", EXPECTED_TOTAL_TRIALS)
    print("Pilot models retrained: 0")
    print("Test data used: No")

    # 20. The classifier-specific completion status is determined
    if remaining == 0:

        for partition_id in PARTITIONS:

            verify_partition_results(
                plan_rows,
                recovered,
                partition_id,
                classifier,
            )

        print()
        print(f"TASK {activity} VERIFICATION: PASSED")
        print(
            f"All {expected_classifier_trials} "
            f"{classifier} trials are complete."
        )

    else:

        print()
        print(f"TASK {activity} CHECKPOINT: PASSED")
        print(
            "Completed trials are saved and recoverable. "
            "Classifier search remains in progress."
        )

    print(
        "Results:",
        RESULTS_FILE.relative_to(ROOT),
    )


# 21. The selected Stage 1 classifier search is executed
if __name__ == "__main__":
    run_stage1_search()
