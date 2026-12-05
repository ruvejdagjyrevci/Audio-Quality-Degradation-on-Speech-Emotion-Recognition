
# Optimal Stage 1 configurations are selected from frozen validation results.

# 1. Required libraries are imported
import argparse
import csv
import hashlib
import json
import math
import os
import tempfile

from collections import Counter, defaultdict
from pathlib import Path
from statistics import pstdev

from t5_11_stage1_recorder import (
    PLAN_FILE,
    RESULTS_FILE,
    Stage1Recorder,
    get_trial_key,
    load_search_plan,
)


# 2. Project paths are defined
ROOT = Path(__file__).resolve().parents[2]

SELECTION_DIR = ROOT / "outputs/TASK 5/selection"

RANKING_FILE = SELECTION_DIR / "stage1_configuration_ranking.csv"

REPORT_FILE = SELECTION_DIR / "stage1_selection_report.json"

SUPERVISOR_LOCK = SELECTION_DIR / "stage1_supervisor.lock"


# 3. Frozen experiment requirements are defined
CLASSIFIERS = ("SVM", "k-NN", "Random Forest", "MLP")

PARTITIONS = tuple(range(5))

PCA_DIMENSIONS = ("", "16", "32", "64", "128", "256")

EXPECTED_TRIALS = 2460

EXPECTED_CONFIGURATIONS = 492

TRIAL_COUNTS = {
    "SVM": 480,
    "k-NN": 720,
    "Random Forest": 720,
    "MLP": 540,
}

CONFIGURATION_COUNTS = {
    "SVM": 96,
    "k-NN": 144,
    "Random Forest": 144,
    "MLP": 108,
}

RANKING_COLUMNS = (
    "classifier",
    "rank",
    "pca_dim",
    "hyperparams_json",
    "mean_val_macro_f1",
    "mean_val_accuracy",
    "min_val_macro_f1",
    "std_val_macro_f1",
    "partition_count",
    "partition_f1_json",
    "partition_accuracy_json",
)


# 4. Command-line options are defined
def get_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--action",
        choices=("validate-plan", "select"),
        default="validate-plan",
    )

    return parser.parse_args()


# 5. The frozen search plan is validated
def validate_search_plan():

    rows, planned_keys = load_search_plan()

    if len(rows) != EXPECTED_TRIALS:
        raise RuntimeError("Incorrect number of planned trials.")

    if len(planned_keys) != EXPECTED_TRIALS:
        raise RuntimeError("Duplicate or missing planned trial keys.")

    groups = defaultdict(dict)

    trial_counts = Counter()

    for row in rows:

        trial_key = get_trial_key(row)

        classifier = trial_key[0]

        partition_id = int(row["partition"])

        pca_dim = (
            ""
            if trial_key[2] in ("", None)
            else str(trial_key[2])
        )

        hyperparams_json = trial_key[3]

        if classifier not in CLASSIFIERS:
            raise RuntimeError("Unexpected classifier.")

        if partition_id not in PARTITIONS:
            raise RuntimeError("Unexpected partition.")

        if int(row["seed"]) != 1000 + partition_id:
            raise RuntimeError("Frozen partition seed mismatch.")

        if pca_dim not in PCA_DIMENSIONS:
            raise RuntimeError("Unexpected PCA dimension.")

        if not isinstance(json.loads(hyperparams_json), dict):
            raise RuntimeError("Invalid hyperparameter JSON.")

        group_key = (
            classifier,
            pca_dim,
            hyperparams_json,
        )

        if partition_id in groups[group_key]:
            raise RuntimeError(
                "Duplicate configuration and partition."
            )

        groups[group_key][partition_id] = trial_key

        trial_counts[classifier] += 1

    # 6. Five-partition coverage is verified
    for group_key, partition_rows in groups.items():

        if set(partition_rows) != set(PARTITIONS):
            raise RuntimeError(
                f"Incomplete partition coverage: {group_key}"
            )

    configuration_counts = Counter(
        key[0]
        for key in groups
    )

    for classifier in CLASSIFIERS:

        if trial_counts[classifier] != TRIAL_COUNTS[classifier]:
            raise RuntimeError(
                f"Incorrect trial count for {classifier}."
            )

        if (
            configuration_counts[classifier]
            != CONFIGURATION_COUNTS[classifier]
        ):
            raise RuntimeError(
                f"Incorrect configuration count for {classifier}."
            )

    if len(groups) != EXPECTED_CONFIGURATIONS:
        raise RuntimeError(
            "Incorrect total configuration count."
        )

    print("TASK 5.5.7 - FROZEN SEARCH PLAN VALIDATION")
    print("=" * 60)

    print(
        f"Planned trials: {len(rows)}/{EXPECTED_TRIALS}"
    )

    print(
        f"Unique configurations: "
        f"{len(groups)}/{EXPECTED_CONFIGURATIONS}"
    )

    for classifier in CLASSIFIERS:

        print(
            f"{classifier}: "
            f"{configuration_counts[classifier]} configurations, "
            f"{trial_counts[classifier]} trials"
        )

    print("Frozen partitions: p000-p004")
    print("Validation metric: macro-F1")
    print("Test data used: No")
    print("SEARCH PLAN VALIDATION: PASSED")

    return planned_keys, groups


# 7. A file checksum function is defined
def file_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


# 8. Validation metrics are checked
def checked_metric(value):

    metric = float(value)

    if not math.isfinite(metric):
        raise RuntimeError("Non-finite validation metric.")

    if not 0 <= metric <= 1:
        raise RuntimeError("Validation metric outside [0, 1].")

    return metric


# 9. Configuration-level validation results are calculated
def calculate_configuration_results(groups, recorder):

    configurations = defaultdict(list)

    for group_key, partition_keys in groups.items():

        classifier, pca_dim, hyperparams_json = group_key

        f1_by_partition = {}

        accuracy_by_partition = {}

        for partition_id in PARTITIONS:

            trial_key = partition_keys[partition_id]

            result = recorder.records[trial_key]

            partition_label = f"p{partition_id:03d}"

            f1_by_partition[partition_label] = checked_metric(
                result["val_macro_f1"]
            )

            accuracy_by_partition[partition_label] = checked_metric(
                result["val_accuracy"]
            )

        f1_values = list(f1_by_partition.values())

        accuracy_values = list(accuracy_by_partition.values())

        configurations[classifier].append(
            {
                "classifier": classifier,
                "rank": 0,
                "pca_dim": pca_dim,
                "hyperparams_json": hyperparams_json,
                "mean_val_macro_f1": (
                    math.fsum(f1_values) / 5
                ),
                "mean_val_accuracy": (
                    math.fsum(accuracy_values) / 5
                ),
                "min_val_macro_f1": min(f1_values),
                "std_val_macro_f1": pstdev(f1_values),
                "partition_count": 5,
                "partition_f1_json": json.dumps(
                    f1_by_partition,
                    sort_keys=True,
                ),
                "partition_accuracy_json": json.dumps(
                    accuracy_by_partition,
                    sort_keys=True,
                ),
            }
        )

    return configurations


# 10. Configurations are ranked deterministically
def rank_configurations(configurations):

    ranking = []

    winners = {}

    for classifier in CLASSIFIERS:

        candidates = configurations[classifier]

        if len(candidates) != CONFIGURATION_COUNTS[classifier]:
            raise RuntimeError(
                f"Incomplete configurations for {classifier}."
            )

        candidates.sort(
            key=lambda row: (
                -row["mean_val_macro_f1"],
                -row["mean_val_accuracy"],
                (
                    int(row["pca_dim"])
                    if row["pca_dim"]
                    else 2048
                ),
                row["hyperparams_json"],
            )
        )

        for rank, candidate in enumerate(
            candidates,
            start=1,
        ):

            candidate["rank"] = rank

            ranking.append(candidate)

        best = candidates[0]

        winners[classifier] = {
            "pca_dim": (
                int(best["pca_dim"])
                if best["pca_dim"]
                else None
            ),
            "hyperparameters": json.loads(
                best["hyperparams_json"]
            ),
            "mean_val_macro_f1": best["mean_val_macro_f1"],
            "mean_val_accuracy": best["mean_val_accuracy"],
            "std_val_macro_f1": best["std_val_macro_f1"],
            "partition_f1": json.loads(
                best["partition_f1_json"]
            ),
        }

    return ranking, winners


# 11. CSV output is written atomically
def write_ranking(rows):

    SELECTION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=SELECTION_DIR,
            suffix=".tmp",
            delete=False,
        ) as file:

            temporary_path = Path(file.name)

            writer = csv.DictWriter(
                file,
                fieldnames=RANKING_COLUMNS,
            )

            writer.writeheader()

            writer.writerows(rows)

        os.replace(
            temporary_path,
            RANKING_FILE,
        )

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()


# 12. JSON output is written atomically
def write_report(report):

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=SELECTION_DIR,
            suffix=".tmp",
            delete=False,
        ) as file:

            temporary_path = Path(file.name)

            json.dump(
                report,
                file,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )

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


# 13. Final selection is performed only after training finishes
def select_optimal_configurations():

    if SUPERVISOR_LOCK.exists():
        raise RuntimeError(
            "The Stage 1 supervisor is active. "
            "Final selection must wait until training completes."
        )

    planned_keys, groups = validate_search_plan()

    if not RESULTS_FILE.is_file():
        raise FileNotFoundError(RESULTS_FILE)

    plan_hash = file_sha256(PLAN_FILE)

    results_hash = file_sha256(RESULTS_FILE)

    recorder = Stage1Recorder(RESULTS_FILE)

    saved_keys = set(recorder.records)

    if saved_keys != set(planned_keys):
        raise RuntimeError(
            "Final selection is blocked. "
            f"Only {len(saved_keys)}/{EXPECTED_TRIALS} "
            "planned trials are saved."
        )

    # 14. All 492 configurations are aggregated and ranked
    configurations = calculate_configuration_results(
        groups,
        recorder,
    )

    ranking, winners = rank_configurations(
        configurations
    )

    if len(ranking) != EXPECTED_CONFIGURATIONS:
        raise RuntimeError(
            "The final ranking is incomplete."
        )

    # 15. Frozen input integrity is verified again
    if (
        file_sha256(PLAN_FILE) != plan_hash
        or file_sha256(RESULTS_FILE) != results_hash
    ):
        raise RuntimeError(
            "Stage 1 inputs changed during selection."
        )

    # 16. The complete ranking is saved
    write_ranking(ranking)

    report = {
        "activity": "5.5.7",
        "status": "PASSED",
        "selection_metric": "mean_clean_validation_macro_f1",
        "test_data_used": False,
        "partitions": list(PARTITIONS),
        "trials_verified": EXPECTED_TRIALS,
        "configurations_ranked": EXPECTED_CONFIGURATIONS,
        "tie_breaking": [
            "highest_mean_val_macro_f1",
            "highest_mean_val_accuracy",
            "fewest_feature_dimensions",
            "alphabetical_hyperparameters_json",
        ],
        "source_sha256": {
            "search_plan": plan_hash,
            "validation_results": results_hash,
            "ranking": file_sha256(RANKING_FILE),
        },
        "winners": winners,
    }

    # 17. The selection report is saved
    write_report(report)

    print()
    print("TASK 5.5.7 - OPTIMAL CONFIGURATION SELECTION")
    print("=" * 60)

    for classifier in CLASSIFIERS:

        winner = winners[classifier]

        print()
        print(f"Classifier: {classifier}")
        print(f"PCA: {winner['pca_dim']}")
        print(
            "Mean validation macro-F1: "
            f"{winner['mean_val_macro_f1']:.6f}"
        )
        print(
            f"Hyperparameters: {winner['hyperparameters']}"
        )

    print()
    print("Configurations ranked: 492/492")
    print("Completed trials verified: 2460/2460")
    print("Test data used: No")
    print("TASK 5.5.7: PASSED")


# 18. The selected operation is executed
def main():

    arguments = get_arguments()

    if arguments.action == "validate-plan":
        validate_search_plan()

    elif arguments.action == "select":
        select_optimal_configurations()


if __name__ == "__main__":
    main()
