# The complete Stage 1 hyperparameter search plan is prepared and validated.

# 1. Required libraries are imported
import csv
import io
import json
import os
import tempfile

from collections import Counter
from pathlib import Path

import numpy as np

from t5_01_partition_loader import (
    load_manifest,
    get_partition_indices,
)

from t5_05_pca import PCA_DIMENSIONS

from t5_06_classifier_factory import (
    get_classifier_grids,
)

from t5_08_result_recorder import EMOTIONS


# 2. Project paths and output files are defined
PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/TASK 5/selection"
)

PLAN_FILE = OUTPUT_DIR / "stage1_search_plan.csv"

METADATA_FILE = (
    OUTPUT_DIR / "stage1_search_metadata.json"
)


# 3. Frozen Stage 1 settings are defined
SELECTION_PARTITIONS = tuple(range(5))
PILOT_PARTITION = 5

EXPECTED_RECORDINGS = 7442
EXPECTED_SPEAKERS = 91

EXPECTED_SPEAKER_SPLITS = (64, 9, 18)

EXPECTED_CONFIGURATIONS = {
    "SVM": 16,
    "k-NN": 24,
    "Random Forest": 24,
    "MLP": 18,
}

EXPECTED_CLASSIFIER_TRIALS = {
    "SVM": 480,
    "k-NN": 720,
    "Random Forest": 720,
    "MLP": 540,
}

EXPECTED_CONFIGURATIONS_TOTAL = 82
EXPECTED_TRIALS = 2460

EXPECTED_PCA = (
    None,
    16,
    32,
    64,
    128,
    256,
)

PLAN_COLUMNS = [
    "classifier",
    "partition",
    "seed",
    "pca_dim",
    "hyperparams_json",
]


# 4. A function for serializing hyperparameters consistently is defined
def serialize_parameters(parameters):

    return json.dumps(
        parameters,
        sort_keys=True,
        separators=(",", ":"),
    )


# 5. A function for safely saving an unchanged search plan is defined
def save_immutable_file(path, content):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    encoded = content.encode("utf-8")

    # An existing plan must not silently change between runs.
    if path.exists():

        if path.read_bytes() != encoded:
            raise ValueError(
                f"Existing frozen search plan differs: {path}"
            )

        return

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as file:

            temporary_path = Path(file.name)

            file.write(encoded)
            file.flush()
            os.fsync(file.fileno())

        os.replace(
            temporary_path,
            path,
        )

    finally:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()


# 6. A function for creating all search configurations is defined
def create_search_rows(grids):

    rows = []

    for classifier, configurations in grids.items():

        for parameters in configurations:

            parameters_json = serialize_parameters(
                parameters
            )

            for dimension in PCA_DIMENSIONS:

                for partition in SELECTION_PARTITIONS:

                    rows.append({
                        "classifier": classifier,
                        "partition": partition,
                        "seed": 1000 + partition,
                        "pca_dim": (
                            "" if dimension is None
                            else dimension
                        ),
                        "hyperparams_json": parameters_json,
                    })

    return rows


# 7. A function for verifying and saving the search plan is defined
def verify_stage1_search_plan():

    print("\nTASK 5.5.1 - STAGE 1 SEARCH PLAN VERIFICATION")
    print("=" * 65)

    checks = {}

    # 8. The original manifest is loaded
    speaker_ids, labels = load_manifest()

    checks["Original manifest contains all recordings"] = (
        len(speaker_ids) == EXPECTED_RECORDINGS
        and len(labels) == EXPECTED_RECORDINGS
        and len(set(speaker_ids.tolist()))
        == EXPECTED_SPEAKERS
    )

    # 9. The frozen selection partitions are verified
    checks["Five planned selection partitions are defined"] = (
        SELECTION_PARTITIONS == (0, 1, 2, 3, 4)
    )

    checks["Pilot partition is excluded from selection"] = (
        PILOT_PARTITION not in SELECTION_PARTITIONS
    )

    partition_metadata = []

    seeds_valid = True
    speakers_valid = True
    rows_valid = True
    emotions_valid = True

    for partition_id in SELECTION_PARTITIONS:

        partition = get_partition_indices(
            partition_id,
            speaker_ids,
        )

        splits = (
            partition.train_idx,
            partition.val_idx,
            partition.test_idx,
        )

        speaker_groups = [
            set(speaker_ids[indices].tolist())
            for indices in splits
        ]

        seeds_valid &= (
            partition.seed == 1000 + partition_id
        )

        speakers_valid &= (
            tuple(
                len(group)
                for group in speaker_groups
            ) == EXPECTED_SPEAKER_SPLITS
            and not (
                speaker_groups[0] & speaker_groups[1]
            )
            and not (
                speaker_groups[0] & speaker_groups[2]
            )
            and not (
                speaker_groups[1] & speaker_groups[2]
            )
        )

        combined_indices = np.concatenate(
            splits
        )

        rows_valid &= np.array_equal(
            np.sort(combined_indices),
            np.arange(EXPECTED_RECORDINGS),
        )

        emotions_valid &= (
            set(labels[partition.train_idx].tolist())
            == set(EMOTIONS)
            and set(labels[partition.val_idx].tolist())
            == set(EMOTIONS)
        )

        partition_metadata.append({
            "partition": partition_id,
            "seed": partition.seed,
            "train_recordings": len(partition.train_idx),
            "val_recordings": len(partition.val_idx),
            "test_recordings": len(partition.test_idx),
            "train_speakers": len(speaker_groups[0]),
            "val_speakers": len(speaker_groups[1]),
            "test_speakers": len(speaker_groups[2]),
        })

    checks["All frozen selection seeds are correct"] = (
        seeds_valid
    )

    checks["Speaker splits are disjoint and correctly sized"] = (
        speakers_valid
    )

    checks["All partition rows are assigned exactly once"] = (
        rows_valid
    )

    checks["All six emotions occur in training and validation"] = (
        emotions_valid
    )

    # 10. The approved classifier grids are loaded
    grids = get_classifier_grids()

    grid_counts = {
        classifier: len(configurations)
        for classifier, configurations in grids.items()
    }

    checks["Four expected classifier families are defined"] = (
        set(grids) == set(EXPECTED_CONFIGURATIONS)
    )

    checks["Individual hyperparameter grid sizes are correct"] = (
        grid_counts == EXPECTED_CONFIGURATIONS
    )

    checks["Exactly 82 classifier configurations exist"] = (
        sum(grid_counts.values())
        == EXPECTED_CONFIGURATIONS_TOTAL
    )

    # 11. Hyperparameter configurations are checked for duplicates
    configuration_keys = [
        (
            classifier,
            serialize_parameters(parameters),
        )
        for classifier, configurations in grids.items()
        for parameters in configurations
    ]

    checks["All classifier configurations are unique"] = (
        len(configuration_keys)
        == len(set(configuration_keys))
        == EXPECTED_CONFIGURATIONS_TOTAL
    )

    # 12. The six required PCA settings are verified
    checks["All six planned PCA configurations are defined"] = (
        tuple(PCA_DIMENSIONS) == EXPECTED_PCA
    )

    # 13. The complete Stage 1 trial manifest is generated
    rows = create_search_rows(
        grids
    )

    checks["Exactly 2460 training trials are planned"] = (
        len(rows) == EXPECTED_TRIALS
    )

    classifier_counts = Counter(
        row["classifier"]
        for row in rows
    )

    checks["Trial counts per classifier are correct"] = (
        dict(classifier_counts)
        == EXPECTED_CLASSIFIER_TRIALS
    )

    # 14. Every PCA configuration is represented equally
    pca_counts = Counter(
        row["pca_dim"]
        for row in rows
    )

    checks["Each PCA configuration contains 410 trials"] = (
        len(pca_counts) == 6
        and all(
            count == 410
            for count in pca_counts.values()
        )
    )

    # 15. Every frozen partition contains 492 trials
    partition_counts = Counter(
        row["partition"]
        for row in rows
    )

    checks["Each selection partition contains 492 trials"] = (
        dict(partition_counts)
        == {
            partition_id: 492
            for partition_id in SELECTION_PARTITIONS
        }
    )

    # 16. All planned evaluation keys are verified as unique
    trial_keys = [
        (
            row["classifier"],
            row["partition"],
            row["pca_dim"],
            row["hyperparams_json"],
        )
        for row in rows
    ]

    checks["All 2460 planned evaluation keys are unique"] = (
        len(set(trial_keys)) == EXPECTED_TRIALS
    )

    # 17. JSON serialization is checked for every configuration
    checks["All hyperparameters have valid JSON representations"] = all(
        isinstance(
            json.loads(row["hyperparams_json"]),
            dict,
        )
        for row in rows
    )

    checks["No-PCA is represented by an empty field"] = (
        pca_counts[""] == 410
    )

    # 18. Stage 1 excludes test-based evaluation fields
    checks["Search plan contains no test evaluation fields"] = (
        PLAN_COLUMNS == [
            "classifier",
            "partition",
            "seed",
            "pca_dim",
            "hyperparams_json",
        ]
    )

    # 19. The search plan is saved only after validation
    if not all(checks.values()):
        raise RuntimeError(
            "Stage 1 search plan validation failed."
        )

    output = io.StringIO(
        newline=""
    )

    writer = csv.DictWriter(
        output,
        fieldnames=PLAN_COLUMNS,
        lineterminator="\n",
    )

    writer.writeheader()
    writer.writerows(rows)

    save_immutable_file(
        PLAN_FILE,
        output.getvalue(),
    )

    # 20. The verified search metadata are documented
    metadata = {
        "activity": "5.5.1",
        "experiment_arm": "X",
        "extractor": "xlsr_300m",
        "selection_metric": "clean_validation_macro_f1",
        "aggregation": "mean_across_five_frozen_partitions",
        "selection_partitions": list(SELECTION_PARTITIONS),
        "excluded_pilot_partition": PILOT_PARTITION,
        "emotion_order": list(EMOTIONS),
        "pca_dimensions": list(PCA_DIMENSIONS),
        "classifier_configurations": grid_counts,
        "classifier_trial_counts": dict(classifier_counts),
        "total_hyperparameter_configurations": (
            EXPECTED_CONFIGURATIONS_TOTAL
        ),
        "total_search_trials": EXPECTED_TRIALS,
        "partition_metadata": partition_metadata,
        "training_condition": "clean",
        "validation_condition": "clean",
        "test_data_used_for_selection": False,
        "mlp_training_method": "partial_fit",
        "mlp_max_epochs": 300,
        "mlp_patience": 15,
    }

    metadata_text = json.dumps(
        metadata,
        indent=2,
        sort_keys=True,
    ) + "\n"

    save_immutable_file(
        METADATA_FILE,
        metadata_text,
    )

    # 21. Both saved search artifacts are independently checked
    with PLAN_FILE.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:

        reader = csv.DictReader(file)
        saved_rows = list(reader)

    checks["Stage 1 CSV search plan is saved correctly"] = (
        reader.fieldnames == PLAN_COLUMNS
        and len(saved_rows) == EXPECTED_TRIALS
        and all(
            saved["classifier"] == original["classifier"]
            and int(saved["partition"])
            == original["partition"]
            and int(saved["seed"]) == original["seed"]
            and saved["pca_dim"]
            == str(original["pca_dim"])
            and saved["hyperparams_json"]
            == original["hyperparams_json"]
            for saved, original in zip(
                saved_rows,
                rows,
            )
        )
    )

    with METADATA_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        saved_metadata = json.load(file)

    checks["Stage 1 metadata are saved correctly"] = (
        saved_metadata == metadata
    )

    # 22. The planned Stage 1 search distribution is reported
    print("Selection partitions: p000-p004")
    print("Excluded pilot partition: p005")
    print("Selection metric: clean-validation macro-F1")
    print("Test data used: No")

    print()
    print("SEARCH CONFIGURATIONS")
    print("-" * 65)

    print(
        f"{'Classifier':<18}"
        f"{'Grid':>8}"
        f"{'PCA':>8}"
        f"{'Partitions':>12}"
        f"{'Trials':>10}"
    )

    for classifier, count in grid_counts.items():

        print(
            f"{classifier:<18}"
            f"{count:>8}"
            f"{len(PCA_DIMENSIONS):>8}"
            f"{len(SELECTION_PARTITIONS):>12}"
            f"{classifier_counts[classifier]:>10}"
        )

    print("-" * 65)
    print(f"Total planned trials: {len(rows)}")

    print()
    print("FROZEN PARTITION DISTRIBUTION")
    print("-" * 65)

    for info in partition_metadata:

        print(
            f"p{info['partition']:03d}"
            f"  Seed: {info['seed']}"
            f"  Train: {info['train_recordings']}"
            f"  Val: {info['val_recordings']}"
            f"  Test: {info['test_recordings']}"
        )

    # 23. Individual verification checks are reported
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

    # 24. The verification outcome is determined
    if all(checks.values()):

        print("\nTASK 5.5.1 VERIFICATION: PASSED")

        print(
            "Search plan:",
            PLAN_FILE.relative_to(PROJECT_ROOT),
        )

        print(
            "Metadata:",
            METADATA_FILE.relative_to(PROJECT_ROOT),
        )

    else:

        print("\nTASK 5.5.1 VERIFICATION: FAILED")
        raise SystemExit(1)


# 25. The Stage 1 search plan verification is executed
if __name__ == "__main__":
    verify_stage1_search_plan()
