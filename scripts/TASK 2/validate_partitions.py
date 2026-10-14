# 1. Import required libraries
# 1.1 json is used to read the generated partition files
# 1.2 math is used for precise floating-point comparisons
# 1.3 pathlib is used to work with file and folder paths
# 1.4 pandas is used to load the Task 1 manifest

import json
import math
from pathlib import Path

import pandas as pd


# 2. Define the input paths
# 2.1 MANIFEST_FILE is the validated manifest created in Task 1
# 2.2 PARTITIONS_DIR contains the 100 generated partition JSON files

MANIFEST_FILE = Path("outputs/TASK 1/manifest.csv")
PARTITIONS_DIR = Path("outputs/TASK 2/partitions")


# 3. Define the expected dataset properties

EXPECTED_ROWS = 7442
EXPECTED_SPEAKERS = 91


# 4. Define the expected partition configuration
# 4.1 Every partition must contain exactly:
#     64 train speakers
#      9 validation speakers
#     18 test speakers

N_TRAIN_SPEAKERS = 64
N_VAL_SPEAKERS = 9
N_TEST_SPEAKERS = 18

N_PARTITIONS = 100
SEED_BASE = 1000

MAX_DEVIATION_PP = 1.0


# 5. Define the expected emotion classes
# 5.1 A fixed order is used for all proportion comparisons

EMOTIONS = [
    "ANG",
    "DIS",
    "FEA",
    "HAP",
    "NEU",
    "SAD",
]


# 6. Load the Task 1 manifest
# 6.1 speaker_id is loaded as a string so that it matches
#     the speaker IDs stored in the JSON files

manifest = pd.read_csv(
    MANIFEST_FILE,
    dtype={"speaker_id": str},
)


# 7. Validate the manifest before checking the partitions

assert len(manifest) == EXPECTED_ROWS, (
    f"Expected {EXPECTED_ROWS} manifest rows, "
    f"found {len(manifest)}"
)

all_speakers = set(
    manifest["speaker_id"].unique()
)

assert len(all_speakers) == EXPECTED_SPEAKERS, (
    f"Expected {EXPECTED_SPEAKERS} speakers, "
    f"found {len(all_speakers)}"
)

actual_emotions = set(
    manifest["emotion"].unique()
)

assert actual_emotions == set(EMOTIONS), (
    f"Unexpected emotion labels found: "
    f"{sorted(actual_emotions)}"
)


# 8. Calculate the global emotion-class proportions
# 8.1 These values are independently recalculated from the manifest
#     rather than trusted from the generated partition files

global_class_proportions = (
    manifest["emotion"]
    .value_counts(normalize=True)
    .reindex(EMOTIONS, fill_value=0.0)
)


# 9. Find all generated partition files

partition_files = sorted(
    PARTITIONS_DIR.glob("p*.json")
)


# 10. Validate that exactly 100 partition files exist

assert len(partition_files) == N_PARTITIONS, (
    f"Expected {N_PARTITIONS} partition files, "
    f"found {len(partition_files)}"
)


# 11. Validate the expected filenames
# 11.1 The required files are p000.json through p099.json

expected_filenames = {
    f"p{partition_id:03d}.json"
    for partition_id in range(N_PARTITIONS)
}

actual_filenames = {
    path.name
    for path in partition_files
}

assert actual_filenames == expected_filenames, (
    "Partition filenames do not match "
    "p000.json through p099.json."
)


# 12. Define a function to calculate statistics for one split
# 12.1 The statistics are recomputed directly from the manifest
#      so that the JSON values can be independently checked

def calculate_split_statistics(split_speakers):
    split_data = manifest[
        manifest["speaker_id"].isin(split_speakers)
    ]

    class_proportions = (
        split_data["emotion"]
        .value_counts(normalize=True)
        .reindex(EMOTIONS, fill_value=0.0)
    )

    return {
        "n_clips": int(len(split_data)),
        "class_proportions": {
            emotion: float(class_proportions[emotion])
            for emotion in EMOTIONS
        },
    }


# 13. Define a function to calculate the maximum deviation
# 13.1 The largest difference between a split proportion and
#      the corresponding global proportion is returned in
#      percentage points

def calculate_max_deviation_pp(split_statistics):
    deviations = []

    for split_name in ["train", "val", "test"]:

        split_proportions = (
            split_statistics[split_name]
            ["class_proportions"]
        )

        for emotion in EMOTIONS:

            deviation_pp = abs(
                split_proportions[emotion]
                - float(
                    global_class_proportions[emotion]
                )
            ) * 100

            deviations.append(deviation_pp)

    return float(max(deviations))


# 14. Store signatures for the final uniqueness check

partition_signatures = []


# 15. Store validation results for the final summary

validated_deviations = []


# 16. Validate every partition independently

for expected_partition_id in range(N_PARTITIONS):

    # 16.1 Define the expected file path

    partition_file = (
        PARTITIONS_DIR
        / f"p{expected_partition_id:03d}.json"
    )


    # 16.2 Load the partition JSON

    with partition_file.open(
        "r",
        encoding="utf-8",
    ) as file:

        partition = json.load(file)


    # 16.3 Validate the partition ID

    assert (
        partition["partition"]
        == expected_partition_id
    ), (
        f"{partition_file.name}: "
        f"expected partition ID "
        f"{expected_partition_id}, "
        f"found {partition['partition']}"
    )


    # 16.4 Validate the reproducible seed
    #      Partition p uses seed SEED_BASE + p

    expected_seed = (
        SEED_BASE
        + expected_partition_id
    )

    assert partition["seed"] == expected_seed, (
        f"{partition_file.name}: "
        f"expected seed {expected_seed}, "
        f"found {partition['seed']}"
    )


    # 16.5 Read the three speaker lists

    train_speakers = partition[
        "train_speakers"
    ]

    val_speakers = partition[
        "val_speakers"
    ]

    test_speakers = partition[
        "test_speakers"
    ]


    # 16.6 Validate the number of speakers in each split

    assert (
        len(train_speakers)
        == N_TRAIN_SPEAKERS
    ), (
        f"{partition_file.name}: "
        f"expected {N_TRAIN_SPEAKERS} "
        f"train speakers, "
        f"found {len(train_speakers)}"
    )

    assert (
        len(val_speakers)
        == N_VAL_SPEAKERS
    ), (
        f"{partition_file.name}: "
        f"expected {N_VAL_SPEAKERS} "
        f"validation speakers, "
        f"found {len(val_speakers)}"
    )

    assert (
        len(test_speakers)
        == N_TEST_SPEAKERS
    ), (
        f"{partition_file.name}: "
        f"expected {N_TEST_SPEAKERS} "
        f"test speakers, "
        f"found {len(test_speakers)}"
    )


    # 16.7 Convert the speaker lists to sets

    train_set = set(train_speakers)
    val_set = set(val_speakers)
    test_set = set(test_speakers)


    # 16.8 Verify that there are no duplicate speakers
    #      inside an individual split

    assert (
        len(train_set)
        == len(train_speakers)
    ), (
        f"{partition_file.name}: "
        "duplicate speaker found in train split."
    )

    assert (
        len(val_set)
        == len(val_speakers)
    ), (
        f"{partition_file.name}: "
        "duplicate speaker found in validation split."
    )

    assert (
        len(test_set)
        == len(test_speakers)
    ), (
        f"{partition_file.name}: "
        "duplicate speaker found in test split."
    )


    # 16.9 PROFESSOR REQUIREMENT (a)
    #      Verify that the three speaker sets are pairwise disjoint

    assert train_set.isdisjoint(val_set), (
        f"{partition_file.name}: "
        "train and validation speakers overlap."
    )

    assert train_set.isdisjoint(test_set), (
        f"{partition_file.name}: "
        "train and test speakers overlap."
    )

    assert val_set.isdisjoint(test_set), (
        f"{partition_file.name}: "
        "validation and test speakers overlap."
    )


    # 16.10 PROFESSOR REQUIREMENT (b)
    #       Verify that the union of the three splits is exactly
    #       the complete set of 91 CREMA-D speakers

    partition_speakers = (
        train_set
        | val_set
        | test_set
    )

    assert partition_speakers == all_speakers, (
        f"{partition_file.name}: "
        "speaker union does not match "
        "the full CREMA-D speaker set."
    )


    # 16.11 Independently recalculate the statistics for
    #       train, validation, and test

    split_statistics = {
        "train": calculate_split_statistics(
            train_speakers
        ),
        "val": calculate_split_statistics(
            val_speakers
        ),
        "test": calculate_split_statistics(
            test_speakers
        ),
    }


    # 16.12 Verify the saved clip counts against the manifest

    assert (
        partition["n_train"]
        == split_statistics["train"]["n_clips"]
    ), (
        f"{partition_file.name}: "
        "stored n_train does not match "
        "the manifest."
    )

    assert (
        partition["n_val"]
        == split_statistics["val"]["n_clips"]
    ), (
        f"{partition_file.name}: "
        "stored n_val does not match "
        "the manifest."
    )

    assert (
        partition["n_test"]
        == split_statistics["test"]["n_clips"]
    ), (
        f"{partition_file.name}: "
        "stored n_test does not match "
        "the manifest."
    )


    # 16.13 Verify that the three clip counts contain
    #       all 7,442 clips

    total_partition_clips = (
        partition["n_train"]
        + partition["n_val"]
        + partition["n_test"]
    )

    assert (
        total_partition_clips
        == EXPECTED_ROWS
    ), (
        f"{partition_file.name}: "
        f"split clip counts sum to "
        f"{total_partition_clips}, "
        f"expected {EXPECTED_ROWS}"
    )


    # 16.14 Verify that the stored class proportions match
    #       values independently recalculated from the manifest

    for split_name in [
        "train",
        "val",
        "test",
    ]:

        for emotion in EMOTIONS:

            stored_proportion = (
                partition[
                    "class_proportions"
                ][split_name][emotion]
            )

            recalculated_proportion = (
                split_statistics[
                    split_name
                ]["class_proportions"][emotion]
            )

            assert math.isclose(
                stored_proportion,
                recalculated_proportion,
                rel_tol=0.0,
                abs_tol=1e-12,
            ), (
                f"{partition_file.name}: "
                f"{split_name} {emotion} "
                "class proportion does not "
                "match the manifest."
            )


    # 16.15 Independently recalculate the maximum
    #       class-proportion deviation

    recalculated_max_deviation_pp = (
        calculate_max_deviation_pp(
            split_statistics
        )
    )


    # 16.16 Verify that the saved maximum deviation matches
    #       the independently recalculated value

    assert math.isclose(
        partition["max_deviation_pp"],
        recalculated_max_deviation_pp,
        rel_tol=0.0,
        abs_tol=1e-12,
    ), (
        f"{partition_file.name}: "
        "stored max_deviation_pp does not "
        "match the recalculated value."
    )


    # 16.17 PROFESSOR REQUIREMENT (c)
    #       Every partition must satisfy the maximum
    #       1.0 percentage-point deviation requirement

    assert (
        recalculated_max_deviation_pp
        <= MAX_DEVIATION_PP
    ), (
        f"{partition_file.name}: "
        f"maximum deviation is "
        f"{recalculated_max_deviation_pp:.6f} pp, "
        f"which exceeds "
        f"{MAX_DEVIATION_PP:.1f} pp."
    )


    # 16.18 Build the partition signature
    #       The full train / validation / test assignment
    #       uniquely identifies a partition

    signature = (
        tuple(sorted(train_speakers)),
        tuple(sorted(val_speakers)),
        tuple(sorted(test_speakers)),
    )

    partition_signatures.append(
        signature
    )


    # 16.19 Store the validated deviation for the summary

    validated_deviations.append(
        recalculated_max_deviation_pp
    )


    # 16.20 Print a short validation result

    print(
        f"p{expected_partition_id:03d}: "
        f"validated, "
        f"max_deviation_pp="
        f"{recalculated_max_deviation_pp:.6f}"
    )


# 17. PROFESSOR REQUIREMENT (d)
# 17.1 Explicitly verify that all 100 partitions are unique

unique_partition_signatures = set(
    partition_signatures
)

assert (
    len(unique_partition_signatures)
    == N_PARTITIONS
), (
    f"Expected {N_PARTITIONS} unique partitions, "
    f"found {len(unique_partition_signatures)}."
)


# 18. Calculate final validation statistics

minimum_deviation = min(
    validated_deviations
)

maximum_deviation = max(
    validated_deviations
)


# 19. Print the final validation summary

print()
print("All 100 partitions validated successfully.")

print()
print(f"Partitions: {len(partition_files)}")
print(
    f"Unique partitions: "
    f"{len(unique_partition_signatures)}"
)

print()
print(
    "Speakers per partition: "
    f"{N_TRAIN_SPEAKERS} train / "
    f"{N_VAL_SPEAKERS} validation / "
    f"{N_TEST_SPEAKERS} test"
)

print()
print(
    "Minimum maximum-deviation: "
    f"{minimum_deviation:.6f} pp"
)

print(
    "Maximum maximum-deviation: "
    f"{maximum_deviation:.6f} pp"
)

print(
    "Maximum allowed deviation: "
    f"{MAX_DEVIATION_PP:.1f} pp"
)

print()
print("All validation checks passed.")