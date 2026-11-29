# All 100 speaker-disjoint partitions are independently validated.

# 1. Required libraries are imported
import json
import math
from pathlib import Path
import pandas as pd


# 2. Input paths are defined
MANIFEST_FILE = Path("outputs/TASK 1/manifest.csv")
PARTITIONS_DIR = Path("outputs/TASK 2/partitions")


# 3. Expected dataset properties are defined
EXPECTED_ROWS = 7442
EXPECTED_SPEAKERS = 91


# 4. Expected partition settings are defined
N_TRAIN_SPEAKERS = 64
N_VAL_SPEAKERS = 9
N_TEST_SPEAKERS = 18

N_PARTITIONS = 100
SEED_BASE = 1000

MAX_DEVIATION_PP = 1.0


# 5. Emotion classes are defined
EMOTIONS = [
    "ANG",
    "DIS",
    "FEA",
    "HAP",
    "NEU",
    "SAD",
]


# 6. The Task 1 manifest is loaded
manifest = pd.read_csv(
    MANIFEST_FILE,
    dtype={"speaker_id": str},
)


# 7. The manifest is validated
# 7.1 The expected recording count is verified
assert len(manifest) == EXPECTED_ROWS, (
    f"Expected {EXPECTED_ROWS} manifest rows, "
    f"found {len(manifest)}"
)

# 7.2 The expected speaker count is verified
all_speakers = set(
    manifest["speaker_id"].unique()
)

assert len(all_speakers) == EXPECTED_SPEAKERS, (
    f"Expected {EXPECTED_SPEAKERS} speakers, "
    f"found {len(all_speakers)}"
)

# 7.3 Emotion labels are verified
actual_emotions = set(
    manifest["emotion"].unique()
)

assert actual_emotions == set(EMOTIONS), (
    f"Unexpected emotion labels found: "
    f"{sorted(actual_emotions)}"
)


# 8. Global emotion-class proportions are calculated
global_class_proportions = (
    manifest["emotion"]
    .value_counts(normalize=True)
    .reindex(EMOTIONS, fill_value=0.0)
)


# 9. Generated partition files are retrieved
partition_files = sorted(
    PARTITIONS_DIR.glob("p*.json")
)


# 10. The total partition count is verified
assert len(partition_files) == N_PARTITIONS, (
    f"Expected {N_PARTITIONS} partition files, "
    f"found {len(partition_files)}"
)


# 11. Partition filenames are validated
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


# 12. Split statistics are calculated
def calculate_split_statistics(split_speakers):

    # 12.1 Recordings are selected by speaker
    split_data = manifest[
        manifest["speaker_id"].isin(split_speakers)
    ]

    # 12.2 Emotion-class proportions are calculated
    class_proportions = (
        split_data["emotion"]
        .value_counts(normalize=True)
        .reindex(EMOTIONS, fill_value=0.0)
    )

    # 12.3 Split statistics are returned
    return {
        "n_clips": int(len(split_data)),
        "class_proportions": {
            emotion: float(class_proportions[emotion])
            for emotion in EMOTIONS
        },
    }


# 13. Maximum class-proportion deviation is calculated
def calculate_max_deviation_pp(split_statistics):

    deviations = []

    # 13.1 Split proportions are compared with global proportions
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

    # 13.2 The maximum deviation is returned
    return float(max(deviations))


# 14. Partition signatures are stored
partition_signatures = []


# 15. Validation results are stored
validated_deviations = []


# 16. All partitions are independently validated
for expected_partition_id in range(N_PARTITIONS):

    # 16.1 The partition file path is defined
    partition_file = (
        PARTITIONS_DIR
        / f"p{expected_partition_id:03d}.json"
    )

    # 16.2 The partition JSON is loaded
    with partition_file.open(
        "r",
        encoding="utf-8",
    ) as file:

        partition = json.load(file)

    # 16.3 The partition identifier is verified
    assert (
        partition["partition"]
        == expected_partition_id
    ), (
        f"{partition_file.name}: "
        f"expected partition ID "
        f"{expected_partition_id}, "
        f"found {partition['partition']}"
    )

    # 16.4 The reproducible seed is verified
    expected_seed = (
        SEED_BASE
        + expected_partition_id
    )

    assert partition["seed"] == expected_seed, (
        f"{partition_file.name}: "
        f"expected seed {expected_seed}, "
        f"found {partition['seed']}"
    )

    # 16.5 Speaker assignments are retrieved
    train_speakers = partition[
        "train_speakers"
    ]

    val_speakers = partition[
        "val_speakers"
    ]

    test_speakers = partition[
        "test_speakers"
    ]

    # 16.6 Speaker counts are verified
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

    # 16.7 Speaker assignments are converted to sets
    train_set = set(train_speakers)
    val_set = set(val_speakers)
    test_set = set(test_speakers)

    # 16.8 Duplicate speakers within splits are rejected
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

    # 16.9 Speaker independence is verified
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

    # 16.10 Complete speaker coverage is verified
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

    # 16.11 Split statistics are independently recalculated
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

    # 16.12 Stored recording counts are verified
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

    # 16.13 Complete recording coverage is verified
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

    # 16.14 Stored class proportions are validated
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

    # 16.15 The maximum deviation is independently recalculated
    recalculated_max_deviation_pp = (
        calculate_max_deviation_pp(
            split_statistics
        )
    )

    # 16.16 The stored maximum deviation is verified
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

    # 16.17 The stratification tolerance is verified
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

    # 16.18 The partition signature is constructed
    signature = (
        tuple(sorted(train_speakers)),
        tuple(sorted(val_speakers)),
        tuple(sorted(test_speakers)),
    )

    partition_signatures.append(
        signature
    )

    # 16.19 The validated deviation is stored
    validated_deviations.append(
        recalculated_max_deviation_pp
    )

    # 16.20 Partition validation results are reported
    print(
        f"p{expected_partition_id:03d}: "
        f"validated, "
        f"max_deviation_pp="
        f"{recalculated_max_deviation_pp:.6f}"
    )


# 17. Partition uniqueness is verified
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


# 18. Final validation statistics are calculated
minimum_deviation = min(
    validated_deviations
)

maximum_deviation = max(
    validated_deviations
)


# 19. Final validation results are reported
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