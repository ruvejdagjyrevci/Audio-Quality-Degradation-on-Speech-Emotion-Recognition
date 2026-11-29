# One hundred speaker-disjoint CREMA-D partitions are generated and validated.

# 1. Required libraries are imported
import json
from pathlib import Path
import numpy as np
import pandas as pd


# 2. Input and output paths are defined
MANIFEST_FILE = Path("outputs/TASK 1/manifest.csv")
PARTITIONS_DIR = Path("outputs/TASK 2/partitions")


# 3. Expected dataset properties are defined
EXPECTED_ROWS = 7442
EXPECTED_SPEAKERS = 91


# 4. Partition sizes are defined
N_TRAIN_SPEAKERS = 64
N_VAL_SPEAKERS = 9
N_TEST_SPEAKERS = 18


# 5. Partition-generation settings are defined
N_PARTITIONS = 100
SEED_BASE = 1000


# 6. Stratification requirements are defined
MAX_DEVIATION_PP = 1.0
MAX_ATTEMPTS = 1000


# 7. Emotion classes are defined
EMOTIONS = [
    "ANG",
    "DIS",
    "FEA",
    "HAP",
    "NEU",
    "SAD",
]


# 8. The configured speaker split is validated
total_split_speakers = (
    N_TRAIN_SPEAKERS
    + N_VAL_SPEAKERS
    + N_TEST_SPEAKERS
)

assert total_split_speakers == EXPECTED_SPEAKERS, (
    f"Partition sizes sum to {total_split_speakers}, "
    f"expected {EXPECTED_SPEAKERS}"
)


# 9. The Task 1 manifest is loaded
manifest = pd.read_csv(
    MANIFEST_FILE,
    dtype={"speaker_id": str},
)


# 10. The manifest is validated
# 10.1 The expected recording count is verified
assert len(manifest) == EXPECTED_ROWS, (
    f"Expected {EXPECTED_ROWS} rows, found {len(manifest)}"
)

# 10.2 The expected speaker count is verified
speaker_ids = sorted(
    manifest["speaker_id"].unique().tolist()
)

assert len(speaker_ids) == EXPECTED_SPEAKERS, (
    f"Expected {EXPECTED_SPEAKERS} speakers, found {len(speaker_ids)}"
)

# 10.3 Emotion labels are verified
actual_emotions = set(manifest["emotion"].unique())

assert actual_emotions == set(EMOTIONS), (
    f"Unexpected emotion labels found: {sorted(actual_emotions)}"
)


# 11. Global emotion-class proportions are calculated
global_class_proportions = (
    manifest["emotion"]
    .value_counts(normalize=True)
    .reindex(EMOTIONS, fill_value=0.0)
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
        split_proportions = split_statistics[
            split_name
        ]["class_proportions"]

        for emotion in EMOTIONS:
            deviation_pp = abs(
                split_proportions[emotion]
                - float(global_class_proportions[emotion])
            ) * 100

            deviations.append(deviation_pp)

    # 13.2 The maximum deviation is returned
    return float(max(deviations))


# 14. The output directory is created
PARTITIONS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# 15. Generated partitions are stored in memory
generated_partitions = []


# 16. One hundred speaker-disjoint partitions are generated
for partition_id in range(N_PARTITIONS):

    # 16.1 The reproducible seed is calculated
    seed = SEED_BASE + partition_id

    # 16.2 An independent random generator is initialized
    rng = np.random.default_rng(seed)

    # 16.3 Partition candidates are initialized
    accepted_partition = None
    accepted_attempt = None

    best_partition = None
    best_deviation_pp = float("inf")

    # 16.4 Random speaker assignments are generated
    for attempt in range(1, MAX_ATTEMPTS + 1):

        shuffled_speakers = rng.permutation(
            speaker_ids
        ).tolist()

        # 16.5 Training speakers are assigned
        train_speakers = sorted(
            shuffled_speakers[
                :N_TRAIN_SPEAKERS
            ]
        )

        # 16.6 Validation speakers are assigned
        val_start = N_TRAIN_SPEAKERS

        val_end = (
            N_TRAIN_SPEAKERS
            + N_VAL_SPEAKERS
        )

        val_speakers = sorted(
            shuffled_speakers[
                val_start:val_end
            ]
        )

        # 16.7 Testing speakers are assigned
        test_speakers = sorted(
            shuffled_speakers[
                val_end:
            ]
        )

        # 16.8 Speaker counts are verified
        assert len(train_speakers) == N_TRAIN_SPEAKERS
        assert len(val_speakers) == N_VAL_SPEAKERS
        assert len(test_speakers) == N_TEST_SPEAKERS

        # 16.9 Speaker lists are converted to sets
        train_set = set(train_speakers)
        val_set = set(val_speakers)
        test_set = set(test_speakers)

        # 16.10 Speaker independence is verified
        assert train_set.isdisjoint(val_set)
        assert train_set.isdisjoint(test_set)
        assert val_set.isdisjoint(test_set)

        # 16.11 Complete speaker coverage is verified
        assert (
            train_set
            | val_set
            | test_set
        ) == set(speaker_ids)

        # 16.12 Split statistics are calculated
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

        # 16.13 The maximum class deviation is calculated
        max_deviation_pp = (
            calculate_max_deviation_pp(
                split_statistics
            )
        )

        # 16.14 The candidate partition is constructed
        candidate_partition = {
            "partition": partition_id,
            "seed": seed,

            "train_speakers": train_speakers,
            "val_speakers": val_speakers,
            "test_speakers": test_speakers,

            "n_train": (
                split_statistics["train"]["n_clips"]
            ),
            "n_val": (
                split_statistics["val"]["n_clips"]
            ),
            "n_test": (
                split_statistics["test"]["n_clips"]
            ),

            "class_proportions": {
                "train": split_statistics[
                    "train"
                ]["class_proportions"],

                "val": split_statistics[
                    "val"
                ]["class_proportions"],

                "test": split_statistics[
                    "test"
                ]["class_proportions"],
            },

            "max_deviation_pp": max_deviation_pp,
        }

        # 16.15 The best candidate is retained
        if max_deviation_pp < best_deviation_pp:
            best_deviation_pp = max_deviation_pp
            best_partition = candidate_partition

        # 16.16 An acceptable candidate is selected
        if max_deviation_pp <= MAX_DEVIATION_PP:
            accepted_partition = candidate_partition
            accepted_attempt = attempt
            break

    # 17. The final partition is selected
    if accepted_partition is not None:
        final_partition = accepted_partition

    else:
        final_partition = best_partition

        print(
            f"WARNING: p{partition_id:03d} did not reach "
            f"{MAX_DEVIATION_PP:.1f} pp after "
            f"{MAX_ATTEMPTS} attempts."
        )

        print(
            f"Best deviation for p{partition_id:03d}: "
            f"{best_deviation_pp:.6f} pp"
        )

    # 18. The partition output path is defined
    output_file = (
        PARTITIONS_DIR
        / f"p{partition_id:03d}.json"
    )

    # 19. The partition is saved as JSON
    with output_file.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            final_partition,
            file,
            indent=2,
        )

    # 20. The generated partition is retained
    generated_partitions.append(
        final_partition
    )

    # 21. Partition generation results are reported
    if accepted_attempt is not None:
        print(
            f"p{partition_id:03d}: "
            f"seed={seed}, "
            f"accepted_attempt={accepted_attempt}, "
            f"max_deviation_pp="
            f"{final_partition['max_deviation_pp']:.6f}"
        )

    else:
        print(
            f"p{partition_id:03d}: "
            f"seed={seed}, "
            f"best_of_{MAX_ATTEMPTS}, "
            f"max_deviation_pp="
            f"{final_partition['max_deviation_pp']:.6f}"
        )


# 22. The total partition count is verified
assert len(generated_partitions) == N_PARTITIONS, (
    f"Expected {N_PARTITIONS} partitions, "
    f"generated {len(generated_partitions)}"
)


# 23. Unique partition signatures are constructed
partition_signatures = []

for partition in generated_partitions:

    signature = (
        tuple(partition["train_speakers"]),
        tuple(partition["val_speakers"]),
        tuple(partition["test_speakers"]),
    )

    partition_signatures.append(signature)


# 24. Partition uniqueness is verified
unique_partition_signatures = set(
    partition_signatures
)

assert (
    len(unique_partition_signatures)
    == N_PARTITIONS
), (
    "Duplicate speaker assignments were found "
    "among the generated partitions."
)


# 25. Final generation statistics are calculated
maximum_deviation_across_partitions = max(
    partition["max_deviation_pp"]
    for partition in generated_partitions
)

minimum_deviation_across_partitions = min(
    partition["max_deviation_pp"]
    for partition in generated_partitions
)


# 26. Final generation results are reported
print()
print("All partitions generated successfully.")

print()
print(f"Partitions generated: {len(generated_partitions)}")
print(f"Unique partitions: {len(unique_partition_signatures)}")

print()
print(
    "Minimum maximum-deviation: "
    f"{minimum_deviation_across_partitions:.6f} pp"
)

print(
    "Maximum maximum-deviation: "
    f"{maximum_deviation_across_partitions:.6f} pp"
)

print()
print(f"Saved to: {PARTITIONS_DIR}")