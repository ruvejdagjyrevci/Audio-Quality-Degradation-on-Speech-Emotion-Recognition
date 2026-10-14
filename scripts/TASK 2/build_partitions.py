# 1. Import required libraries
# 1.1 json is used to save each partition as a JSON file
# 1.2 pathlib is used to work with file and folder paths
# 1.3 numpy provides reproducible random number generation
# 1.4 pandas is used to load and analyse the Task 1 manifest
import json
from pathlib import Path
import numpy as np
import pandas as pd

# 2. Define the input and output paths
# 2.1 MANIFEST_FILE is the validated manifest created in Task 1
# 2.2 PARTITIONS_DIR is where the 100 frozen partition files will be stored
MANIFEST_FILE = Path("outputs/TASK 1/manifest.csv")
PARTITIONS_DIR = Path("outputs/TASK 2/partitions")

# 3. Define the expected dataset properties
EXPECTED_ROWS = 7442
EXPECTED_SPEAKERS = 91

# 4. Define the partition sizes
# 4.1 Every partition contains:
#     64 train speakers
#      9 validation speakers
#     18 test speakers
N_TRAIN_SPEAKERS = 64
N_VAL_SPEAKERS = 9
N_TEST_SPEAKERS = 18


# 5. Define the partition-generation settings
# 5.1 A total of 100 partitions will be generated
# 5.2 Partition p uses seed SEED_BASE + p
#     Example:
#       p000 -> seed 1000
#       p001 -> seed 1001
#       ...
#       p099 -> seed 1099
N_PARTITIONS = 100
SEED_BASE = 1000


# 6. Define the stratification requirements
# 6.1 Each split must remain within 1.0 percentage point of the
#     global emotion-class proportions
# 6.2 Up to 1,000 random speaker assignments may be tested
#     for each partition
MAX_DEVIATION_PP = 1.0
MAX_ATTEMPTS = 1000


# 7. Define the emotion classes
# 7.1 A fixed order is used throughout all calculations and JSON files
EMOTIONS = [
    "ANG",
    "DIS",
    "FEA",
    "HAP",
    "NEU",
    "SAD",
]

# 8. Validate the configured speaker split
# 8.1 The three split sizes must together contain all 91 speakers
total_split_speakers = (
    N_TRAIN_SPEAKERS
    + N_VAL_SPEAKERS
    + N_TEST_SPEAKERS
)

assert total_split_speakers == EXPECTED_SPEAKERS, (
    f"Partition sizes sum to {total_split_speakers}, "
    f"expected {EXPECTED_SPEAKERS}"
)


# 9. Load the validated Task 1 manifest
# 9.1 speaker_id is loaded explicitly as a string so that IDs
#     are stored consistently in the JSON files
manifest = pd.read_csv(
    MANIFEST_FILE,
    dtype={"speaker_id": str},
)

# 10. Validate the manifest
# 10.1 The partition generator must start from the complete CREMA-D manifest
assert len(manifest) == EXPECTED_ROWS, (
    f"Expected {EXPECTED_ROWS} rows, found {len(manifest)}"
)

speaker_ids = sorted(
    manifest["speaker_id"].unique().tolist()
)

assert len(speaker_ids) == EXPECTED_SPEAKERS, (
    f"Expected {EXPECTED_SPEAKERS} speakers, found {len(speaker_ids)}"
)

actual_emotions = set(manifest["emotion"].unique())

assert actual_emotions == set(EMOTIONS), (
    f"Unexpected emotion labels found: {sorted(actual_emotions)}"
)


# 11. Calculate the global emotion-class proportions
# 11.1 These proportions are the reference distribution against which
#      train, validation, and test splits will be compared
# 11.2 Proportions are represented internally as decimal values
global_class_proportions = (
    manifest["emotion"]
    .value_counts(normalize=True)
    .reindex(EMOTIONS, fill_value=0.0)
)

# 12. Define a function to calculate statistics for one split
# 12.1 All clips belonging to the selected speakers are collected
# 12.2 The total number of clips and per-class proportions are returned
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
# 13.1 Every class proportion in train, validation, and test is
#      compared with its corresponding global class proportion
# 13.2 The largest difference is returned in percentage points
def calculate_max_deviation_pp(split_statistics):
    deviations = []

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

    return float(max(deviations))


# 14. Create the output directory
# 14.1 Existing partition files with the same names will be overwritten
#      during this generation step
PARTITIONS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# 15. Store generated partitions in memory
# 15.1 This will later allow all 100 assignments to be checked
#      explicitly for uniqueness
generated_partitions = []


# 16. Generate partitions p000 through p099
for partition_id in range(N_PARTITIONS):

    # 16.1 Calculate the reproducible seed for this partition
    seed = SEED_BASE + partition_id

    # 16.2 Create an independent random number generator
    #      for this partition
    rng = np.random.default_rng(seed)

    # 16.3 Variables used to track the accepted and best candidate
    accepted_partition = None
    accepted_attempt = None

    best_partition = None
    best_deviation_pp = float("inf")


    # 16.4 Try up to 1,000 random speaker assignments

    for attempt in range(1, MAX_ATTEMPTS + 1):

        # Randomly shuffle all 91 speakers
        shuffled_speakers = rng.permutation(
            speaker_ids
        ).tolist()


        # 16.5 Assign the first 64 speakers to TRAIN

        train_speakers = sorted(
            shuffled_speakers[
                :N_TRAIN_SPEAKERS
            ]
        )


        # 16.6 Assign the next 9 speakers to VALIDATION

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


        # 16.7 Assign the remaining 18 speakers to TEST

        test_speakers = sorted(
            shuffled_speakers[
                val_end:
            ]
        )


        # 16.8 Verify the required number of speakers in each split

        assert len(train_speakers) == N_TRAIN_SPEAKERS
        assert len(val_speakers) == N_VAL_SPEAKERS
        assert len(test_speakers) == N_TEST_SPEAKERS


        # 16.9 Convert the speaker lists to sets
        #      for disjointness and completeness checks

        train_set = set(train_speakers)
        val_set = set(val_speakers)
        test_set = set(test_speakers)


        # 16.10 Verify speaker-disjointness
        #       No speaker may appear in more than one split

        assert train_set.isdisjoint(val_set)
        assert train_set.isdisjoint(test_set)
        assert val_set.isdisjoint(test_set)


        # 16.11 Verify that all 91 speakers are represented

        assert (
            train_set
            | val_set
            | test_set
        ) == set(speaker_ids)


        # 16.12 Calculate statistics for train, validation, and test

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


        # 16.13 Calculate the largest class-proportion deviation
        #       across every class and every split

        max_deviation_pp = (
            calculate_max_deviation_pp(
                split_statistics
            )
        )


        # 16.14 Construct the candidate partition
        #       using the professor's required JSON structure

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


        # 16.15 Keep the best candidate seen so far
        #       This is required in case no candidate reaches
        #       the 1.0 percentage-point threshold

        if max_deviation_pp < best_deviation_pp:
            best_deviation_pp = max_deviation_pp
            best_partition = candidate_partition


        # 16.16 Accept the first candidate that satisfies
        #       the professor's <= 1.0 pp requirement

        if max_deviation_pp <= MAX_DEVIATION_PP:
            accepted_partition = candidate_partition
            accepted_attempt = attempt
            break


    # 17. Select the final partition
    # 17.1 Normally an acceptable candidate should have been found
    # 17.2 If none was accepted after 1,000 attempts, keep the
    #      best draw seen and log its deviation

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


    # 18. Define the output filename
    # 18.1 Three-digit partition numbering is used:
    #      p000.json ... p099.json

    output_file = (
        PARTITIONS_DIR
        / f"p{partition_id:03d}.json"
    )


    # 19. Save the partition as formatted JSON

    with output_file.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            final_partition,
            file,
            indent=2,
        )


    # 20. Keep the partition for the final uniqueness check

    generated_partitions.append(
        final_partition
    )


    # 21. Print a short generation summary for this partition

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


# 22. Verify that exactly 100 partitions were generated

assert len(generated_partitions) == N_PARTITIONS, (
    f"Expected {N_PARTITIONS} partitions, "
    f"generated {len(generated_partitions)}"
)


# 23. Build a unique signature for every partition
# 23.1 A partition is defined by its complete train, validation,
#      and test speaker assignment

partition_signatures = []

for partition in generated_partitions:

    signature = (
        tuple(partition["train_speakers"]),
        tuple(partition["val_speakers"]),
        tuple(partition["test_speakers"]),
    )

    partition_signatures.append(signature)


# 24. Explicitly verify that all 100 partitions are different
# 24.1 Different seeds are not assumed to guarantee uniqueness;
#      uniqueness is checked directly as required by the professor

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


# 25. Calculate final generation statistics

maximum_deviation_across_partitions = max(
    partition["max_deviation_pp"]
    for partition in generated_partitions
)

minimum_deviation_across_partitions = min(
    partition["max_deviation_pp"]
    for partition in generated_partitions
)


# 26. Print the final Task 2.4 summary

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