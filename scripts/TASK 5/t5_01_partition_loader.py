# The frozen Task 2 partitions are loaded and validated for Task 5 classification.

# 1. Required libraries are imported
import csv
import json

from pathlib import Path
from dataclasses import dataclass
from collections import Counter

import numpy as np


# 2. Project paths are defined
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_FILE = PROJECT_ROOT / "outputs/TASK 1/manifest.csv"
PARTITION_DIR = PROJECT_ROOT / "outputs/TASK 2/partitions"


# 3. Expected dataset and partition properties are defined
EXPECTED_ROWS = 7442
EXPECTED_SPEAKERS = 91
EXPECTED_PARTITIONS = 100

EXPECTED_CLASS_COUNTS = {
    "ANG": 1271,
    "DIS": 1271,
    "FEA": 1271,
    "HAP": 1271,
    "NEU": 1087,
    "SAD": 1271,
}

EXPECTED_SPLIT_SPEAKERS = {
    "train": 64,
    "val": 9,
    "test": 18,
}

BASE_SEED = 1000


# 4. A structure for partition indices is defined
@dataclass(frozen=True)
class PartitionIndices:
    partition_id: int
    seed: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


# 5. A function for loading the original Task 1 manifest is defined
def load_manifest(path=MANIFEST_FILE):

    with Path(path).open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {"speaker_id", "emotion"}

        missing_columns = required_columns - set(
            reader.fieldnames or []
        )

        if missing_columns:
            raise ValueError(
                f"Missing manifest columns: {sorted(missing_columns)}"
            )

        rows = list(reader)

    speaker_ids = np.asarray([
        str(row["speaker_id"]).strip()
        for row in rows
    ])

    labels = np.asarray([
        str(row["emotion"]).strip()
        for row in rows
    ])

    return speaker_ids, labels


# 6. A function for loading a frozen partition is defined
def load_partition(
    partition_id,
    speaker_ids,
    partition_dir=PARTITION_DIR,
):

    if not isinstance(partition_id, int):
        raise TypeError("Partition ID must be an integer.")

    if not 0 <= partition_id < EXPECTED_PARTITIONS:
        raise ValueError("Partition ID must be between 0 and 99.")

    partition_file = (
        Path(partition_dir)
        / f"p{partition_id:03d}.json"
    )

    with partition_file.open(
        "r",
        encoding="utf-8-sig",
    ) as file:

        partition = json.load(file)

    expected_seed = BASE_SEED + partition_id

    if partition.get("partition") != partition_id:
        raise ValueError("Partition identifier mismatch.")

    if partition.get("seed") != expected_seed:
        raise ValueError("Partition seed mismatch.")

    return partition


# 7. A function for converting speaker assignments to row indices is defined
def get_partition_indices(
    partition_id,
    speaker_ids,
    partition_dir=PARTITION_DIR,
):

    partition = load_partition(
        partition_id,
        speaker_ids,
        partition_dir,
    )

    speaker_groups = {}

    for split, expected_count in EXPECTED_SPLIT_SPEAKERS.items():

        speakers = [
            str(speaker).strip()
            for speaker in partition[f"{split}_speakers"]
        ]

        if len(speakers) != expected_count:
            raise ValueError(
                f"Incorrect {split} speaker count."
            )

        if len(set(speakers)) != len(speakers):
            raise ValueError(
                f"Duplicate speakers in {split}."
            )

        speaker_groups[split] = set(speakers)

    if (
        speaker_groups["train"] & speaker_groups["val"]
        or speaker_groups["train"] & speaker_groups["test"]
        or speaker_groups["val"] & speaker_groups["test"]
    ):
        raise ValueError(
            "Speaker leakage detected between splits."
        )

    manifest_speakers = set(speaker_ids.tolist())

    if set.union(*speaker_groups.values()) != manifest_speakers:
        raise ValueError(
            "Partition does not cover all manifest speakers."
        )

    indices = {}

    for split in ("train", "val", "test"):

        indices[split] = np.flatnonzero(
            np.isin(
                speaker_ids,
                list(speaker_groups[split]),
            )
        ).astype(np.int64)

        if len(indices[split]) != partition[f"n_{split}"]:
            raise ValueError(
                f"Recording count mismatch in {split}."
            )

    combined_indices = np.concatenate([
        indices["train"],
        indices["val"],
        indices["test"],
    ])

    if not np.array_equal(
        np.sort(combined_indices),
        np.arange(len(speaker_ids)),
    ):
        raise ValueError(
            "Missing or overlapping manifest rows."
        )

    return PartitionIndices(
        partition_id=partition_id,
        seed=partition["seed"],
        train_idx=indices["train"],
        val_idx=indices["val"],
        test_idx=indices["test"],
    )


# 8. A function for validating all frozen partitions is defined
def verify_all_partitions():

    speaker_ids, labels = load_manifest()

    class_counts = Counter(labels.tolist())

    checks = {}

    checks["Expected recording count"] = (
        len(labels) == EXPECTED_ROWS
    )

    checks["Expected speaker count"] = (
        len(set(speaker_ids.tolist())) == EXPECTED_SPEAKERS
    )

    checks["Expected emotion distribution"] = (
        class_counts == EXPECTED_CLASS_COUNTS
    )

    checks["No empty speaker identifiers"] = (
        np.all(speaker_ids != "")
    )

    loaded_partitions = []
    train_sizes = []

    seeds_valid = True
    speakers_valid = True
    indices_valid = True
    classes_valid = True

    for partition_id in range(EXPECTED_PARTITIONS):

        result = get_partition_indices(
            partition_id,
            speaker_ids,
        )

        loaded_partitions.append(result.partition_id)
        train_sizes.append(len(result.train_idx))

        seeds_valid &= (
            result.seed == BASE_SEED + partition_id
        )

        split_indices = [
            result.train_idx,
            result.val_idx,
            result.test_idx,
        ]

        split_speakers = [
            set(speaker_ids[idx].tolist())
            for idx in split_indices
        ]

        speakers_valid &= (
            [len(group) for group in split_speakers]
            == [64, 9, 18]
            and not (split_speakers[0] & split_speakers[1])
            and not (split_speakers[0] & split_speakers[2])
            and not (split_speakers[1] & split_speakers[2])
        )

        combined_indices = np.concatenate(split_indices)

        indices_valid &= (
            len(combined_indices) == EXPECTED_ROWS
            and len(np.unique(combined_indices)) == EXPECTED_ROWS
            and all(
                np.all(np.diff(idx) > 0)
                for idx in split_indices
            )
        )

        classes_valid &= (
            set(labels[result.train_idx].tolist())
            == set(EXPECTED_CLASS_COUNTS)
        )

    checks["All 100 partitions loaded"] = (
        loaded_partitions == list(range(EXPECTED_PARTITIONS))
    )

    checks["All partition seeds valid"] = seeds_valid

    checks["Speaker assignments are disjoint"] = speakers_valid

    checks["Manifest indices are complete and ordered"] = indices_valid

    checks["All six classes present in training"] = classes_valid


    # 9. The first frozen partition is inspected
    p0 = get_partition_indices(0, speaker_ids)

    checks["Partition p000 has the expected seed"] = (
        p0.seed == BASE_SEED
    )


    # 10. The partition-loading results are reported
    print("\nTASK 5.3.1 - PARTITION LOADING VERIFICATION")
    print("=" * 65)

    print(f"Manifest recordings: {len(labels)}")
    print(f"Unique speakers: {len(set(speaker_ids.tolist()))}")
    print(f"Partitions loaded: {len(loaded_partitions)}")

    print(
        f"Training row range: "
        f"{min(train_sizes)} - {max(train_sizes)}"
    )

    print("\nPARTITION p000")
    print("-" * 65)

    print(f"Seed: {p0.seed}")
    print(f"Train rows: {len(p0.train_idx)}")
    print(f"Validation rows: {len(p0.val_idx)}")
    print(f"Test rows: {len(p0.test_idx)}")


    # 11. Individual verification checks are reported
    print("\nVALIDATION RESULTS")
    print("-" * 65)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status:<6} {name}")

    print("-" * 65)

    print(
        f"Checks passed: {sum(checks.values())}/{len(checks)}"
    )


    # 12. The verification outcome is determined
    if all(checks.values()):
        print("\nTASK 5.3.1 VERIFICATION: PASSED")

    else:
        print("\nTASK 5.3.1 VERIFICATION: FAILED")
        raise SystemExit(1)


# 13. The partition-loading verification is executed
if __name__ == "__main__":
    verify_all_partitions()
