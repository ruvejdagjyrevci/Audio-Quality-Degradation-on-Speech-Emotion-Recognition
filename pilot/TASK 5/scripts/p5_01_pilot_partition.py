# Frozen partition p005 is selected and validated for pilot classification.

# 1. Required libraries are imported
import sys

from pathlib import Path

import numpy as np


# 2. Project paths are defined
PROJECT_ROOT = Path(__file__).resolve().parents[3]

TASK5_SCRIPTS = PROJECT_ROOT / "scripts/TASK 5"

sys.path.insert(0, str(TASK5_SCRIPTS))


# 3. Existing partition-loading functions are imported
from t5_01_partition_loader import (
    load_manifest,
    get_partition_indices,
    load_partition,
    EXPECTED_CLASS_COUNTS,
)


# 4. Pilot partition settings are defined
PILOT_PARTITION = 5
PILOT_SEED = 1005

SELECTION_PARTITIONS = tuple(range(5))

EXPECTED_SPLIT_SPEAKERS = (64, 9, 18)
EMOTIONS = tuple(EXPECTED_CLASS_COUNTS)


# 5. The original manifest is loaded
speaker_ids, labels = load_manifest()


# 6. The selected frozen partition is loaded
partition = get_partition_indices(
    PILOT_PARTITION,
    speaker_ids,
)

metadata = load_partition(
    PILOT_PARTITION,
    speaker_ids,
)


# 7. The partition row indices are collected
split_indices = (
    partition.train_idx,
    partition.val_idx,
    partition.test_idx,
)

combined_indices = np.concatenate(split_indices)


# 8. Speaker assignments are reconstructed
split_speakers = [
    set(speaker_ids[indices].tolist())
    for indices in split_indices
]


# 9. The pilot partition is validated
checks = {}

checks["Pilot partition p005 is selected"] = (
    partition.partition_id == 5
)

checks["Frozen pilot seed is 1005"] = (
    partition.seed == PILOT_SEED
)

checks["Partition metadata matches selection"] = (
    metadata["partition"] == PILOT_PARTITION
    and metadata["seed"] == PILOT_SEED
)

checks["Expected speaker split sizes are preserved"] = (
    tuple(len(group) for group in split_speakers)
    == EXPECTED_SPLIT_SPEAKERS
)

checks["All speaker groups are disjoint"] = (
    not (split_speakers[0] & split_speakers[1])
    and not (split_speakers[0] & split_speakers[2])
    and not (split_speakers[1] & split_speakers[2])
)

checks["All 7442 manifest rows are assigned once"] = (
    np.array_equal(
        np.sort(combined_indices),
        np.arange(len(labels)),
    )
)

checks["Original manifest row order is preserved"] = all(
    np.all(np.diff(indices) > 0)
    for indices in split_indices
)

checks["Recording counts match frozen metadata"] = all(
    len(indices) == metadata[f"n_{split}"]
    for indices, split in zip(
        split_indices,
        ("train", "val", "test"),
    )
)

checks["All six classes are present in training"] = (
    set(labels[partition.train_idx].tolist())
    == set(EMOTIONS)
)

checks["All six classes are present in validation"] = (
    set(labels[partition.val_idx].tolist())
    == set(EMOTIONS)
)

checks["All six classes are present in testing"] = (
    set(labels[partition.test_idx].tolist())
    == set(EMOTIONS)
)

checks["Pilot is outside Stage 1 selection partitions"] = (
    PILOT_PARTITION not in SELECTION_PARTITIONS
)


# 10. Pilot partition details are reported
print("\nTASK 5.4.1 - PILOT PARTITION SELECTION")
print("=" * 65)

print(f"Selected partition: p{PILOT_PARTITION:03d}")
print(f"Frozen seed: {partition.seed}")

print()
print("SPLIT DISTRIBUTION")
print("-" * 65)

for name, indices, speakers in zip(
    ("Training", "Validation", "Testing"),
    split_indices,
    split_speakers,
):
    print(
        f"{name:<12}"
        f"{len(speakers):>3} speakers"
        f"{len(indices):>7} recordings"
    )

print()
print("CLASS DISTRIBUTION")
print("-" * 65)

for emotion in EMOTIONS:
    counts = [
        int(np.sum(labels[indices] == emotion))
        for indices in split_indices
    ]

    print(
        f"{emotion:<6}"
        f"Train: {counts[0]:>5}"
        f"  Val: {counts[1]:>4}"
        f"  Test: {counts[2]:>5}"
    )


# 11. Individual verification checks are reported
print()
print("VALIDATION RESULTS")
print("-" * 65)

for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL':<6} {name}")

print("-" * 65)

print(f"Checks passed: {sum(checks.values())}/{len(checks)}")


# 12. The verification outcome is determined
if all(checks.values()):
    print("\nTASK 5.4.1 VERIFICATION: PASSED")

else:
    print("\nTASK 5.4.1 VERIFICATION: FAILED")
    raise SystemExit(1)
