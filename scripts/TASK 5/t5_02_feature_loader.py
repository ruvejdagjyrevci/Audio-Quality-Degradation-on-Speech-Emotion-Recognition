# The Task 4 XLS-R features are loaded and validated for Task 5 classification.

# 1. Required libraries are imported
import re

from pathlib import Path

import numpy as np

from t5_01_partition_loader import (
    load_manifest,
    get_partition_indices,
)


# 2. Feature paths are defined
PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = PROJECT_ROOT / "data/features/xlsr_300m"
CODEC_DIR = FEATURE_DIR / "family_b"


# 3. Expected feature properties are defined
EXPECTED_ROWS = 7442
EXPECTED_DIMENSIONS = 2048
EXPECTED_CONDITIONS = 27
EXPECTED_CODECS = 25

EXPECTED_DTYPE = np.dtype("float16")

CONTROL_CONDITIONS = ("clean", "identity")


# 4. A function for resolving feature paths is defined
def get_feature_path(condition):

    if (
        not isinstance(condition, str)
        or re.fullmatch(r"[a-z0-9_]+", condition) is None
    ):
        raise ValueError(
            "Condition must be a valid condition identifier."
        )

    if condition in CONTROL_CONDITIONS:
        feature_file = FEATURE_DIR / f"{condition}.npy"

    else:
        feature_file = CODEC_DIR / f"{condition}.npy"

    if not feature_file.is_file():
        raise FileNotFoundError(
            f"Feature array not found: {feature_file}"
        )

    return feature_file


# 5. A function for memory-mapped feature loading is defined
def load_feature_array(condition):

    feature_file = get_feature_path(condition)

    features = np.load(
        feature_file,
        mmap_mode="r",
        allow_pickle=False,
    )

    if features.shape != (
        EXPECTED_ROWS,
        EXPECTED_DIMENSIONS,
    ):
        raise ValueError(
            f"Unexpected feature shape for {condition}: "
            f"{features.shape}"
        )

    if features.dtype != EXPECTED_DTYPE:
        raise ValueError(
            f"Unexpected feature dtype for {condition}: "
            f"{features.dtype}"
        )

    return features


# 6. A function for selecting feature rows is defined
def select_feature_rows(features, indices):

    indices = np.asarray(indices)

    if indices.ndim != 1:
        raise ValueError(
            "Feature indices must be one-dimensional."
        )

    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError(
            "Feature indices must contain integers."
        )

    if len(indices) == 0:
        raise ValueError(
            "Feature indices cannot be empty."
        )

    if (
        np.any(indices < 0)
        or np.any(indices >= len(features))
    ):
        raise IndexError(
            "Feature index outside the available row range."
        )

    if np.any(np.diff(indices) <= 0):
        raise ValueError(
            "Feature indices must be unique and ascending."
        )

    # Selected float16 rows are converted to classifier-ready float32.
    selected = np.asarray(
        features[indices],
        dtype=np.float32,
        order="C",
    )

    if not np.isfinite(selected).all():
        raise ValueError(
            "Selected features contain non-finite values."
        )

    return selected


# 7. A function for verifying feature loading is defined
def verify_feature_loading():

    print("\nTASK 5.3.2 - FEATURE LOADING VERIFICATION")
    print("=" * 65)

    checks = {}

    # 8. The available feature conditions are identified
    codec_files = sorted(CODEC_DIR.glob("*.npy"))

    codec_conditions = [
        path.stem
        for path in codec_files
    ]

    conditions = (
        list(CONTROL_CONDITIONS)
        + codec_conditions
    )

    checks["Expected 25 Family B codecs available"] = (
        len(codec_conditions) == EXPECTED_CODECS
    )

    checks["Expected 27 feature conditions available"] = (
        len(conditions) == EXPECTED_CONDITIONS
    )

    checks["Condition identifiers are unique"] = (
        len(set(conditions)) == len(conditions)
    )

    # 9. All feature arrays are inspected without full loading
    shapes_valid = True
    dtypes_valid = True
    memory_mapping_valid = True
    finite_samples_valid = True

    sample_indices = np.linspace(
        0,
        EXPECTED_ROWS - 1,
        num=128,
        dtype=np.int64,
    )

    for condition in conditions:

        features = load_feature_array(condition)

        shapes_valid &= (
            features.shape
            == (EXPECTED_ROWS, EXPECTED_DIMENSIONS)
        )

        dtypes_valid &= (
            features.dtype == EXPECTED_DTYPE
        )

        memory_mapping_valid &= (
            isinstance(features, np.memmap)
            and not features.flags.writeable
        )

        finite_samples_valid &= np.isfinite(
            features[sample_indices]
        ).all()

    checks["All feature shapes are correct"] = (
        shapes_valid
    )

    checks["All feature arrays use float16"] = (
        dtypes_valid
    )

    checks["Feature arrays are read-only memory maps"] = (
        memory_mapping_valid
    )

    checks["Sampled feature values are finite"] = (
        finite_samples_valid
    )

    # 10. The original manifest and partition p000 are loaded
    speaker_ids, labels = load_manifest()

    partition = get_partition_indices(
        0,
        speaker_ids,
    )

    checks["Feature rows match manifest length"] = (
        len(labels) == EXPECTED_ROWS
    )

    # 11. Clean features are selected for the three splits
    clean = load_feature_array("clean")

    X_train = select_feature_rows(
        clean,
        partition.train_idx,
    )

    X_val = select_feature_rows(
        clean,
        partition.val_idx,
    )

    X_test = select_feature_rows(
        clean,
        partition.test_idx,
    )

    checks["Partition p000 split shapes are correct"] = (
        X_train.shape
        == (len(partition.train_idx), EXPECTED_DIMENSIONS)
        and X_val.shape
        == (len(partition.val_idx), EXPECTED_DIMENSIONS)
        and X_test.shape
        == (len(partition.test_idx), EXPECTED_DIMENSIONS)
    )

    checks["Selected feature arrays use float32"] = all(
        array.dtype == np.float32
        for array in (X_train, X_val, X_test)
    )

    checks["Selected feature arrays are finite"] = all(
        np.isfinite(array).all()
        for array in (X_train, X_val, X_test)
    )

    # 12. Selected feature rows are compared with their sources
    row_alignment_valid = True

    for indices, selected in (
        (partition.train_idx, X_train),
        (partition.val_idx, X_val),
        (partition.test_idx, X_test),
    ):

        for position in (0, len(indices) - 1):

            expected = clean[indices[position]].astype(
                np.float32
            )

            if not np.array_equal(
                selected[position],
                expected,
            ):
                row_alignment_valid = False

    checks["Selected rows preserve manifest alignment"] = (
        row_alignment_valid
    )

    # 13. Clean and identity feature controls are compared
    identity = load_feature_array("identity")

    checks["Clean and identity sampled features match"] = (
        np.array_equal(
            clean[sample_indices],
            identity[sample_indices],
        )
    )

    # 14. Invalid condition and index inputs are rejected
    invalid_condition_rejected = False

    try:
        load_feature_array("../clean")

    except ValueError:
        invalid_condition_rejected = True

    checks["Invalid condition identifiers rejected"] = (
        invalid_condition_rejected
    )

    invalid_indices_rejected = False

    try:
        select_feature_rows(
            clean,
            np.asarray([-1, 0]),
        )

    except IndexError:
        invalid_indices_rejected = True

    checks["Out-of-range feature indices rejected"] = (
        invalid_indices_rejected
    )

    # 15. Feature-loading results are reported
    print(f"Feature conditions: {len(conditions)}")
    print(f"Family B codecs: {len(codec_conditions)}")

    print()
    print(f"Feature shape: {clean.shape}")
    print(f"Stored feature dtype: {clean.dtype}")
    print(f"Selected feature dtype: {X_train.dtype}")

    print()
    print("PARTITION p000")
    print("-" * 65)

    print(f"Training features: {X_train.shape}")
    print(f"Validation features: {X_val.shape}")
    print(f"Test features: {X_test.shape}")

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

    # 16. The verification outcome is determined
    if all(checks.values()):
        print("\nTASK 5.3.2 VERIFICATION: PASSED")

    else:
        print("\nTASK 5.3.2 VERIFICATION: FAILED")
        raise SystemExit(1)


# 17. The feature-loading verification is executed
if __name__ == "__main__":
    verify_feature_loading()
