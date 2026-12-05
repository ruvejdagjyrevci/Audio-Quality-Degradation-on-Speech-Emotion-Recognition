# Clean training and validation data are paired with condition-specific test data.

# 1. Required libraries are imported
from dataclasses import dataclass

import numpy as np

from t5_01_partition_loader import (
    load_manifest,
    get_partition_indices,
)

from t5_02_feature_loader import (
    CODEC_DIR,
    load_feature_array,
    select_feature_rows,
)


# 2. Expected experimental properties are defined
EXPECTED_ROWS = 7442
EXPECTED_DIMENSIONS = 2048
EXPECTED_CONDITIONS = 27
EXPECTED_CODECS = 25

CONTROL_CONDITIONS = ("clean", "identity")


# 3. A structure for clean partition data is defined
@dataclass(frozen=True)
class CleanPartitionData:
    partition_id: int
    seed: int

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray

    X_train: np.ndarray
    y_train: np.ndarray

    X_val: np.ndarray
    y_val: np.ndarray

    y_test: np.ndarray


# 4. A function for preparing clean training and validation data is defined
def prepare_clean_partition(partition_id):

    speaker_ids, labels = load_manifest()

    partition = get_partition_indices(
        partition_id,
        speaker_ids,
    )

    clean_features = load_feature_array("clean")

    X_train = select_feature_rows(
        clean_features,
        partition.train_idx,
    )

    X_val = select_feature_rows(
        clean_features,
        partition.val_idx,
    )

    y_train = labels[partition.train_idx]
    y_val = labels[partition.val_idx]
    y_test = labels[partition.test_idx]

    return CleanPartitionData(
        partition_id=partition.partition_id,
        seed=partition.seed,

        train_idx=partition.train_idx,
        val_idx=partition.val_idx,
        test_idx=partition.test_idx,

        X_train=X_train,
        y_train=y_train,

        X_val=X_val,
        y_val=y_val,

        y_test=y_test,
    )


# 5. A function for loading condition-specific test features is defined
def load_condition_test(prepared, condition):

    # Only the frozen test rows are selected from the requested condition.
    condition_features = load_feature_array(condition)

    X_test = select_feature_rows(
        condition_features,
        prepared.test_idx,
    )

    if len(X_test) != len(prepared.y_test):
        raise ValueError(
            "Test feature and label counts do not match."
        )

    return X_test


# 6. A function for verifying mismatched data selection is defined
def verify_mismatched_selection():

    print("\nTASK 5.3.3 - MISMATCHED DATA SELECTION VERIFICATION")
    print("=" * 65)

    checks = {}

    # 7. The original manifest and frozen partition p000 are loaded
    speaker_ids, labels = load_manifest()

    prepared = prepare_clean_partition(0)

    checks["Partition p000 split sizes are correct"] = (
        len(prepared.train_idx) == 5234
        and len(prepared.val_idx) == 732
        and len(prepared.test_idx) == 1476
        and prepared.seed == 1000
    )

    # 8. Clean training and validation features are validated
    clean_source = load_feature_array("clean")

    expected_train = np.asarray(
        clean_source[prepared.train_idx],
        dtype=np.float32,
    )

    expected_val = np.asarray(
        clean_source[prepared.val_idx],
        dtype=np.float32,
    )

    checks["Training features come from clean speech"] = (
        np.array_equal(prepared.X_train, expected_train)
    )

    checks["Validation features come from clean speech"] = (
        np.array_equal(prepared.X_val, expected_val)
    )

    # 9. Emotion labels are checked against the manifest
    checks["All split labels match the original manifest"] = (
        np.array_equal(
            prepared.y_train,
            labels[prepared.train_idx],
        )
        and np.array_equal(
            prepared.y_val,
            labels[prepared.val_idx],
        )
        and np.array_equal(
            prepared.y_test,
            labels[prepared.test_idx],
        )
    )

    # 10. Speaker disjointness is verified
    train_speakers = set(
        speaker_ids[prepared.train_idx].tolist()
    )

    val_speakers = set(
        speaker_ids[prepared.val_idx].tolist()
    )

    test_speakers = set(
        speaker_ids[prepared.test_idx].tolist()
    )

    checks["Training validation and test speakers are disjoint"] = (
        not (train_speakers & val_speakers)
        and not (train_speakers & test_speakers)
        and not (val_speakers & test_speakers)
    )

    checks["Clean training and validation arrays are valid"] = (
        prepared.X_train.dtype == np.float32
        and prepared.X_val.dtype == np.float32
        and prepared.X_train.shape[1] == EXPECTED_DIMENSIONS
        and prepared.X_val.shape[1] == EXPECTED_DIMENSIONS
        and np.isfinite(prepared.X_train).all()
        and np.isfinite(prepared.X_val).all()
    )

    # 11. All available experimental conditions are identified
    codec_conditions = sorted(
        path.stem
        for path in CODEC_DIR.glob("*.npy")
    )

    conditions = (
        list(CONTROL_CONDITIONS)
        + codec_conditions
    )

    checks["All 27 unique conditions are identified"] = (
        len(conditions) == EXPECTED_CONDITIONS
        and len(codec_conditions) == EXPECTED_CODECS
        and len(set(conditions)) == EXPECTED_CONDITIONS
    )

    # 12. The clean test baseline is loaded
    X_clean_test = load_condition_test(
        prepared,
        "clean",
    )

    checks["Clean test features match the clean source"] = (
        np.array_equal(
            X_clean_test,
            np.asarray(
                clean_source[prepared.test_idx],
                dtype=np.float32,
            ),
        )
    )

    # 13. All 27 conditions are tested using frozen test rows
    test_shapes_valid = True
    test_values_valid = True
    test_alignment_valid = True

    conditions_tested = 0
    differing_codecs = 0

    sample_positions = np.asarray([
        0,
        len(prepared.test_idx) // 2,
        len(prepared.test_idx) - 1,
    ])

    for condition in conditions:

        X_test = load_condition_test(
            prepared,
            condition,
        )

        conditions_tested += 1

        if X_test.shape != (
            len(prepared.test_idx),
            EXPECTED_DIMENSIONS,
        ):
            test_shapes_valid = False

        if (
            X_test.dtype != np.float32
            or not np.isfinite(X_test).all()
        ):
            test_values_valid = False

        # Sampled test rows are compared with the original condition array.
        source = load_feature_array(condition)

        expected_samples = np.asarray(
            source[
                prepared.test_idx[sample_positions]
            ],
            dtype=np.float32,
        )

        if not np.array_equal(
            X_test[sample_positions],
            expected_samples,
        ):
            test_alignment_valid = False

        if condition == "identity":

            identity_matches = np.array_equal(
                X_test,
                X_clean_test,
            )

        if condition in codec_conditions:

            if not np.array_equal(
                X_test,
                X_clean_test,
            ):
                differing_codecs += 1

    checks["All 27 test conditions are processed"] = (
        conditions_tested == EXPECTED_CONDITIONS
    )

    checks["All test feature shapes are correct"] = (
        test_shapes_valid
    )

    checks["All test features are finite float32"] = (
        test_values_valid
    )

    checks["Condition test rows preserve manifest alignment"] = (
        test_alignment_valid
    )

    # 14. Clean and identity test controls are compared
    checks["Clean and identity test features are identical"] = (
        identity_matches
    )

    # 15. Family B codec test features are compared with clean
    checks["All 25 codec tests differ from clean"] = (
        differing_codecs == EXPECTED_CODECS
    )

    # 16. Training and validation features are checked for modification
    checks["Clean training and validation remain unchanged"] = (
        np.array_equal(prepared.X_train, expected_train)
        and np.array_equal(prepared.X_val, expected_val)
    )

    # 17. A second frozen partition is tested
    prepared_99 = prepare_clean_partition(99)

    X_test_99 = load_condition_test(
        prepared_99,
        codec_conditions[0],
    )

    checks["Partition p099 supports mismatched selection"] = (
        prepared_99.partition_id == 99
        and prepared_99.seed == 1099
        and len(prepared_99.y_test) == len(X_test_99)
        and X_test_99.shape[1] == EXPECTED_DIMENSIONS
    )

    # 18. Invalid condition identifiers are rejected
    invalid_condition_rejected = False

    try:
        load_condition_test(
            prepared,
            "../clean",
        )

    except ValueError:
        invalid_condition_rejected = True

    checks["Invalid condition identifiers are rejected"] = (
        invalid_condition_rejected
    )

    # 19. The mismatched data-selection results are reported
    print(f"Manifest recordings: {len(labels)}")
    print(f"Feature dimensions: {EXPECTED_DIMENSIONS}")
    print(f"Test conditions processed: {conditions_tested}")

    print()
    print("PARTITION p000")
    print("-" * 65)

    print(f"Clean training: {prepared.X_train.shape}")
    print(f"Clean validation: {prepared.X_val.shape}")
    print(f"Condition-specific testing: {X_clean_test.shape}")

    print()
    print(f"Codecs differing from clean: {differing_codecs}/25")
    print(f"Clean and identity equivalent: {identity_matches}")

    # 20. Individual verification checks are reported
    print("\nVALIDATION RESULTS")
    print("-" * 65)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status:<6} {name}")

    print("-" * 65)

    print(
        f"Checks passed: {sum(checks.values())}/{len(checks)}"
    )

    # 21. The verification outcome is determined
    if all(checks.values()):
        print("\nTASK 5.3.3 VERIFICATION: PASSED")

    else:
        print("\nTASK 5.3.3 VERIFICATION: FAILED")
        raise SystemExit(1)


# 22. The mismatched data-selection verification is executed
if __name__ == "__main__":
    verify_mismatched_selection()
