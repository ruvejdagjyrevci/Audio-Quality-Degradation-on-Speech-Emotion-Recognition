# XLS-R features are standardized using clean training data without leakage.

# 1. Required libraries are imported
import numpy as np

from sklearn.preprocessing import StandardScaler

from t5_03_mismatched_data import (
    prepare_clean_partition,
    load_condition_test,
)


# 2. Expected feature properties are defined
EXPECTED_DIMENSIONS = 2048
EXPECTED_DTYPE = np.dtype("float32")

TEST_CODECS = (
    "g711_ulaw",
    "opus_6k",
    "codec2_1600",
)


# 3. A function for validating classifier input features is defined
def validate_features(features):

    features = np.asarray(features)

    if features.ndim != 2:
        raise ValueError(
            "Features must be a two-dimensional array."
        )

    if features.shape[1] != EXPECTED_DIMENSIONS:
        raise ValueError(
            "Unexpected feature dimensionality."
        )

    if features.dtype != EXPECTED_DTYPE:
        raise TypeError(
            "Classifier features must use float32."
        )

    if not np.isfinite(features).all():
        raise ValueError(
            "Features contain non-finite values."
        )

    return features


# 4. A function for fitting the scaler on clean training data is defined
def fit_clean_scaler(X_train):

    X_train = validate_features(X_train)

    scaler = StandardScaler(
        with_mean=True,
        with_std=True,
        copy=True,
    )

    scaler.fit(X_train)

    return scaler


# 5. A function for applying an existing fitted scaler is defined
def transform_features(scaler, features):

    features = validate_features(features)

    transformed = scaler.transform(features)

    if transformed.shape != features.shape:
        raise ValueError(
            "Standardization changed the feature shape."
        )

    if not np.isfinite(transformed).all():
        raise ValueError(
            "Standardized features contain non-finite values."
        )

    return transformed


# 6. A function for preparing standardized clean data is defined
def scale_clean_partition(prepared):

    # Only clean training recordings are used to fit the scaler.
    scaler = fit_clean_scaler(prepared.X_train)

    # The fitted training scaler is applied without refitting.
    X_train_scaled = transform_features(
        scaler,
        prepared.X_train,
    )

    X_val_scaled = transform_features(
        scaler,
        prepared.X_val,
    )

    return scaler, X_train_scaled, X_val_scaled


# 7. A function for standardizing condition-specific test data is defined
def scale_condition_test(scaler, prepared, condition):

    # Test recordings are loaded from the requested audio condition.
    X_test = load_condition_test(
        prepared,
        condition,
    )

    # The existing clean-training scaler is reused unchanged.
    return transform_features(
        scaler,
        X_test,
    )


# 8. A function for verifying leakage-free standardization is defined
def verify_standard_scaler():

    print("\nTASK 5.3.4 - STANDARD SCALER VERIFICATION")
    print("=" * 65)

    checks = {}

    # 9. Clean data from frozen partition p000 is prepared
    prepared = prepare_clean_partition(0)

    original_train = prepared.X_train.copy()
    original_val = prepared.X_val.copy()

    # 10. StandardScaler is fitted using clean training data only
    scaler, X_train_scaled, X_val_scaled = (
        scale_clean_partition(prepared)
    )

    training_count = len(prepared.X_train)

    checks["Scaler fitted on clean training rows only"] = (
        scaler.n_samples_seen_ == training_count
    )

    # 11. Fitted means are compared with clean training statistics
    expected_means = np.mean(
        prepared.X_train,
        axis=0,
        dtype=np.float64,
    )

    checks["Scaler means match clean training data"] = (
        np.allclose(
            scaler.mean_,
            expected_means,
            rtol=1e-9,
            atol=1e-9,
        )
    )

    # 12. Fitted variances are compared with clean training statistics
    expected_variances = np.var(
        prepared.X_train,
        axis=0,
        dtype=np.float64,
    )

    checks["Scaler variances match clean training data"] = (
        np.allclose(
            scaler.var_,
            expected_variances,
            rtol=1e-9,
            atol=1e-9,
        )
    )

    # 13. Standardized training and validation arrays are validated
    checks["Standardized training features are valid"] = (
        X_train_scaled.shape == prepared.X_train.shape
        and X_train_scaled.dtype == EXPECTED_DTYPE
        and np.isfinite(X_train_scaled).all()
    )

    checks["Standardized validation features are valid"] = (
        X_val_scaled.shape == prepared.X_val.shape
        and X_val_scaled.dtype == EXPECTED_DTYPE
        and np.isfinite(X_val_scaled).all()
    )

    # 14. Standardized training feature statistics are verified
    scaled_means = np.mean(
        X_train_scaled,
        axis=0,
        dtype=np.float64,
    )

    scaled_variances = np.var(
        X_train_scaled,
        axis=0,
        dtype=np.float64,
    )

    active_features = scaler.var_ > 0

    checks["Training features are approximately centered"] = (
        np.max(np.abs(scaled_means)) < 5e-4
    )

    checks["Non-constant training features have unit variance"] = (
        np.allclose(
            scaled_variances[active_features],
            1.0,
            rtol=3e-3,
            atol=3e-3,
        )
    )

    # 15. Original clean arrays are checked for modification
    checks["Original clean input arrays remain unchanged"] = (
        np.array_equal(prepared.X_train, original_train)
        and np.array_equal(prepared.X_val, original_val)
    )

    # 16. Validation values are checked against training statistics
    expected_val = (
        prepared.X_val.astype(np.float64)
        - scaler.mean_
    ) / scaler.scale_

    checks["Validation uses frozen training statistics"] = (
        np.allclose(
            X_val_scaled,
            expected_val,
            rtol=3e-5,
            atol=2e-4,
        )
    )

    # 17. Scaler parameters are saved before test transformations
    original_means = scaler.mean_.copy()
    original_variances = scaler.var_.copy()
    original_scales = scaler.scale_.copy()
    original_sample_count = scaler.n_samples_seen_

    # 18. Clean and identity test data are standardized
    X_clean_test = scale_condition_test(
        scaler,
        prepared,
        "clean",
    )

    X_identity_test = scale_condition_test(
        scaler,
        prepared,
        "identity",
    )

    checks["Standardized clean test features are valid"] = (
        X_clean_test.shape
        == (len(prepared.test_idx), EXPECTED_DIMENSIONS)
        and X_clean_test.dtype == EXPECTED_DTYPE
        and np.isfinite(X_clean_test).all()
    )

    checks["Clean and identity remain identical after scaling"] = (
        np.array_equal(
            X_clean_test,
            X_identity_test,
        )
    )

    # 19. Representative Family B test conditions are standardized
    codec_shapes_valid = True
    codec_differences_valid = True

    for condition in TEST_CODECS:

        X_codec_test = scale_condition_test(
            scaler,
            prepared,
            condition,
        )

        codec_shapes_valid &= (
            X_codec_test.shape == X_clean_test.shape
            and X_codec_test.dtype == EXPECTED_DTYPE
            and np.isfinite(X_codec_test).all()
        )

        codec_differences_valid &= (
            not np.array_equal(
                X_codec_test,
                X_clean_test,
            )
        )

    checks["Representative codec transformations are valid"] = (
        codec_shapes_valid
    )

    checks["Representative codecs remain distinct from clean"] = (
        codec_differences_valid
    )

    # 20. The scaler is verified to remain unchanged during testing
    checks["Scaler parameters remain unchanged"] = (
        np.array_equal(scaler.mean_, original_means)
        and np.array_equal(scaler.var_, original_variances)
        and np.array_equal(scaler.scale_, original_scales)
    )

    checks["Scaler training sample count remains unchanged"] = (
        scaler.n_samples_seen_ == original_sample_count
    )

    # 21. Incorrect feature dimensions are rejected
    invalid_dimensions_rejected = False

    try:
        transform_features(
            scaler,
            prepared.X_val[:, :-1],
        )

    except ValueError:
        invalid_dimensions_rejected = True

    checks["Incorrect feature dimensions are rejected"] = (
        invalid_dimensions_rejected
    )

    # 22. Non-finite feature values are rejected
    invalid_values_rejected = False

    invalid_features = prepared.X_val[:1].copy()
    invalid_features[0, 0] = np.inf

    try:
        transform_features(
            scaler,
            invalid_features,
        )

    except ValueError:
        invalid_values_rejected = True

    checks["Non-finite feature values are rejected"] = (
        invalid_values_rejected
    )

    # 23. StandardScaler verification results are reported
    print(f"Partition: p{prepared.partition_id:03d}")
    print(f"Scaler fitting rows: {training_count}")
    print(f"Original feature dimensions: {EXPECTED_DIMENSIONS}")

    print()
    print(f"Scaled training: {X_train_scaled.shape}")
    print(f"Scaled validation: {X_val_scaled.shape}")
    print(f"Scaled testing: {X_clean_test.shape}")

    print()
    print(f"Non-constant features: {active_features.sum()}")
    print(f"Representative codecs tested: {len(TEST_CODECS)}")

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
        print("\nTASK 5.3.4 VERIFICATION: PASSED")

    else:
        print("\nTASK 5.3.4 VERIFICATION: FAILED")
        raise SystemExit(1)


# 25. The StandardScaler verification is executed
if __name__ == "__main__":
    verify_standard_scaler()
