# PCA is fitted on standardized clean training features without data leakage.

# 1. Required libraries are imported
import numpy as np

from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from t5_03_mismatched_data import (
    prepare_clean_partition,
)

from t5_04_standard_scaler import (
    scale_clean_partition,
    scale_condition_test,
    validate_features,
)


# 2. Expected PCA configurations are defined
PCA_DIMENSIONS = (None, 16, 32, 64, 128, 256)

MAX_PCA_COMPONENTS = 256
EXPECTED_FEATURE_DIMENSIONS = 2048
RANDOM_SEED = 42

TEST_CODECS = (
    "g711_ulaw",
    "opus_6k",
    "codec2_1600",
)


# 3. A function for fitting PCA on clean training features is defined
def fit_clean_pca(X_train_scaled):

    X_train_scaled = validate_features(X_train_scaled)

    n_train, n_features = X_train_scaled.shape

    maximum_allowed = min(
        n_features,
        n_train - 1,
    )

    if maximum_allowed < 1:
        raise ValueError(
            "Insufficient training samples for PCA."
        )

    n_components = min(
        MAX_PCA_COMPONENTS,
        maximum_allowed,
    )

    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=RANDOM_SEED,
        copy=True,
    )

    # PCA is fitted only once, using standardized clean training data.
    with threadpool_limits(limits=1):
        pca.fit(X_train_scaled)

    return pca


# 4. A function for projecting features using fitted PCA is defined
def project_features(pca, X_scaled):

    X_scaled = validate_features(X_scaled)

    if X_scaled.shape[1] != pca.n_features_in_:
        raise ValueError(
            "PCA input dimensionality does not match the fitted model."
        )

    # The existing PCA transformation is reused without refitting.
    with threadpool_limits(limits=1):
        projected = pca.transform(X_scaled)

    projected = np.asarray(
        projected,
        dtype=np.float32,
        order="C",
    )

    if not np.isfinite(projected).all():
        raise ValueError(
            "PCA projection contains non-finite values."
        )

    return projected


# 5. A function for selecting one PCA configuration is defined
def select_pca_configuration(
    X_scaled,
    X_projected,
    pca_dim,
):

    if pca_dim is None:
        return X_scaled

    if (
        isinstance(pca_dim, bool)
        or not isinstance(pca_dim, (int, np.integer))
        or pca_dim not in PCA_DIMENSIONS
    ):
        raise ValueError(
            "Unsupported PCA dimension."
        )

    if X_projected.ndim != 2:
        raise ValueError(
            "PCA projection must be two-dimensional."
        )

    if X_scaled.shape[0] != X_projected.shape[0]:
        raise ValueError(
            "Scaled and projected row counts do not match."
        )

    if pca_dim > X_projected.shape[1]:
        raise ValueError(
            "Requested PCA dimension exceeds fitted components."
        )

    # Smaller dimensions reuse the leading components of the same fit.
    return X_projected[:, :pca_dim]


# 6. A function for recording cumulative explained variance is defined
def get_explained_variance(pca):

    cumulative = np.cumsum(
        pca.explained_variance_ratio_,
        dtype=np.float64,
    )

    return {
        dim: float(cumulative[dim - 1])
        for dim in PCA_DIMENSIONS
        if dim is not None
        and dim <= len(cumulative)
    }


# 7. A function for verifying leakage-free PCA is defined
def verify_pca():

    print("\nTASK 5.3.5 - LEAKAGE-FREE PCA VERIFICATION")
    print("=" * 65)

    checks = {}

    # 8. Clean data from frozen partition p000 is prepared
    prepared = prepare_clean_partition(0)

    scaler, X_train_scaled, X_val_scaled = (
        scale_clean_partition(prepared)
    )

    original_train = X_train_scaled.copy()
    original_val = X_val_scaled.copy()

    n_train = len(X_train_scaled)
    n_features = X_train_scaled.shape[1]

    checks["Six planned PCA configurations are defined"] = (
        PCA_DIMENSIONS == (None, 16, 32, 64, 128, 256)
    )

    checks["Scaler uses only clean training recordings"] = (
        scaler.n_samples_seen_ == n_train
    )

    # 9. PCA is fitted once using standardized clean training data
    pca = fit_clean_pca(X_train_scaled)

    n_components = pca.components_.shape[0]

    checks["PCA component limit is respected"] = (
        n_components
        == min(MAX_PCA_COMPONENTS, n_features, n_train - 1)
    )

    checks["PCA fitted only on clean training rows"] = (
        pca.n_samples_ == n_train
        and pca.n_features_in_ == EXPECTED_FEATURE_DIMENSIONS
    )

    checks["PCA component matrix has the correct shape"] = (
        pca.components_.shape
        == (n_components, EXPECTED_FEATURE_DIMENSIONS)
    )

    # 10. PCA fitting statistics are compared with clean training data
    expected_mean = np.mean(
        X_train_scaled,
        axis=0,
        dtype=np.float64,
    )

    checks["PCA means match clean training statistics"] = (
        np.allclose(
            pca.mean_,
            expected_mean,
            rtol=1e-5,
            atol=1e-5,
        )
    )

    # 11. Explained variance values are validated
    explained = pca.explained_variance_ratio_

    cumulative = np.cumsum(
        explained,
        dtype=np.float64,
    )

    checks["Explained variance values are valid"] = (
        np.isfinite(explained).all()
        and np.all(explained >= 0)
        and cumulative[-1] <= 1.00001
    )

    checks["Cumulative explained variance is monotonic"] = (
        np.all(np.diff(cumulative) >= -1e-10)
    )

    variance_by_dimension = get_explained_variance(pca)

    checks["Five PCA explained-variance values recorded"] = (
        set(variance_by_dimension)
        == {16, 32, 64, 128, 256}
    )

    # 12. Training and validation features are projected
    X_train_pca = project_features(
        pca,
        X_train_scaled,
    )

    X_val_pca = project_features(
        pca,
        X_val_scaled,
    )

    checks["Training PCA projection is valid"] = (
        X_train_pca.shape == (n_train, n_components)
        and X_train_pca.dtype == np.float32
        and np.isfinite(X_train_pca).all()
    )

    checks["Validation PCA projection is valid"] = (
        X_val_pca.shape == (len(X_val_scaled), n_components)
        and X_val_pca.dtype == np.float32
        and np.isfinite(X_val_pca).all()
    )

    # 13. All six PCA configurations are verified
    selection_shapes_valid = True
    slicing_valid = True

    for dim in PCA_DIMENSIONS:

        X_train_selected = select_pca_configuration(
            X_train_scaled,
            X_train_pca,
            dim,
        )

        X_val_selected = select_pca_configuration(
            X_val_scaled,
            X_val_pca,
            dim,
        )

        expected_dim = (
            EXPECTED_FEATURE_DIMENSIONS
            if dim is None
            else dim
        )

        selection_shapes_valid &= (
            X_train_selected.shape == (n_train, expected_dim)
            and X_val_selected.shape
            == (len(X_val_scaled), expected_dim)
        )

        if dim is not None:

            slicing_valid &= (
                np.array_equal(
                    X_train_selected,
                    X_train_pca[:, :dim],
                )
                and np.array_equal(
                    X_val_selected,
                    X_val_pca[:, :dim],
                )
            )

    checks["All PCA configuration shapes are correct"] = (
        selection_shapes_valid
    )

    checks["Smaller PCA configurations reuse projections"] = (
        slicing_valid
    )

    # 14. The no-PCA option is checked
    X_no_pca = select_pca_configuration(
        X_train_scaled,
        X_train_pca,
        None,
    )

    checks["No-PCA preserves all standardized features"] = (
        X_no_pca.shape[1] == EXPECTED_FEATURE_DIMENSIONS
        and np.array_equal(X_no_pca, X_train_scaled)
    )

    # 15. Fitted PCA parameters are preserved before testing
    original_components = pca.components_.copy()
    original_mean = pca.mean_.copy()
    original_variance = pca.explained_variance_ratio_.copy()
    original_sample_count = pca.n_samples_

    # 16. Clean and identity test features are projected
    X_clean_scaled = scale_condition_test(
        scaler,
        prepared,
        "clean",
    )

    X_identity_scaled = scale_condition_test(
        scaler,
        prepared,
        "identity",
    )

    X_clean_pca = project_features(
        pca,
        X_clean_scaled,
    )

    X_identity_pca = project_features(
        pca,
        X_identity_scaled,
    )

    checks["Clean test PCA projection is valid"] = (
        X_clean_pca.shape
        == (len(prepared.test_idx), n_components)
        and np.isfinite(X_clean_pca).all()
    )

    checks["Clean and identity PCA projections are identical"] = (
        np.array_equal(
            X_clean_pca,
            X_identity_pca,
        )
    )

    # 17. Representative Family B codecs are projected
    codec_projections_valid = True
    codec_differences_valid = True

    for condition in TEST_CODECS:

        X_codec_scaled = scale_condition_test(
            scaler,
            prepared,
            condition,
        )

        X_codec_pca = project_features(
            pca,
            X_codec_scaled,
        )

        codec_projections_valid &= (
            X_codec_pca.shape == X_clean_pca.shape
            and X_codec_pca.dtype == np.float32
            and np.isfinite(X_codec_pca).all()
        )

        codec_differences_valid &= (
            not np.array_equal(
                X_codec_pca,
                X_clean_pca,
            )
        )

    checks["Representative codec PCA projections are valid"] = (
        codec_projections_valid
    )

    checks["Representative codecs remain distinct from clean"] = (
        codec_differences_valid
    )

    # 18. PCA parameters are checked for changes after testing
    checks["PCA parameters remain unchanged after testing"] = (
        np.array_equal(
            pca.components_,
            original_components,
        )
        and np.array_equal(
            pca.mean_,
            original_mean,
        )
        and np.array_equal(
            pca.explained_variance_ratio_,
            original_variance,
        )
        and pca.n_samples_ == original_sample_count
    )

    checks["Original standardized arrays remain unchanged"] = (
        np.array_equal(
            X_train_scaled,
            original_train,
        )
        and np.array_equal(
            X_val_scaled,
            original_val,
        )
    )

    # 19. Repeated PCA transformations are checked for consistency
    X_val_repeated = project_features(
        pca,
        X_val_scaled,
    )

    checks["Repeated PCA transformation is reproducible"] = (
        np.array_equal(
            X_val_pca,
            X_val_repeated,
        )
    )

    # 20. Invalid PCA configurations are rejected
    invalid_dimension_rejected = False

    try:
        select_pca_configuration(
            X_train_scaled,
            X_train_pca,
            17,
        )

    except ValueError:
        invalid_dimension_rejected = True

    checks["Unsupported PCA dimensions are rejected"] = (
        invalid_dimension_rejected
    )

    # 21. Incorrect PCA input dimensions are rejected
    invalid_input_rejected = False

    try:
        project_features(
            pca,
            X_val_scaled[:, :-1].copy(),
        )

    except ValueError:
        invalid_input_rejected = True

    checks["Incorrect PCA input dimensions are rejected"] = (
        invalid_input_rejected
    )

    # 22. PCA configuration and explained variance are reported
    print(f"Partition: p{prepared.partition_id:03d}")
    print(f"Clean training rows: {n_train}")
    print(f"Original feature dimensions: {n_features}")
    print(f"Fitted PCA components: {n_components}")
    print(f"Random seed: {RANDOM_SEED}")

    print()
    print("CUMULATIVE EXPLAINED VARIANCE")
    print("-" * 65)

    print(f"{'No PCA':<12} 2048 features retained")

    for dim, variance in variance_by_dimension.items():
        print(
            f"PCA-{dim:<8} {variance * 100:.4f}%"
        )

    # 23. Individual verification checks are reported
    print("\nVALIDATION RESULTS")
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
        print("\nTASK 5.3.5 VERIFICATION: PASSED")

    else:
        print("\nTASK 5.3.5 VERIFICATION: FAILED")
        raise SystemExit(1)


# 25. The leakage-free PCA verification is executed
if __name__ == "__main__":
    verify_pca()
