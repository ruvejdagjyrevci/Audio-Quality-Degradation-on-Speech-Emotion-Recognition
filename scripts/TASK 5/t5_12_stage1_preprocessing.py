
# Stage 1 clean-training preprocessing is cached for all frozen selection partitions.

# 1. Required libraries are imported
import hashlib
import os
import tempfile

from pathlib import Path

import joblib
import numpy as np

from threadpoolctl import threadpool_limits

from t5_02_feature_loader import get_feature_path

from t5_03_mismatched_data import prepare_clean_partition

from t5_04_standard_scaler import scale_clean_partition

from t5_05_pca import (
    fit_clean_pca,
    project_features,
)

from t5_11_stage1_recorder import (
    PLAN_FILE,
    RESULTS_FILE,
    load_search_plan,
)


# 2. Project paths and frozen settings are defined
ROOT = Path(__file__).resolve().parents[2]

CACHE_DIR = (
    ROOT / "outputs/TASK 5/selection/preprocessing"
)

MANIFEST_FILE = ROOT / "outputs/TASK 1/manifest.csv"

PARTITION_DIR = ROOT / "outputs/TASK 2/partitions"

PARTITIONS = tuple(range(5))

CACHE_VERSION = 1

FEATURE_DIMENSIONS = 2048
PCA_DIMENSIONS = 256
EXPECTED_TRIALS = 2460


# 3. A function for calculating source-file checksums is defined
def file_checksum(path):

    if not path.is_file():
        return None

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


# 4. A function for identifying preprocessing source files is defined
def get_source_hashes(partition_id, common_hashes):

    partition_file = (
        PARTITION_DIR / f"p{partition_id:03d}.json"
    )

    partition_hash = file_checksum(partition_file)

    if partition_hash is None:
        raise FileNotFoundError(partition_file)

    return {
        **common_hashes,
        "partition": partition_hash,
    }


# 5. A function for saving preprocessing atomically is defined
def save_cache(cache, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            suffix=".joblib",
            dir=path.parent,
            delete=False,
        ) as file:
            temporary_path = Path(file.name)

        joblib.dump(
            cache,
            temporary_path,
            compress=0,
        )

        os.replace(
            temporary_path,
            path,
        )

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()


# 6. A function for constructing clean-only preprocessing is defined
def build_partition_cache(prepared, source_hashes):

    with threadpool_limits(limits=1):

        scaler, X_train_scaled, X_val_scaled = (
            scale_clean_partition(prepared)
        )

        pca = fit_clean_pca(
            X_train_scaled
        )

        X_train_projected = project_features(
            pca,
            X_train_scaled,
        )

        X_val_projected = project_features(
            pca,
            X_val_scaled,
        )

    return {
        "version": CACHE_VERSION,
        "partition": prepared.partition_id,
        "seed": prepared.seed,
        "source_hashes": source_hashes,
        "train_idx": prepared.train_idx,
        "val_idx": prepared.val_idx,
        "y_train": np.asarray(
            prepared.y_train,
            dtype="<U3",
        ),
        "y_val": np.asarray(
            prepared.y_val,
            dtype="<U3",
        ),
        "scaler": scaler,
        "pca": pca,
        "X_train_scaled": X_train_scaled,
        "X_val_scaled": X_val_scaled,
        "X_train_pca256": X_train_projected,
        "X_val_pca256": X_val_projected,
    }


# 7. A function for validating cached preprocessing is defined
def validate_partition_cache(prepared, cache, source_hashes):

    n_train = len(prepared.train_idx)
    n_val = len(prepared.val_idx)

    scaler = cache["scaler"]
    pca = cache["pca"]

    X_train = cache["X_train_scaled"]
    X_val = cache["X_val_scaled"]

    X_train_pca = cache["X_train_pca256"]
    X_val_pca = cache["X_val_pca256"]

    checks = {}

    # 8. The cache is linked to its frozen source data
    checks["All cached source checksums match"] = (
        cache["source_hashes"] == source_hashes
    )

    checks["Cached partitions and seeds are correct"] = (
        cache["version"] == CACHE_VERSION
        and cache["partition"] == prepared.partition_id
        and cache["seed"] == prepared.seed
    )

    checks["Original training and validation rows are preserved"] = (
        np.array_equal(
            cache["train_idx"],
            prepared.train_idx,
        )
        and np.array_equal(
            cache["val_idx"],
            prepared.val_idx,
        )
    )

    checks["Original training and validation labels are preserved"] = (
        np.array_equal(
            cache["y_train"],
            prepared.y_train,
        )
        and np.array_equal(
            cache["y_val"],
            prepared.y_val,
        )
    )

    # 9. The scaler is verified against the clean training data
    checks["Scalers use clean training samples only"] = (
        scaler.n_samples_seen_ == n_train
        and scaler.n_features_in_ == FEATURE_DIMENSIONS
    )

    clean_train_mean = np.mean(
        prepared.X_train,
        axis=0,
        dtype=np.float64,
    )

    checks["Scaler means match clean training statistics"] = (
        np.allclose(
            scaler.mean_,
            clean_train_mean,
            rtol=1e-10,
            atol=1e-7,
        )
    )

    # 10. Standardized feature dimensions and values are verified
    checks["Scaled training and validation dimensions are correct"] = (
        X_train.shape == (n_train, FEATURE_DIMENSIONS)
        and X_val.shape == (n_val, FEATURE_DIMENSIONS)
    )

    checks["All scaled features are finite float32 values"] = (
        X_train.dtype == np.float32
        and X_val.dtype == np.float32
        and np.isfinite(X_train).all()
        and np.isfinite(X_val).all()
    )

    # 11. Stored scaling is compared with the saved scaler
    train_sample = np.linspace(
        0,
        n_train - 1,
        min(128, n_train),
        dtype=int,
    )

    val_sample = np.linspace(
        0,
        n_val - 1,
        min(128, n_val),
        dtype=int,
    )

    with threadpool_limits(limits=1):

        expected_train_scaled = scaler.transform(
            prepared.X_train[train_sample]
        )

        expected_val_scaled = scaler.transform(
            prepared.X_val[val_sample]
        )

        checks["Cached scaling reproduces saved scaler outputs"] = (
            np.allclose(
                X_train[train_sample],
                expected_train_scaled,
                rtol=0,
                atol=1e-5,
            )
            and np.allclose(
                X_val[val_sample],
                expected_val_scaled,
                rtol=0,
                atol=1e-5,
            )
        )

        # 12. The PCA model is checked for clean-training leakage
        checks["PCA models use clean training samples only"] = (
            pca.n_samples_ == n_train
            and pca.n_features_in_ == FEATURE_DIMENSIONS
            and pca.n_components_ == PCA_DIMENSIONS
        )

        checks["PCA dimensions are correct for both clean splits"] = (
            X_train_pca.shape == (n_train, PCA_DIMENSIONS)
            and X_val_pca.shape == (n_val, PCA_DIMENSIONS)
        )

        checks["All PCA projections are finite float32 values"] = (
            X_train_pca.dtype == np.float32
            and X_val_pca.dtype == np.float32
            and np.isfinite(X_train_pca).all()
            and np.isfinite(X_val_pca).all()
        )

        # 13. PCA projections are independently reproduced
        expected_train_pca = project_features(
            pca,
            X_train[train_sample],
        )

        expected_val_pca = project_features(
            pca,
            X_val[val_sample],
        )

        checks["Cached PCA projections reproduce correctly"] = (
            np.allclose(
                X_train_pca[train_sample],
                expected_train_pca,
                rtol=1e-5,
                atol=2e-4,
            )
            and np.allclose(
                X_val_pca[val_sample],
                expected_val_pca,
                rtol=1e-5,
                atol=2e-4,
            )
        )

    # 14. Test data must never be stored in selection caches
    checks["Test data are excluded from preprocessing caches"] = (
        not any(
            key.startswith("test_")
            or key in ("X_test", "y_test", "test_idx")
            for key in cache
        )
    )

    return checks


# 15. A function for preparing and auditing all five caches is defined
def verify_stage1_preprocessing():

    print("\nTASK 5.5.3 - STAGE 1 PREPROCESSING VERIFICATION")
    print("=" * 65)

    checks = {}

    plan_hash_before = file_checksum(
        PLAN_FILE
    )

    results_hash_before = file_checksum(
        RESULTS_FILE
    )

    plan_rows, planned_keys = load_search_plan()

    checks["Frozen Stage 1 plan contains 2460 trials"] = (
        len(plan_rows) == EXPECTED_TRIALS
        and len(planned_keys) == EXPECTED_TRIALS
    )

    clean_feature_file = get_feature_path(
        "clean"
    )

    common_hashes = {
        "manifest": file_checksum(MANIFEST_FILE),
        "clean_features": file_checksum(clean_feature_file),
        "search_plan": plan_hash_before,
    }

    checks["Frozen source files and clean features exist"] = all(
        value is not None
        for value in common_hashes.values()
    )

    if not all(checks.values()):
        raise RuntimeError(
            "Required Stage 1 source files are missing."
        )

    # 16. The five partitions are processed individually
    processed = 0
    created = 0
    reused = 0

    partition_checks = {}

    for partition_id in PARTITIONS:

        print()
        print(f"PREPARING PARTITION p{partition_id:03d}")
        print("-" * 65)

        prepared = prepare_clean_partition(
            partition_id
        )

        source_hashes = get_source_hashes(
            partition_id,
            common_hashes,
        )

        cache_file = (
            CACHE_DIR / f"p{partition_id:03d}.joblib"
        )

        # 17. Existing caches are reused without refitting
        if cache_file.is_file():

            cache = joblib.load(
                cache_file,
                mmap_mode="r",
            )

            status = "Reused existing cache"
            reused += 1

        else:

            cache = build_partition_cache(
                prepared,
                source_hashes,
            )

            status = "Created new cache"
            created += 1

        # 18. Every cache is checked before it is accepted
        current_checks = validate_partition_cache(
            prepared,
            cache,
            source_hashes,
        )

        for name, passed in current_checks.items():

            if name not in partition_checks:
                partition_checks[name] = True

            partition_checks[name] &= bool(passed)

        if not all(current_checks.values()):

            for name, passed in current_checks.items():

                if not passed:
                    print("FAIL:", name)

            raise RuntimeError(
                f"Invalid preprocessing for p{partition_id:03d}."
            )

        # 19. New caches are saved and independently reloaded
        if not cache_file.is_file():

            save_cache(
                cache,
                cache_file,
            )

            cache = joblib.load(
                cache_file,
                mmap_mode="r",
            )

            reloaded_checks = validate_partition_cache(
                prepared,
                cache,
                source_hashes,
            )

            if not all(reloaded_checks.values()):
                raise RuntimeError(
                    "Saved preprocessing failed reloading validation."
                )

        processed += 1

        print("Status:", status)
        print("Training recordings:", len(prepared.y_train))
        print("Validation recordings:", len(prepared.y_val))
        print("Original dimensions:", FEATURE_DIMENSIONS)
        print("PCA components:", cache["pca"].n_components_)
        print("Cached file:", cache_file.relative_to(ROOT))

        del cache
        del prepared

    # 20. Final experiment integrity checks are performed
    checks.update(partition_checks)

    checks["All five frozen partitions are cached"] = (
        processed == len(PARTITIONS)
        and all(
            (
                CACHE_DIR / f"p{partition_id:03d}.joblib"
            ).is_file()
            for partition_id in PARTITIONS
        )
    )

    checks["Frozen search plan remains unchanged"] = (
        file_checksum(PLAN_FILE) == plan_hash_before
    )

    checks["Existing Stage 1 results remain unchanged"] = (
        file_checksum(RESULTS_FILE) == results_hash_before
    )

    # 21. Verification results are reported
    print()
    print("STAGE 1 PREPROCESSING SUMMARY")
    print("-" * 65)
    print("Frozen partitions processed:", processed)
    print("New caches created:", created)
    print("Existing caches reused:", reused)
    print("Models trained: 0")
    print("Test data used: No")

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

    # 22. The verification outcome is determined
    if all(checks.values()):

        print("\nTASK 5.5.3 VERIFICATION: PASSED")

    else:

        print("\nTASK 5.5.3 VERIFICATION: FAILED")
        raise SystemExit(1)


# 23. Stage 1 preprocessing verification is executed
if __name__ == "__main__":
    verify_stage1_preprocessing()
