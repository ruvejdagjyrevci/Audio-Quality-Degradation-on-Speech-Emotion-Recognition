
# Stage 2 preprocessing is fitted on clean training data and reused across conditions.

# 1. Required libraries are imported
import argparse
import hashlib
import os
import tempfile

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from t5_02_feature_loader import (
    get_feature_path,
    load_feature_array,
    select_feature_rows,
)

from t5_03_mismatched_data import prepare_clean_partition

from t5_04_standard_scaler import (
    fit_clean_scaler,
    transform_features,
)

from t5_05_pca import (
    fit_clean_pca,
    project_features,
    select_pca_configuration,
)

from t5_11_stage1_recorder import PLAN_FILE

from t5_12_stage1_preprocessing import (
    CACHE_DIR as STAGE1_CACHE_DIR,
    get_source_hashes,
)


# 2. Project paths are defined
ROOT = Path(__file__).resolve().parents[2]

MANIFEST_FILE = ROOT / "outputs/TASK 1/manifest.csv"

PARTITION_DIR = ROOT / "outputs/TASK 2/partitions"

STAGE2_CACHE_DIR = (
    ROOT / "outputs/TASK 5/results/preprocessing"
)

SUPERVISOR_LOCK = (
    ROOT / "outputs/TASK 5/selection/stage1_supervisor.lock"
)


# 3. Frozen preprocessing requirements are defined
EXPECTED_SAMPLES = 7442
EXPECTED_FEATURE_DIMENSIONS = 2048
EXPECTED_PCA_COMPONENTS = 256
EXPECTED_PARTITIONS = 100

PCA_DIMENSIONS = (
    None, 16, 32, 64, 128, 256
)


# 4. Prepared partition data is represented explicitly
@dataclass
class Stage2PreparedPartition:

    partition_id: int
    seed: int

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray

    y_train: np.ndarray
    y_val: np.ndarray

    scaler: object
    pca: object

    X_train_scaled: np.ndarray
    X_val_scaled: np.ndarray

    X_train_pca256: np.ndarray
    X_val_pca256: np.ndarray


# 5. Command-line arguments are defined
def get_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--action",
        choices=("validate-interface", "prepare"),
        default="validate-interface",
    )

    parser.add_argument(
        "--partition",
        type=int,
        default=5,
    )

    return parser.parse_args()


# 6. Frozen source checksums are calculated
def file_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


# 7. Partition-specific source provenance is assembled
def get_partition_source_hashes(partition_id):

    partition_file = (
        PARTITION_DIR / f"p{partition_id:03d}.json"
    )

    return {
        "manifest": file_sha256(MANIFEST_FILE),
        "clean_features": file_sha256(
            get_feature_path("clean")
        ),
        "partition": file_sha256(partition_file),
    }


# 8. Fitted transformer shapes are verified
def verify_transformers(scaler, pca):

    if (
        getattr(scaler, "n_features_in_", None)
        != EXPECTED_FEATURE_DIMENSIONS
    ):
        raise RuntimeError(
            "StandardScaler has incorrect feature dimensions."
        )

    if (
        getattr(pca, "n_features_in_", None)
        != EXPECTED_FEATURE_DIMENSIONS
    ):
        raise RuntimeError(
            "PCA has incorrect input dimensions."
        )

    if (
        getattr(pca, "n_components_", None)
        != EXPECTED_PCA_COMPONENTS
    ):
        raise RuntimeError(
            "PCA must contain exactly 256 components."
        )

    if pca.components_.shape != (
        EXPECTED_PCA_COMPONENTS,
        EXPECTED_FEATURE_DIMENSIONS,
    ):
        raise RuntimeError(
            "PCA component matrix has an invalid shape."
        )


# 9. Previously verified Stage 1 transformers may be reused
def load_stage1_transformers(partition_id):

    if partition_id >= 5:
        return None

    cache_file = (
        STAGE1_CACHE_DIR / f"p{partition_id:03d}.joblib"
    )

    if not cache_file.is_file():
        return None

    common_hashes = {
        "manifest": file_sha256(MANIFEST_FILE),
        "clean_features": file_sha256(
            get_feature_path("clean")
        ),
        "search_plan": file_sha256(PLAN_FILE),
    }

    expected_hashes = get_source_hashes(
        partition_id,
        common_hashes,
    )

    cached = joblib.load(
        cache_file,
        mmap_mode="r",
    )

    if (
        cached["version"] != 1
        or cached["partition"] != partition_id
        or cached["seed"] != 1000 + partition_id
        or cached["source_hashes"] != expected_hashes
    ):
        raise RuntimeError(
            f"Stage 1 cache verification failed: "
            f"p{partition_id:03d}"
        )

    scaler = cached["scaler"]
    pca = cached["pca"]

    verify_transformers(
        scaler,
        pca,
    )

    return scaler, pca


# 10. A fitted Stage 2 transformer cache is saved atomically
def save_transformers(path, payload):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.stem + "_",
        suffix=".joblib.tmp",
        dir=path.parent,
    )

    os.close(descriptor)

    temporary_path = Path(
        temporary_name
    )

    try:

        joblib.dump(
            payload,
            temporary_path,
            compress=0,
        )

        os.replace(
            temporary_path,
            path,
        )

    finally:

        if temporary_path.exists():
            temporary_path.unlink()


# 11. Scaler and PCA are loaded or fitted using clean training only
def load_or_fit_transformers(
    partition_id,
    seed,
    X_train,
):

    cache_file = (
        STAGE2_CACHE_DIR / f"p{partition_id:03d}.joblib"
    )

    source_hashes = get_partition_source_hashes(
        partition_id
    )

    if cache_file.is_file():

        cached = joblib.load(
            cache_file,
            mmap_mode="r",
        )

        if (
            cached["version"] != 1
            or cached["partition"] != partition_id
            or cached["seed"] != seed
            or cached["source_hashes"] != source_hashes
        ):
            raise RuntimeError(
                "Stage 2 preprocessing cache does not match "
                "the frozen source files."
            )

        scaler = cached["scaler"]
        pca = cached["pca"]

        verify_transformers(
            scaler,
            pca,
        )

        return scaler, pca, "existing_stage2_cache"

    # 12. Validated Stage 1 transformers are reused when available
    stage1_transformers = load_stage1_transformers(
        partition_id
    )

    if stage1_transformers is not None:

        scaler, pca = stage1_transformers

        origin = "verified_stage1_cache"

    else:

        # 13. StandardScaler is fitted on clean training features only
        scaler = fit_clean_scaler(
            X_train
        )

        X_train_scaled = transform_features(
            scaler,
            X_train,
        )

        # 14. PCA is fitted on scaled clean training features only
        pca = fit_clean_pca(
            X_train_scaled
        )

        origin = "fitted_clean_training_only"

    verify_transformers(
        scaler,
        pca,
    )

    # 15. Only fitted transformations and provenance are cached
    payload = {
        "version": 1,
        "partition": partition_id,
        "seed": seed,
        "source_hashes": source_hashes,
        "scaler": scaler,
        "pca": pca,
        "origin": origin,
    }

    save_transformers(
        cache_file,
        payload,
    )

    return scaler, pca, origin


# 16. A complete partition is prepared for subsequent training
def prepare_stage2_partition(partition_id):

    if not 0 <= partition_id < EXPECTED_PARTITIONS:
        raise ValueError(
            "Stage 2 partition must be between 0 and 99."
        )

    clean = prepare_clean_partition(
        partition_id
    )

    if clean.seed != 1000 + partition_id:
        raise RuntimeError(
            "Frozen partition seed mismatch."
        )

    scaler, pca, origin = load_or_fit_transformers(
        partition_id,
        clean.seed,
        clean.X_train,
    )

    # 17. Clean validation is transformed without refitting
    X_train_scaled = transform_features(
        scaler,
        clean.X_train,
    )

    X_val_scaled = transform_features(
        scaler,
        clean.X_val,
    )

    # 18. The same fitted PCA is reused for training and validation
    X_train_pca256 = project_features(
        pca,
        X_train_scaled,
    )

    X_val_pca256 = project_features(
        pca,
        X_val_scaled,
    )

    prepared = Stage2PreparedPartition(
        partition_id=partition_id,
        seed=clean.seed,
        train_idx=clean.train_idx,
        val_idx=clean.val_idx,
        test_idx=clean.test_idx,
        y_train=clean.y_train,
        y_val=clean.y_val,
        scaler=scaler,
        pca=pca,
        X_train_scaled=X_train_scaled,
        X_val_scaled=X_val_scaled,
        X_train_pca256=X_train_pca256,
        X_val_pca256=X_val_pca256,
    )

    print(
        f"Partition p{partition_id:03d}: "
        f"preprocessing ready | source={origin}"
    )

    return prepared


# 19. Selected PCA training and validation matrices are returned
def get_clean_training_views(prepared, pca_dim):

    if pca_dim not in PCA_DIMENSIONS:
        raise ValueError(
            "The PCA dimension is not in the frozen grid."
        )

    X_train = select_pca_configuration(
        prepared.X_train_scaled,
        prepared.X_train_pca256,
        pca_dim,
    )

    X_val = select_pca_configuration(
        prepared.X_val_scaled,
        prepared.X_val_pca256,
        pca_dim,
    )

    return X_train, X_val


# 20. A test condition is transformed using the fitted training transforms
def transform_test_condition(prepared, condition):

    # The condition array is accessed only after scaler and PCA fitting.
    condition_features = load_feature_array(
        condition
    )

    X_test = select_feature_rows(
        condition_features,
        prepared.test_idx,
    )

    X_test_scaled = transform_features(
        prepared.scaler,
        X_test,
    )

    X_test_pca256 = project_features(
        prepared.pca,
        X_test_scaled,
    )

    # Both views are returned to avoid repeating the transformation
    # separately for each classifier.
    return X_test_scaled, X_test_pca256


# 21. The existing frozen preprocessing interface is verified cheaply
def validate_interface():

    stage1_file = (
        STAGE1_CACHE_DIR / "p000.joblib"
    )

    if not stage1_file.is_file():
        raise FileNotFoundError(
            stage1_file
        )

    reference = joblib.load(
        stage1_file,
        mmap_mode="r",
    )

    expected_hashes = get_source_hashes(
        0,
        {
            "manifest": file_sha256(MANIFEST_FILE),
            "clean_features": file_sha256(
                get_feature_path("clean")
            ),
            "search_plan": file_sha256(PLAN_FILE),
        },
    )

    if reference["source_hashes"] != expected_hashes:
        raise RuntimeError(
            "The reference Stage 1 cache is not valid."
        )

    scaler = reference["scaler"]
    pca = reference["pca"]

    verify_transformers(
        scaler,
        pca,
    )

    # 22. A small frozen training sample is transformed without fitting
    raw_clean = load_feature_array(
        "clean"
    )

    sample_indices = np.asarray(
        reference["train_idx"][:4],
        dtype=np.int64,
    )

    sample = select_feature_rows(
        raw_clean,
        sample_indices,
    )

    scaled = transform_features(
        scaler,
        sample,
    )

    expected_scaled = np.asarray(
        reference["X_train_scaled"][:4]
    )

    if not np.allclose(
        scaled,
        expected_scaled,
        rtol=1e-4,
        atol=1e-4,
    ):
        raise RuntimeError(
            "StandardScaler reuse does not match the frozen cache."
        )

    # 23. PCA reuse and component slicing are validated
    projected = project_features(
        pca,
        scaled,
    )

    expected_projected = np.asarray(
        reference["X_train_pca256"][:4]
    )

    if not np.allclose(
        projected,
        expected_projected,
        rtol=1e-4,
        atol=1e-4,
    ):
        raise RuntimeError(
            "PCA reuse does not match the frozen cache."
        )

    for pca_dim in PCA_DIMENSIONS:

        selected = select_pca_configuration(
            scaled,
            projected,
            pca_dim,
        )

        expected_dimensions = (
            EXPECTED_FEATURE_DIMENSIONS
            if pca_dim is None
            else pca_dim
        )

        if selected.shape != (
            len(sample_indices),
            expected_dimensions,
        ):
            raise RuntimeError(
                f"Invalid PCA selection: {pca_dim}"
            )

    print("TASK 5.6.2 - PREPROCESSING INTERFACE VALIDATION")
    print("=" * 60)
    print("Clean training feature dimensions: 2048/2048")
    print("StandardScaler reuse: PASSED")
    print("PCA component reuse: PASSED")
    print("PCA settings verified: 6/6")
    print("Frozen cache provenance: PASSED")
    print("New PCA fitting performed: No")
    print("Test data used for fitting: No")
    print("PREPROCESSING INTERFACE VALIDATION: PASSED")


# 24. A partition can be prepared after Stage 1 execution
def prepare_partition_command(partition_id):

    if SUPERVISOR_LOCK.exists():
        raise RuntimeError(
            "Stage 1 supervisor is active. "
            "Do not start additional PCA fitting now."
        )

    print("TASK 5.6.2 - PARTITION PREPROCESSING")
    print("=" * 60)

    prepared = prepare_stage2_partition(
        partition_id
    )

    for pca_dim in PCA_DIMENSIONS:

        X_train, X_val = get_clean_training_views(
            prepared,
            pca_dim,
        )

        expected_dimensions = (
            EXPECTED_FEATURE_DIMENSIONS
            if pca_dim is None
            else pca_dim
        )

        if (
            X_train.shape[1] != expected_dimensions
            or X_val.shape[1] != expected_dimensions
        ):
            raise RuntimeError(
                "Prepared PCA dimensions are incorrect."
            )

    print("PCA configurations: 6/6")
    print("Clean training preprocessing: PASSED")
    print("Clean validation preprocessing: PASSED")
    print("Test data used for fitting: No")
    print("PARTITION PREPROCESSING: PASSED")


# 25. The requested operation is executed
def main():

    arguments = get_arguments()

    if arguments.action == "validate-interface":
        validate_interface()

    elif arguments.action == "prepare":
        prepare_partition_command(
            arguments.partition
        )


if __name__ == "__main__":
    main()
