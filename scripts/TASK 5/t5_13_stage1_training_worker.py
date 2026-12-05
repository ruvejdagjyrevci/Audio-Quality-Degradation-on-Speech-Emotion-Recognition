# Stage 1 classifier workers are tested with cached clean features and parallel execution.

# 1. Required libraries are imported
import json
import math

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from t5_02_feature_loader import get_feature_path

from t5_05_pca import select_pca_configuration

from t5_06_classifier_factory import build_classifier

from t5_07_mlp_early_stopping import fit_mlp_with_early_stopping

from t5_08_result_recorder import (
    EMOTIONS,
    calculate_metrics,
)

from t5_11_stage1_recorder import (
    PLAN_FILE,
    RESULTS_FILE,
    get_trial_key,
    load_search_plan,
    normalize_result,
)

from t5_12_stage1_preprocessing import file_checksum


# 2. Project paths and smoke-test settings are defined
ROOT = Path(__file__).resolve().parents[2]

CACHE_FILE = (
    ROOT
    / "outputs/TASK 5/selection/preprocessing/p000.joblib"
)

MANIFEST_FILE = ROOT / "outputs/TASK 1/manifest.csv"

PARTITION_FILE = (
    ROOT / "outputs/TASK 2/partitions/p000.json"
)

PARTITION = 0
SEED = 1000

TRAIN_COUNT = 5234
VAL_COUNT = 732

FEATURE_DIMENSIONS = 2048
PCA_DIMENSIONS = 256

WORKERS = 2
RANDOM_STATE = 42

SMOKE_SETTINGS = {
    "SVM": None,
    "k-NN": 32,
    "Random Forest": 128,
    "MLP": 64,
}


# 3. A function for selecting model input dimensions is defined
def select_trial_features(data, pca_dim):

    X_train = select_pca_configuration(
        data["X_train_scaled"],
        data["X_train_pca256"],
        pca_dim,
    )

    X_val = select_pca_configuration(
        data["X_val_scaled"],
        data["X_val_pca256"],
        pca_dim,
    )

    return X_train, X_val


# 4. A reusable Stage 1 training worker is defined
def fit_stage1_trial(planned_row, data):

    classifier = planned_row["classifier"]

    pca_dim = (
        None
        if planned_row["pca_dim"] == ""
        else int(planned_row["pca_dim"])
    )

    parameters = json.loads(
        planned_row["hyperparams_json"]
    )

    # The MLP architecture is restored to its tuple representation.
    if classifier == "MLP":

        parameters["hidden_layer_sizes"] = tuple(
            parameters["hidden_layer_sizes"]
        )

    X_train, X_val = select_trial_features(
        data,
        pca_dim,
    )

    y_train = data["y_train"]
    y_val = data["y_val"]

    with threadpool_limits(limits=1):

        model = build_classifier(
            classifier,
            parameters,
            random_state=RANDOM_STATE,
        )

        if classifier == "Random Forest":

            if model.n_jobs != 1:
                raise RuntimeError(
                    "Random Forest must use one internal worker."
                )

        start = perf_counter()

        # 5. MLP training uses the approved manual early stopping
        if classifier == "MLP":

            training = fit_mlp_with_early_stopping(
                model,
                X_train,
                y_train,
                X_val,
                y_val,
                max_epochs=300,
                patience=15,
            )

            model = training.model

            best_epoch = training.best_epoch
            epochs_trained = training.epochs_trained

        # 6. Other classifiers are fitted on clean training data
        else:

            model.fit(
                X_train,
                y_train,
            )

            best_epoch = ""
            epochs_trained = ""

        fit_seconds = perf_counter() - start

        # 7. Only clean validation predictions are evaluated
        predictions = model.predict(
            X_val
        )

        metrics = calculate_metrics(
            y_val,
            predictions,
        )

    # 8. The fixed emotion order is verified
    if not np.array_equal(
        np.asarray(model.classes_),
        np.asarray(EMOTIONS),
    ):

        raise RuntimeError(
            f"Invalid emotion class ordering: {classifier}"
        )

    # 9. The Stage 1 result is returned to the main process
    return {
        **planned_row,
        "val_accuracy": float(
            metrics["accuracy"]
        ),
        "val_macro_f1": float(
            metrics["macro_f1"]
        ),
        "fit_seconds": float(fit_seconds),
        "best_epoch": best_epoch,
        "epochs_trained": epochs_trained,
    }


# 10. A function for selecting approved smoke-test trials is defined
def select_smoke_trials(plan_rows):

    selected = []

    for classifier, dimension in SMOKE_SETTINGS.items():

        expected_dimension = (
            "" if dimension is None
            else str(dimension)
        )

        matches = [
            row
            for row in plan_rows
            if row["classifier"] == classifier
            and int(row["partition"]) == PARTITION
            and row["pca_dim"] == expected_dimension
        ]

        if not matches:
            raise ValueError(
                f"No planned smoke trial found for {classifier}."
            )

        selected.append(
            matches[0]
        )

    return selected


# 11. The saved preprocessing source files are identified
def get_current_source_hashes():

    source_files = {
        "manifest": MANIFEST_FILE,
        "clean_features": get_feature_path("clean"),
        "search_plan": PLAN_FILE,
        "partition": PARTITION_FILE,
    }

    return {
        name: file_checksum(path)
        for name, path in source_files.items()
    }


# 12. The complete parallel worker smoke test is defined
def verify_parallel_training_worker():

    print("\nTASK 5.5.4 - PARALLEL TRAINING WORKER VERIFICATION")
    print("=" * 65)

    checks = {}

    plan_hash_before = file_checksum(
        PLAN_FILE
    )

    cache_hash_before = file_checksum(
        CACHE_FILE
    )

    results_hash_before = file_checksum(
        RESULTS_FILE
    )

    # 13. The existing p000 preprocessing cache is loaded
    checks["Frozen p000 preprocessing cache is available"] = (
        CACHE_FILE.is_file()
    )

    if not all(checks.values()):
        raise FileNotFoundError(
            "Stage 1 preprocessing cache p000 is missing."
        )

    cache = joblib.load(
        CACHE_FILE,
        mmap_mode="r",
    )

    checks["Frozen cache metadata and partition are correct"] = (
        cache["version"] == 1
        and cache["partition"] == PARTITION
        and cache["seed"] == SEED
    )

    # 14. The frozen source hashes are verified
    current_hashes = get_current_source_hashes()

    checks["Preprocessing source hashes remain correct"] = (
        all(
            value is not None
            for value in current_hashes.values()
        )
        and cache["source_hashes"] == current_hashes
    )

    # 15. Cached clean training and validation data are checked
    data = {
        "X_train_scaled": cache["X_train_scaled"],
        "X_val_scaled": cache["X_val_scaled"],
        "X_train_pca256": cache["X_train_pca256"],
        "X_val_pca256": cache["X_val_pca256"],
        "y_train": cache["y_train"],
        "y_val": cache["y_val"],
    }

    checks["Cached clean feature dimensions are correct"] = (
        data["X_train_scaled"].shape
        == (TRAIN_COUNT, FEATURE_DIMENSIONS)
        and data["X_val_scaled"].shape
        == (VAL_COUNT, FEATURE_DIMENSIONS)
        and data["X_train_pca256"].shape
        == (TRAIN_COUNT, PCA_DIMENSIONS)
        and data["X_val_pca256"].shape
        == (VAL_COUNT, PCA_DIMENSIONS)
    )

    checks["Cached labels contain all six emotions"] = (
        len(data["y_train"]) == TRAIN_COUNT
        and len(data["y_val"]) == VAL_COUNT
        and set(data["y_train"].tolist()) == set(EMOTIONS)
        and set(data["y_val"].tolist()) == set(EMOTIONS)
    )

    checks["No test features or labels are cached"] = (
        not any(
            key.startswith("test_")
            or key in ("X_test", "y_test", "test_idx")
            for key in cache
        )
    )

    # 16. Four representative trials are selected from the frozen plan
    plan_rows, planned_keys = load_search_plan()

    smoke_trials = select_smoke_trials(
        plan_rows
    )

    checks["Four smoke trials are selected from approved plan"] = (
        len(smoke_trials) == 4
        and set(row["classifier"] for row in smoke_trials)
        == set(SMOKE_SETTINGS)
        and all(
            get_trial_key(row) in planned_keys
            for row in smoke_trials
        )
    )

    checks["Selected trials are uniquely identified"] = (
        len({
            get_trial_key(row)
            for row in smoke_trials
        }) == 4
    )

    checks["Both PCA and no-PCA pathways are represented"] = (
        any(row["pca_dim"] == "" for row in smoke_trials)
        and any(row["pca_dim"] != "" for row in smoke_trials)
    )

    if not all(checks.values()):
        raise RuntimeError(
            "Stage 1 worker inputs failed pre-training validation."
        )

    # 17. Four classifier trials are executed using two workers
    print()
    print("PARALLEL TRAINING SMOKE TEST")
    print("-" * 65)
    print("Frozen partition: p000")
    print("Parallel workers:", WORKERS)
    print("Internal numerical threads per worker: 1")
    print("Classifiers:", len(smoke_trials))
    print("Training data: Complete clean split")
    print("Validation data: Complete clean split")
    print("Test data used: No")
    print("Production results modified: No")

    with parallel_config(
        backend="loky",
        n_jobs=WORKERS,
        inner_max_num_threads=1,
    ):

        results = Parallel(
            batch_size=1,
            pre_dispatch="2*n_jobs",
            max_nbytes="1M",
            mmap_mode="r",
        )(
            delayed(fit_stage1_trial)(
                row,
                data,
            )
            for row in smoke_trials
        )

    # 18. All four training results are verified
    checks["All four classifiers complete training"] = (
        len(results) == 4
        and {
            row["classifier"]
            for row in results
        } == set(SMOKE_SETTINGS)
    )

    checks["All smoke results have valid Stage 1 schemas"] = all(
        normalize_result(
            row,
            planned_keys,
        )
        for row in results
    )

    checks["All validation scores are finite and bounded"] = all(
        0.0 <= float(row["val_accuracy"]) <= 1.0
        and 0.0 <= float(row["val_macro_f1"]) <= 1.0
        and math.isfinite(float(row["val_accuracy"]))
        and math.isfinite(float(row["val_macro_f1"]))
        for row in results
    )

    checks["All training times are finite and nonnegative"] = all(
        math.isfinite(float(row["fit_seconds"]))
        and float(row["fit_seconds"]) >= 0.0
        for row in results
    )

    # 19. MLP early stopping and other classifier fields are checked
    mlp_result = next(
        row
        for row in results
        if row["classifier"] == "MLP"
    )

    checks["MLP early stopping metadata are recorded"] = (
        isinstance(mlp_result["best_epoch"], int)
        and isinstance(mlp_result["epochs_trained"], int)
        and 1 <= mlp_result["best_epoch"]
        <= mlp_result["epochs_trained"] <= 300
    )

    checks["Non-MLP epoch fields remain empty"] = all(
        row["best_epoch"] == ""
        and row["epochs_trained"] == ""
        for row in results
        if row["classifier"] != "MLP"
    )

    # 20. Production files are checked for unintended modifications
    checks["Frozen plan remains unchanged"] = (
        file_checksum(PLAN_FILE) == plan_hash_before
    )

    checks["Preprocessing cache remains unchanged"] = (
        file_checksum(CACHE_FILE) == cache_hash_before
    )

    checks["Live Stage 1 results remain unchanged"] = (
        file_checksum(RESULTS_FILE) == results_hash_before
    )

    # 21. Individual smoke-test results are reported
    print()
    print("SMOKE TEST RESULTS")
    print("-" * 75)

    print(
        f"{'Classifier':<17}"
        f"{'PCA':>8}"
        f"{'Val macro-F1':>16}"
        f"{'Fit seconds':>14}"
    )

    for row in results:

        dimension = (
            "None"
            if row["pca_dim"] == ""
            else row["pca_dim"]
        )

        print(
            f"{row['classifier']:<17}"
            f"{dimension:>8}"
            f"{row['val_macro_f1']:>16.4f}"
            f"{row['fit_seconds']:>14.2f}"
        )

    print()
    print("MLP best epoch:", mlp_result["best_epoch"])
    print("MLP epochs trained:", mlp_result["epochs_trained"])
    print("Production results written: 0")

    # 22. Individual verification checks are reported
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

    # 23. The final worker verification status is determined
    if all(checks.values()):

        print("\nTASK 5.5.4 VERIFICATION: PASSED")

    else:

        print("\nTASK 5.5.4 VERIFICATION: FAILED")
        raise SystemExit(1)


# 24. The Stage 1 parallel worker test is executed
if __name__ == "__main__":
    verify_parallel_training_worker()
