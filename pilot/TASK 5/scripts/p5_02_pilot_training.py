# Four classifiers are trained on the full clean pilot partition and validated.

# 1. Required libraries are imported
import csv
import hashlib
import json
import os
import sys
import tempfile
import time

from pathlib import Path

import joblib
import numpy as np

from threadpoolctl import threadpool_limits


# 2. Project paths are defined
PROJECT_ROOT = Path(__file__).resolve().parents[3]

TASK5_SCRIPTS = PROJECT_ROOT / "scripts/TASK 5"

sys.path.insert(0, str(TASK5_SCRIPTS))

OUTPUT_DIR = (
    PROJECT_ROOT
    / "pilot/TASK 5/output/p005"
)

MODEL_DIR = OUTPUT_DIR / "models"

PREPROCESSING_FILE = OUTPUT_DIR / "preprocessing.joblib"
SUMMARY_FILE = OUTPUT_DIR / "pilot_training_summary.csv"


# 3. Existing classification pipeline functions are imported
from t5_03_mismatched_data import prepare_clean_partition

from t5_04_standard_scaler import (
    scale_clean_partition,
)

from t5_05_pca import (
    fit_clean_pca,
    project_features,
    select_pca_configuration,
)

from t5_06_classifier_factory import (
    build_classifier,
    get_classifier_grids,
)

from t5_07_mlp_early_stopping import (
    fit_mlp_with_early_stopping,
)

from t5_08_result_recorder import (
    EMOTIONS,
    calculate_metrics,
)


# 4. Frozen pilot and reproducibility settings are defined
PILOT_PARTITION = 5
PILOT_SEED = 1005

RANDOM_SEED = 42

EXPECTED_TRAIN = 5235
EXPECTED_VAL = 731

EXPECTED_DIMENSIONS = 2048
MAX_PCA_COMPONENTS = 256


# 5. Fixed pilot classifier configurations are defined
PILOT_CONFIGURATIONS = {
    "SVM": {
        "parameters": {
            "kernel": "rbf",
            "C": 1,
            "gamma": "scale",
            "class_weight": "balanced",
        },
        "pca_dim": 64,
        "filename": "svm.joblib",
    },

    "k-NN": {
        "parameters": {
            "n_neighbors": 11,
            "weights": "distance",
            "metric": "euclidean",
        },
        "pca_dim": 32,
        "filename": "knn.joblib",
    },

    "Random Forest": {
        "parameters": {
            "n_estimators": 300,
            "max_depth": 10,
            "max_features": "sqrt",
            "min_samples_leaf": 3,
            "class_weight": "balanced_subsample",
        },
        "pca_dim": 128,
        "filename": "random_forest.joblib",
    },

    "MLP": {
        "parameters": {
            "hidden_layer_sizes": (256,),
            "alpha": 1e-3,
            "learning_rate_init": 3e-4,
        },
        "pca_dim": 64,
        "filename": "mlp.joblib",
    },
}


# 6. Pilot training summary columns are defined
SUMMARY_COLUMNS = [
    "classifier",
    "partition",
    "seed",
    "pca_dim",
    "hyperparams_json",
    "train_samples",
    "val_samples",
    "val_accuracy",
    "val_macro_f1",
    "val_f1_per_class_json",
    "fit_seconds",
    "epochs_trained",
    "best_epoch",
    "stopped_early",
    "model_file",
]


# 7. A function for saving an artifact atomically is defined
def save_joblib_atomic(value, destination):

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_file = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as file:
            temporary_file = Path(file.name)

        joblib.dump(
            value,
            temporary_file,
            compress=3,
        )

        os.replace(
            temporary_file,
            destination,
        )

    finally:
        if (
            temporary_file is not None
            and temporary_file.exists()
        ):
            temporary_file.unlink()


# 8. A function for saving the training summary atomically is defined
def save_summary_atomic(rows):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_file = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            suffix=".tmp",
            dir=OUTPUT_DIR,
            delete=False,
        ) as file:

            temporary_file = Path(file.name)

            writer = csv.DictWriter(
                file,
                fieldnames=SUMMARY_COLUMNS,
            )

            writer.writeheader()
            writer.writerows(rows)

            file.flush()
            os.fsync(file.fileno())

        os.replace(
            temporary_file,
            SUMMARY_FILE,
        )

    finally:
        if (
            temporary_file is not None
            and temporary_file.exists()
        ):
            temporary_file.unlink()


# 9. A function for validating cached pilot metadata is defined
def validate_cache_metadata(
    artifact,
    partition_signature,
):

    if (
        artifact["partition"] != PILOT_PARTITION
        or artifact["seed"] != PILOT_SEED
        or artifact["signature"] != partition_signature
    ):
        raise ValueError(
            "Existing pilot artifact does not match the frozen partition."
        )


# 10. A function for running full pilot training is defined
def run_pilot_training():

    print("\nTASK 5.4.2 - PILOT CLASSIFIER TRAINING")
    print("=" * 65)

    checks = {}

    # 11. The complete clean pilot partition is prepared
    prepared = prepare_clean_partition(
        PILOT_PARTITION
    )

    checks["Correct frozen pilot partition is loaded"] = (
        prepared.partition_id == PILOT_PARTITION
        and prepared.seed == PILOT_SEED
    )

    checks["Complete training and validation splits are used"] = (
        len(prepared.y_train) == EXPECTED_TRAIN
        and len(prepared.y_val) == EXPECTED_VAL
        and prepared.X_train.shape
        == (EXPECTED_TRAIN, EXPECTED_DIMENSIONS)
        and prepared.X_val.shape
        == (EXPECTED_VAL, EXPECTED_DIMENSIONS)
    )

    checks["All six emotions are present in training"] = (
        set(prepared.y_train.tolist()) == set(EMOTIONS)
    )

    # 12. A signature identifies the frozen partition and label order
    signature_builder = hashlib.sha256()

    for values in (
        prepared.train_idx,
        prepared.val_idx,
        prepared.y_train,
        prepared.y_val,
    ):
        signature_builder.update(
            np.asarray(values).tobytes()
        )

    partition_signature = signature_builder.hexdigest()

    # 13. The selected configurations are checked against the approved grids
    approved_grids = get_classifier_grids()

    checks["Four pilot classifiers are configured"] = (
        set(PILOT_CONFIGURATIONS) == set(approved_grids)
    )

    checks["All pilot configurations belong to approved grids"] = (
        all(
            configuration["parameters"]
            in approved_grids[name]
            for name, configuration
            in PILOT_CONFIGURATIONS.items()
        )
    )

    if not all(checks.values()):
        raise RuntimeError(
            "Pilot input or configuration validation failed."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 14. Clean-training preprocessing is fitted or reused
    if PREPROCESSING_FILE.is_file():

        print("\nLoading existing pilot preprocessing...")

        cached = joblib.load(
            PREPROCESSING_FILE
        )

        validate_cache_metadata(
            cached,
            partition_signature,
        )

        scaler = cached["scaler"]
        pca = cached["pca"]

    else:

        print("\nFitting clean-training StandardScaler...")

        scaler, _, _ = scale_clean_partition(
            prepared
        )

        print("Fitting clean-training PCA (256 components)...")

        X_train_scaled_initial = scaler.transform(
            prepared.X_train
        )

        pca = fit_clean_pca(
            X_train_scaled_initial
        )

        preprocessing_artifact = {
            "partition": PILOT_PARTITION,
            "seed": PILOT_SEED,
            "signature": partition_signature,
            "scaler": scaler,
            "pca": pca,
        }

        save_joblib_atomic(
            preprocessing_artifact,
            PREPROCESSING_FILE,
        )

    checks["Scaler uses only clean training recordings"] = (
        scaler.n_samples_seen_ == EXPECTED_TRAIN
    )

    checks["PCA uses only clean training recordings"] = (
        pca.n_samples_ == EXPECTED_TRAIN
        and pca.n_components_ == MAX_PCA_COMPONENTS
    )

    # 15. Clean training and validation features are transformed
    with threadpool_limits(limits=1):

        X_train_scaled = scaler.transform(
            prepared.X_train
        )

        X_val_scaled = scaler.transform(
            prepared.X_val
        )

        X_train_pca = project_features(
            pca,
            X_train_scaled,
        )

        X_val_pca = project_features(
            pca,
            X_val_scaled,
        )

    checks["Preprocessed data have valid dimensions"] = (
        X_train_pca.shape == (EXPECTED_TRAIN, 256)
        and X_val_pca.shape == (EXPECTED_VAL, 256)
        and np.isfinite(X_train_pca).all()
        and np.isfinite(X_val_pca).all()
    )

    if not all(checks.values()):
        raise RuntimeError(
            "Pilot preprocessing validation failed."
        )

    # 16. The four clean-speech classifiers are trained or reused
    results = []

    for classifier_name, configuration in PILOT_CONFIGURATIONS.items():

        parameters = configuration["parameters"]
        pca_dim = configuration["pca_dim"]

        model_file = MODEL_DIR / configuration["filename"]

        X_train_selected = select_pca_configuration(
            X_train_scaled,
            X_train_pca,
            pca_dim,
        )

        X_val_selected = select_pca_configuration(
            X_val_scaled,
            X_val_pca,
            pca_dim,
        )

        print()
        print("-" * 65)
        print(f"Classifier: {classifier_name}")
        print(f"PCA dimensions: {pca_dim}")

        # 17. A previously completed model is reused when valid
        if model_file.is_file():

            artifact = joblib.load(
                model_file
            )

            validate_cache_metadata(
                artifact,
                partition_signature,
            )

            if (
                artifact["parameters"] != parameters
                or artifact["pca_dim"] != pca_dim
            ):
                raise ValueError(
                    f"Cached {classifier_name} configuration mismatch."
                )

            model = artifact["model"]
            fit_seconds = artifact["fit_seconds"]
            training_details = artifact["training"]

            print("Status: Existing fitted model reused")

        else:

            # 18. The selected classifier is constructed
            model = build_classifier(
                classifier_name,
                parameters,
                random_state=RANDOM_SEED,
            )

            if classifier_name == "SVM":

                # The SVM cache is a performance setting, not a
                # hyperparameter-search configuration.
                model.set_params(
                    cache_size=1000
                )

            print("Status: Training on complete clean split")

            start = time.perf_counter()

            # 19. MLP uses manual clean-validation early stopping
            with threadpool_limits(limits=1):

                if classifier_name == "MLP":

                    mlp_result = fit_mlp_with_early_stopping(
                        model,
                        X_train_selected,
                        prepared.y_train,
                        X_val_selected,
                        prepared.y_val,
                    )

                    model = mlp_result.model

                    training_details = {
                        "epochs_trained": mlp_result.epochs_trained,
                        "best_epoch": mlp_result.best_epoch,
                        "stopped_early": mlp_result.stopped_early,
                        "best_val_macro_f1": (
                            mlp_result.best_val_macro_f1
                        ),
                    }

                else:

                    model.fit(
                        X_train_selected,
                        prepared.y_train,
                    )

                    training_details = {
                        "epochs_trained": "",
                        "best_epoch": "",
                        "stopped_early": "",
                    }

            fit_seconds = time.perf_counter() - start

            # 20. The completed model is saved for later pilot evaluations
            artifact = {
                "partition": PILOT_PARTITION,
                "seed": PILOT_SEED,
                "signature": partition_signature,
                "parameters": parameters,
                "pca_dim": pca_dim,
                "model": model,
                "fit_seconds": fit_seconds,
                "training": training_details,
            }

            save_joblib_atomic(
                artifact,
                model_file,
            )

            print("Status: Model saved successfully")

        # 21. Clean validation predictions and metrics are calculated
        predictions = model.predict(
            X_val_selected
        )

        metrics = calculate_metrics(
            prepared.y_val,
            predictions,
        )

        if not (
            np.isfinite(metrics["accuracy"])
            and np.isfinite(metrics["macro_f1"])
            and 0 <= metrics["accuracy"] <= 1
            and 0 <= metrics["macro_f1"] <= 1
        ):
            raise ValueError(
                f"Invalid validation metrics for {classifier_name}."
            )

        if classifier_name == "MLP":

            if not np.isclose(
                metrics["macro_f1"],
                training_details["best_val_macro_f1"],
                atol=1e-12,
            ):
                raise ValueError(
                    "Restored MLP does not match its best validation score."
                )

        # 22. One pilot training record is prepared
        row = {
            "classifier": classifier_name,
            "partition": PILOT_PARTITION,
            "seed": PILOT_SEED,
            "pca_dim": pca_dim,
            "hyperparams_json": json.dumps(
                parameters,
                sort_keys=True,
            ),
            "train_samples": EXPECTED_TRAIN,
            "val_samples": EXPECTED_VAL,
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_f1_per_class_json": json.dumps(
                metrics["per_class_f1"]
            ),
            "fit_seconds": fit_seconds,
            "epochs_trained": training_details["epochs_trained"],
            "best_epoch": training_details["best_epoch"],
            "stopped_early": training_details["stopped_early"],
            "model_file": str(
                model_file.relative_to(PROJECT_ROOT)
            ),
        }

        results.append(row)

        # 23. The summary is checkpointed after each completed model
        save_summary_atomic(
            results
        )

        print(
            f"Validation accuracy: {metrics['accuracy']:.4f}"
        )

        print(
            f"Validation macro-F1: {metrics['macro_f1']:.4f}"
        )

        print(
            f"Fit duration: {fit_seconds:.2f} seconds"
        )

        if classifier_name == "MLP":

            print(
                f"Best epoch: {training_details['best_epoch']}"
            )

            print(
                f"Epochs trained: {training_details['epochs_trained']}"
            )

    # 24. Final pilot training artifacts are verified
    checks["All four pilot models are saved"] = (
        all(
            (MODEL_DIR / configuration["filename"]).is_file()
            for configuration in PILOT_CONFIGURATIONS.values()
        )
    )

    checks["Four pilot training records are available"] = (
        len(results) == 4
    )

    checks["All pilot validation metrics are finite"] = (
        all(
            np.isfinite(row["val_accuracy"])
            and np.isfinite(row["val_macro_f1"])
            for row in results
        )
    )

    checks["All saved models use the frozen pilot partition"] = (
        all(
            row["partition"] == PILOT_PARTITION
            and row["seed"] == PILOT_SEED
            for row in results
        )
    )

    checks["Pilot summary CSV is available"] = (
        SUMMARY_FILE.is_file()
    )

    # 25. Final pilot training results are reported
    print()
    print("PILOT TRAINING SUMMARY")
    print("-" * 65)

    print(
        f"{'Classifier':<18}"
        f"{'PCA':>6}"
        f"{'Val macro-F1':>16}"
        f"{'Fit seconds':>15}"
    )

    for row in results:

        print(
            f"{row['classifier']:<18}"
            f"{row['pca_dim']:>6}"
            f"{row['val_macro_f1']:>16.4f}"
            f"{row['fit_seconds']:>15.2f}"
        )

    print()
    print("VALIDATION RESULTS")
    print("-" * 65)

    # 26. Individual verification checks are reported
    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status:<6} {name}")

    print("-" * 65)

    print(
        f"Checks passed: {sum(checks.values())}/{len(checks)}"
    )

    # 27. The verification outcome is determined
    if all(checks.values()):

        print("\nTASK 5.4.2 VERIFICATION: PASSED")

    else:

        print("\nTASK 5.4.2 VERIFICATION: FAILED")
        raise SystemExit(1)


# 28. The full pilot classifier training is executed
if __name__ == "__main__":
    run_pilot_training()
