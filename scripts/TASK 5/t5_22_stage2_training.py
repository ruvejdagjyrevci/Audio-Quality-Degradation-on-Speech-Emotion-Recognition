
# Stage 2 classifiers are trained using selected clean-speech configurations.

# 1. Required libraries are imported
import argparse
import math
import time

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from threadpoolctl import threadpool_limits

from t5_06_classifier_factory import build_classifier

from t5_07_mlp_early_stopping import (
    fit_mlp_with_early_stopping,
)

from t5_08_result_recorder import (
    EMOTIONS,
    calculate_metrics,
)

from t5_20_stage2_schedule import (
    load_selected_configurations,
)

from t5_21_stage2_preprocessing import (
    get_clean_training_views,
    prepare_stage2_partition,
)


# 2. Project paths and experimental settings are defined
ROOT = Path(__file__).resolve().parents[2]

SUPERVISOR_LOCK = (
    ROOT / "outputs/TASK 5/selection/stage1_supervisor.lock"
)

CLASSIFIERS = (
    "SVM",
    "k-NN",
    "Random Forest",
    "MLP",
)

PCA_DIMENSIONS = (
    None,
    16,
    32,
    64,
    128,
    256,
)

RANDOM_STATE = 42

MLP_MAX_EPOCHS = 300
MLP_PATIENCE = 15


# 3. A structured fitted-model result is defined
@dataclass
class Stage2ModelFit:

    classifier: str
    partition_id: int
    seed: int
    pca_dim: int | None
    hyperparameters: dict

    model: object

    val_accuracy: float
    val_macro_f1: float
    val_f1_per_class: dict

    fit_seconds: float

    best_epoch: int | None
    epochs_trained: int | None


# 4. Command-line arguments are defined
def get_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--action",
        choices=(
            "validate-interface",
            "fit-one",
        ),
        default="validate-interface",
    )

    parser.add_argument(
        "--partition",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--classifier",
        choices=CLASSIFIERS,
        default="k-NN",
    )

    return parser.parse_args()


# 5. Selected classifier hyperparameters are normalized
def normalize_parameters(classifier, parameters):

    if not isinstance(parameters, dict):
        raise TypeError(
            "Selected hyperparameters must be a dictionary."
        )

    normalized = dict(parameters)

    if classifier == "MLP":

        hidden_layers = normalized.get(
            "hidden_layer_sizes"
        )

        if not isinstance(
            hidden_layers,
            (list, tuple),
        ):
            raise ValueError(
                "MLP hidden layers must be a list or tuple."
            )

        if (
            not hidden_layers
            or any(
                not isinstance(value, int)
                or value <= 0
                for value in hidden_layers
            )
        ):
            raise ValueError(
                "Invalid MLP hidden-layer dimensions."
            )

        normalized["hidden_layer_sizes"] = tuple(
            hidden_layers
        )

    return normalized


# 6. A selected classifier is constructed without fitting
def create_selected_classifier(classifier, configuration):

    if classifier not in CLASSIFIERS:
        raise ValueError(
            "Unsupported Stage 2 classifier."
        )

    if configuration["pca_dim"] not in PCA_DIMENSIONS:
        raise ValueError(
            "Unsupported selected PCA dimension."
        )

    if configuration["random_state"] != RANDOM_STATE:
        raise ValueError(
            "Unexpected classifier random state."
        )

    parameters = normalize_parameters(
        classifier,
        configuration["hyperparameters"],
    )

    model = build_classifier(
        classifier,
        parameters,
        random_state=RANDOM_STATE,
    )

    actual_parameters = model.get_params()

    # 7. All selected hyperparameters are checked
    for name, value in parameters.items():

        if actual_parameters.get(name) != value:
            raise RuntimeError(
                f"Classifier parameter mismatch: "
                f"{classifier}, {name}"
            )

    # 8. Required SVM class weighting is verified
    if classifier == "SVM":

        if actual_parameters["class_weight"] != "balanced":
            raise RuntimeError(
                "SVM must use balanced class weights."
            )

    # 9. Required Random Forest class weighting is verified
    if classifier == "Random Forest":

        if (
            actual_parameters["class_weight"]
            != "balanced_subsample"
        ):
            raise RuntimeError(
                "Random Forest must use balanced_subsample."
            )

    # 10. Internal MLP early stopping must remain disabled
    if classifier == "MLP":

        if actual_parameters["early_stopping"] is not False:
            raise RuntimeError(
                "Internal MLP early stopping must be disabled."
            )

    return model


# 11. Clean training and validation data are validated
def verify_training_data(
    prepared,
    X_train,
    X_val,
    pca_dim,
):

    expected_dimensions = (
        2048
        if pca_dim is None
        else pca_dim
    )

    if (
        X_train.ndim != 2
        or X_val.ndim != 2
        or X_train.shape[1] != expected_dimensions
        or X_val.shape[1] != expected_dimensions
    ):
        raise RuntimeError(
            "Incorrect training or validation dimensions."
        )

    if (
        len(X_train) != len(prepared.y_train)
        or len(X_val) != len(prepared.y_val)
    ):
        raise RuntimeError(
            "Training or validation label alignment failed."
        )

    if (
        not np.isfinite(X_train).all()
        or not np.isfinite(X_val).all()
    ):
        raise RuntimeError(
            "Non-finite training or validation features."
        )

    if set(np.unique(prepared.y_train)) != set(EMOTIONS):
        raise RuntimeError(
            "All six emotions must appear in clean training."
        )

    if set(np.unique(prepared.y_val)) != set(EMOTIONS):
        raise RuntimeError(
            "All six emotions must appear in clean validation."
        )


# 12. One selected classifier is trained using clean features
def fit_stage2_clean_model(
    prepared,
    classifier,
    configuration,
):

    pca_dim = configuration["pca_dim"]

    X_train, X_val = get_clean_training_views(
        prepared,
        pca_dim,
    )

    verify_training_data(
        prepared,
        X_train,
        X_val,
        pca_dim,
    )

    model = create_selected_classifier(
        classifier,
        configuration,
    )

    best_epoch = None
    epochs_trained = None

    start = time.perf_counter()

    # 13. Numerical computation is restricted to one thread
    with threadpool_limits(limits=1):

        if classifier == "MLP":

            # 14. MLP uses the designated clean validation split
            training = fit_mlp_with_early_stopping(
                model,
                X_train,
                prepared.y_train,
                X_val,
                prepared.y_val,
                max_epochs=MLP_MAX_EPOCHS,
                patience=MLP_PATIENCE,
            )

            # The best validation model state is restored.
            model = training.model

            best_epoch = training.best_epoch

            epochs_trained = training.epochs_trained

        else:

            # 15. SVM, k-NN, and RF use ordinary model fitting
            model.fit(
                X_train,
                prepared.y_train,
            )

        fit_seconds = (
            time.perf_counter() - start
        )

        # 16. Predictions are generated on clean validation only
        validation_predictions = model.predict(
            X_val
        )

    # 17. The expected emotion classes are verified
    if set(model.classes_) != set(EMOTIONS):
        raise RuntimeError(
            "The fitted classifier must contain six emotions."
        )

    validation_metrics = calculate_metrics(
        prepared.y_val,
        validation_predictions,
    )

    if (
        not math.isfinite(fit_seconds)
        or fit_seconds < 0
    ):
        raise RuntimeError(
            "Invalid classifier fitting duration."
        )

    if (
        not math.isfinite(validation_metrics["accuracy"])
        or not math.isfinite(validation_metrics["macro_f1"])
    ):
        raise RuntimeError(
            "Non-finite clean-validation metric."
        )

    # 18. The fitted model and validation information are returned
    return Stage2ModelFit(
        classifier=classifier,
        partition_id=prepared.partition_id,
        seed=prepared.seed,
        pca_dim=pca_dim,
        hyperparameters=dict(
            configuration["hyperparameters"]
        ),
        model=model,
        val_accuracy=validation_metrics["accuracy"],
        val_macro_f1=validation_metrics["macro_f1"],
        val_f1_per_class=validation_metrics["per_class_f1"],
        fit_seconds=fit_seconds,
        best_epoch=best_epoch,
        epochs_trained=epochs_trained,
    )


# 19. The classifier and PCA interfaces are tested without training
def validate_interface():

    # All examples use configurations from the approved grids.
    # Mandatory fixed class-weight parameters are included.
    examples = {
        "SVM": {
            "pca_dim": 64,
            "random_state": 42,
            "hyperparameters": {
                "kernel": "linear",
                "C": 1.0,
                "class_weight": "balanced",
            },
        },
        "k-NN": {
            "pca_dim": 32,
            "random_state": 42,
            "hyperparameters": {
                "n_neighbors": 5,
                "metric": "cosine",
                "weights": "distance",
            },
        },
        "Random Forest": {
            "pca_dim": 128,
            "random_state": 42,
            "hyperparameters": {
                "n_estimators": 300,
                "max_depth": None,
                "max_features": "sqrt",
                "min_samples_leaf": 1,
                "class_weight": "balanced_subsample",
            },
        },
        "MLP": {
            "pca_dim": 64,
            "random_state": 42,
            "hyperparameters": {
                "hidden_layer_sizes": [256, 128],
                "alpha": 0.001,
                "learning_rate_init": 0.001,
            },
        },
    }

    # 20. Lightweight synthetic arrays are used for shape checks
    sample = SimpleNamespace(
        X_train_scaled=np.zeros(
            (12, 2048),
            dtype=np.float32,
        ),
        X_val_scaled=np.zeros(
            (6, 2048),
            dtype=np.float32,
        ),
        X_train_pca256=np.zeros(
            (12, 256),
            dtype=np.float32,
        ),
        X_val_pca256=np.zeros(
            (6, 256),
            dtype=np.float32,
        ),
    )

    print("TASK 5.6.3 - CLEAN MODEL TRAINING INTERFACE")
    print("=" * 60)

    # 21. All four classifier constructors are verified
    for classifier in CLASSIFIERS:

        configuration = examples[classifier]

        model = create_selected_classifier(
            classifier,
            configuration,
        )

        X_train, X_val = get_clean_training_views(
            sample,
            configuration["pca_dim"],
        )

        expected_dimensions = configuration["pca_dim"]

        if (
            X_train.shape != (12, expected_dimensions)
            or X_val.shape != (6, expected_dimensions)
        ):
            raise RuntimeError(
                f"Invalid preprocessing view for {classifier}."
            )

        print(
            f"{classifier}: "
            f"{model.__class__.__name__} - PASSED"
        )

    # 22. All six PCA settings are verified
    for pca_dim in PCA_DIMENSIONS:

        X_train, X_val = get_clean_training_views(
            sample,
            pca_dim,
        )

        dimensions = (
            2048
            if pca_dim is None
            else pca_dim
        )

        if (
            X_train.shape != (12, dimensions)
            or X_val.shape != (6, dimensions)
        ):
            raise RuntimeError(
                f"Invalid PCA view: {pca_dim}"
            )

    # 23. Required classifier settings are verified independently
    svm = create_selected_classifier(
        "SVM",
        examples["SVM"],
    )

    forest = create_selected_classifier(
        "Random Forest",
        examples["Random Forest"],
    )

    mlp = create_selected_classifier(
        "MLP",
        examples["MLP"],
    )

    if svm.get_params()["class_weight"] != "balanced":
        raise RuntimeError(
            "SVM class weighting verification failed."
        )

    if (
        forest.get_params()["class_weight"]
        != "balanced_subsample"
    ):
        raise RuntimeError(
            "Random Forest class weighting verification failed."
        )

    if mlp.get_params()["early_stopping"] is not False:
        raise RuntimeError(
            "MLP early-stopping configuration failed."
        )

    if (
        mlp.get_params()["solver"] != "adam"
        or mlp.get_params()["activation"] != "relu"
        or mlp.get_params()["batch_size"] != 64
    ):
        raise RuntimeError(
            "MLP fixed training settings are incorrect."
        )

    print("Classifiers reconstructed: 4/4")
    print("PCA views verified: 6/6")
    print("SVM class weighting: PASSED")
    print("Random Forest class weighting: PASSED")
    print("MLP manual early-stopping configuration: PASSED")
    print("Model training performed: No")
    print("Test data accessed: No")
    print("CLEAN MODEL TRAINING INTERFACE: PASSED")


# 24. One real model may be verified after Stage 1 is complete
def fit_one_partition_model(partition_id, classifier):

    if SUPERVISOR_LOCK.exists():
        raise RuntimeError(
            "Stage 1 supervisor is active. "
            "Stage 2 fitting is not permitted yet."
        )

    if not 0 <= partition_id < 100:
        raise ValueError(
            "Partition must be between 0 and 99."
        )

    # 25. The final selected configurations are loaded
    selected = load_selected_configurations()

    # 26. The frozen partition is prepared using clean training data
    prepared = prepare_stage2_partition(
        partition_id
    )

    # 27. The selected model is fitted and validated
    result = fit_stage2_clean_model(
        prepared,
        classifier,
        selected[classifier],
    )

    print()
    print("TASK 5.6.3 - SINGLE-MODEL TRAINING VERIFICATION")
    print("=" * 60)

    print(f"Classifier: {classifier}")
    print(f"Partition: p{partition_id:03d}")
    print(f"PCA dimension: {result.pca_dim}")
    print(f"Validation accuracy: {result.val_accuracy:.6f}")
    print(f"Validation macro-F1: {result.val_macro_f1:.6f}")
    print(f"Fit seconds: {result.fit_seconds:.2f}")

    if classifier == "MLP":

        print(
            f"Best epoch: {result.best_epoch}"
        )

        print(
            f"Epochs trained: {result.epochs_trained}"
        )

    print("Test data accessed: No")
    print("SINGLE-MODEL TRAINING: PASSED")


# 28. The requested operation is executed
def main():

    arguments = get_arguments()

    if arguments.action == "validate-interface":

        validate_interface()

    elif arguments.action == "fit-one":

        fit_one_partition_model(
            arguments.partition,
            arguments.classifier,
        )


if __name__ == "__main__":
    main()
