# MLP training is controlled using clean-validation macro-F1 and manual early stopping.

# 1. Required libraries are imported
from dataclasses import dataclass

import numpy as np

from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from t5_01_partition_loader import EXPECTED_CLASS_COUNTS

from t5_06_classifier_factory import (
    build_classifier,
    MLP_MAX_EPOCHS,
    MLP_PATIENCE,
)


# 2. Expected training properties are defined
EMOTIONS = tuple(EXPECTED_CLASS_COUNTS.keys())

RANDOM_SEED = 42
MIN_IMPROVEMENT = 0.0


# 3. A structure for recording MLP training results is defined
@dataclass
class MLPTrainingResult:
    model: MLPClassifier
    best_epoch: int
    epochs_trained: int
    best_val_macro_f1: float
    stopped_early: bool
    history: list


# 4. A function for validating MLP training inputs is defined
def validate_training_inputs(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    max_epochs,
    patience,
    min_improvement,
):

    if not isinstance(model, MLPClassifier):
        raise TypeError("Expected an MLPClassifier.")

    if model.solver != "adam" or model.early_stopping:
        raise ValueError(
            "MLP must use Adam with internal early stopping disabled."
        )

    if hasattr(model, "classes_"):
        raise ValueError(
            "MLP must be unfitted before starting training."
        )

    if max_epochs < 1 or patience < 1:
        raise ValueError(
            "Maximum epochs and patience must be positive."
        )

    if not np.isfinite(min_improvement) or min_improvement < 0:
        raise ValueError(
            "Minimum improvement must be finite and non-negative."
        )

    if X_train.ndim != 2 or X_val.ndim != 2:
        raise ValueError("Feature arrays must be two-dimensional.")

    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError(
            "Training and validation dimensions do not match."
        )

    if len(X_train) != len(y_train):
        raise ValueError("Training features and labels do not match.")

    if len(X_val) != len(y_val) or len(X_val) == 0:
        raise ValueError("Validation features and labels do not match.")

    if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
        raise ValueError("Features contain non-finite values.")

    if set(y_train) != set(EMOTIONS):
        raise ValueError(
            "All six emotion classes must be present in training."
        )

    if not set(y_val).issubset(EMOTIONS):
        raise ValueError("Unexpected validation emotion labels.")


# 5. A function for training an MLP with manual early stopping is defined
def fit_mlp_with_early_stopping(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    max_epochs=MLP_MAX_EPOCHS,
    patience=MLP_PATIENCE,
    min_improvement=MIN_IMPROVEMENT,
):

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)

    y_train = np.asarray(y_train)
    y_val = np.asarray(y_val)

    validate_training_inputs(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        max_epochs,
        patience,
        min_improvement,
    )

    best_score = -np.inf
    best_epoch = 0

    best_coefs = None
    best_intercepts = None

    epochs_without_improvement = 0
    stopped_early = False

    history = []

    # 6. The MLP is trained one epoch at a time
    with threadpool_limits(limits=1):

        for epoch in range(1, max_epochs + 1):

            # partial_fit retains Adam's optimizer state between epochs.
            model.partial_fit(
                X_train,
                y_train,
                classes=EMOTIONS,
            )

            # 7. Clean-validation macro-F1 is calculated
            predictions = model.predict(X_val)

            val_macro_f1 = float(
                f1_score(
                    y_val,
                    predictions,
                    labels=EMOTIONS,
                    average="macro",
                    zero_division=0,
                )
            )

            if not np.isfinite(val_macro_f1):
                raise ValueError(
                    "Validation macro-F1 is not finite."
                )

            history.append({
                "epoch": epoch,
                "train_loss": float(model.loss_),
                "val_macro_f1": val_macro_f1,
            })

            # 8. The best validation model weights are retained
            if val_macro_f1 > best_score + min_improvement:

                best_score = val_macro_f1
                best_epoch = epoch

                best_coefs = [
                    weights.copy()
                    for weights in model.coefs_
                ]

                best_intercepts = [
                    biases.copy()
                    for biases in model.intercepts_
                ]

                epochs_without_improvement = 0

            else:
                epochs_without_improvement += 1

            # 9. Training stops after the patience limit is reached
            if epochs_without_improvement >= patience:

                stopped_early = True
                break

    # 10. The weights from the best validation epoch are restored
    model.coefs_ = best_coefs
    model.intercepts_ = best_intercepts

    # The restored model is intended for prediction, not further training.
    # Adam's final optimizer state is not rolled back with the weights.

    return MLPTrainingResult(
        model=model,
        best_epoch=best_epoch,
        epochs_trained=len(history),
        best_val_macro_f1=best_score,
        stopped_early=stopped_early,
        history=history,
    )


# 11. A function for constructing a small verification MLP is defined
def build_verification_mlp():

    # A smaller network is used only to verify training behavior.
    return build_classifier(
        "MLP",
        {
            "hidden_layer_sizes": (16,),
            "alpha": 1e-4,
            "learning_rate_init": 1e-3,
        },
        random_state=RANDOM_SEED,
    )


# 12. A function for verifying manual MLP early stopping is defined
def verify_mlp_early_stopping():

    print("\nTASK 5.3.7 - MLP EARLY STOPPING VERIFICATION")
    print("=" * 65)

    checks = {}

    # 13. Synthetic six-class data are prepared
    rng = np.random.default_rng(RANDOM_SEED)

    X_train = rng.normal(
        size=(120, 18)
    ).astype(np.float32)

    X_val = rng.normal(
        size=(36, 18)
    ).astype(np.float32)

    y_train = np.repeat(
        np.asarray(EMOTIONS),
        20,
    )

    y_val = np.repeat(
        np.asarray(EMOTIONS),
        6,
    )

    original_train = X_train.copy()
    original_val = X_val.copy()

    checks["Fixed six-class emotion order is correct"] = (
        EMOTIONS == (
            "ANG", "DIS", "FEA",
            "HAP", "NEU", "SAD"
        )
    )

    checks["Maximum epochs and patience match the workplan"] = (
        MLP_MAX_EPOCHS == 300
        and MLP_PATIENCE == 15
    )

    # 14. The approved Adam configuration is verified
    probe = build_verification_mlp()

    checks["Adam and external early stopping are configured"] = (
        probe.solver == "adam"
        and probe.early_stopping is False
        and probe.batch_size == 64
        and probe.random_state == RANDOM_SEED
    )

    # 15. Two partial_fit calls are checked for optimizer persistence
    with threadpool_limits(limits=1):

        probe.partial_fit(
            X_train,
            y_train,
            classes=EMOTIONS,
        )

        first_optimizer = probe._optimizer
        first_optimizer_step = first_optimizer.t

        first_epoch_coefs = [
            weights.copy()
            for weights in probe.coefs_
        ]

        first_epoch_intercepts = [
            biases.copy()
            for biases in probe.intercepts_
        ]

        first_epoch_predictions = probe.predict(X_val)

        probe.partial_fit(
            X_train,
            y_train,
            classes=EMOTIONS,
        )

        second_optimizer = probe._optimizer

    checks["partial_fit advances one epoch per call"] = (
    probe.n_iter_ == 1
    and probe.t_ == 2 * len(X_train)
    and len(probe.loss_curve_) == 2
)

    checks["Adam optimizer object is preserved"] = (
        first_optimizer is second_optimizer
    )

    checks["Adam optimizer step counter increases"] = (
        second_optimizer.t > first_optimizer_step
    )

    # 16. Early stopping is tested with a forced improvement threshold
    # The threshold prevents a second improvement after the first epoch.
    forced_model = build_verification_mlp()

    forced_result = fit_mlp_with_early_stopping(
        forced_model,
        X_train,
        y_train,
        X_val,
        y_val,
        max_epochs=20,
        patience=4,
        min_improvement=1.0,
    )

    checks["Early stopping activates after patience"] = (
        forced_result.stopped_early
        and forced_result.epochs_trained == 5
    )

    checks["First epoch is selected in forced test"] = (
        forced_result.best_epoch == 1
    )

    # 17. Restored weights are compared with the first epoch
    weights_restored = all(
        np.array_equal(actual, expected)
        for actual, expected in zip(
            forced_result.model.coefs_,
            first_epoch_coefs,
        )
    )

    biases_restored = all(
        np.array_equal(actual, expected)
        for actual, expected in zip(
            forced_result.model.intercepts_,
            first_epoch_intercepts,
        )
    )

    checks["Best validation weights are restored"] = (
        weights_restored and biases_restored
    )

    # 18. Restored validation predictions are verified
    restored_predictions = forced_result.model.predict(
        X_val
    )

    checks["Restored predictions match the best epoch"] = (
        np.array_equal(
            restored_predictions,
            first_epoch_predictions,
        )
    )

    restored_score = float(
        f1_score(
            y_val,
            restored_predictions,
            labels=EMOTIONS,
            average="macro",
            zero_division=0,
        )
    )

    checks["Restored model matches recorded best macro-F1"] = (
        np.isclose(
            restored_score,
            forced_result.best_val_macro_f1,
        )
    )

    # 19. The maximum-epoch limit is independently tested
    capped_model = build_verification_mlp()

    capped_result = fit_mlp_with_early_stopping(
        capped_model,
        X_train,
        y_train,
        X_val,
        y_val,
        max_epochs=3,
        patience=10,
    )

    checks["Maximum training epoch limit is respected"] = (
        capped_result.epochs_trained == 3
        and not capped_result.stopped_early
    )

    checks["Training history contains every executed epoch"] = (
        len(capped_result.history)
        == capped_result.epochs_trained
        and len(forced_result.history)
        == forced_result.epochs_trained
    )

    # 20. Training is repeated to verify reproducibility
    repeated_model = build_verification_mlp()

    repeated_result = fit_mlp_with_early_stopping(
        repeated_model,
        X_train,
        y_train,
        X_val,
        y_val,
        max_epochs=3,
        patience=10,
    )

    checks["Training results are reproducible"] = (
        capped_result.best_epoch
        == repeated_result.best_epoch
        and capped_result.best_val_macro_f1
        == repeated_result.best_val_macro_f1
        and capped_result.history
        == repeated_result.history
        and np.array_equal(
            capped_result.model.predict(X_val),
            repeated_result.model.predict(X_val),
        )
    )

    # 21. Invalid training and validation alignment is rejected
    invalid_alignment_rejected = False

    try:
        fit_mlp_with_early_stopping(
            build_verification_mlp(),
            X_train,
            y_train,
            X_val[:5],
            y_val,
            max_epochs=2,
        )

    except ValueError:
        invalid_alignment_rejected = True

    checks["Misaligned validation inputs are rejected"] = (
        invalid_alignment_rejected
    )

    # 22. Original training and validation arrays are checked
    checks["Original input arrays remain unchanged"] = (
        np.array_equal(X_train, original_train)
        and np.array_equal(X_val, original_val)
    )

    # 23. Verification results are reported
    print("Training method: partial_fit")
    print("Optimizer: Adam")
    print("Maximum production epochs:", MLP_MAX_EPOCHS)
    print("Production patience:", MLP_PATIENCE)
    print("Validation metric: macro-F1")
    print("Test data used: No")

    print()
    print("FORCED EARLY STOPPING TEST")
    print("-" * 65)

    print(
        f"Epochs trained: {forced_result.epochs_trained}"
    )

    print(
        f"Best epoch: {forced_result.best_epoch}"
    )

    print(
        f"Best validation macro-F1: "
        f"{forced_result.best_val_macro_f1:.4f}"
    )

    print(
        f"Early stopping activated: "
        f"{forced_result.stopped_early}"
    )

    # 24. Individual verification checks are reported
    print("\nVALIDATION RESULTS")
    print("-" * 65)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status:<6} {name}")

    print("-" * 65)

    print(
        f"Checks passed: {sum(checks.values())}/{len(checks)}"
    )

    # 25. The verification outcome is determined
    if all(checks.values()):
        print("\nTASK 5.3.7 VERIFICATION: PASSED")

    else:
        print("\nTASK 5.3.7 VERIFICATION: FAILED")
        raise SystemExit(1)


# 26. The MLP early-stopping verification is executed
if __name__ == "__main__":
    verify_mlp_early_stopping()
