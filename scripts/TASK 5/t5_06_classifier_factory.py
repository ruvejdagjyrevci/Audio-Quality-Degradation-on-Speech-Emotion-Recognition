# The four emotion classifiers and their hyperparameter grids are constructed.

# 1. Required libraries are imported
import json

from sklearn.base import clone, is_classifier
from sklearn.model_selection import ParameterGrid
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier


# 2. Expected classifier configurations are defined
RANDOM_SEED = 42

EXPECTED_GRID_SIZES = {
    "SVM": 16,
    "k-NN": 24,
    "Random Forest": 24,
    "MLP": 18,
}

EXPECTED_TOTAL_CONFIGURATIONS = 82

MLP_MAX_EPOCHS = 300
MLP_PATIENCE = 15


# 3. A function for generating the approved hyperparameter grids is defined
def get_classifier_grids():

    grids = {
        "SVM": list(ParameterGrid([
            {
                "kernel": ["linear"],
                "C": [0.1, 1, 10, 100],
                "class_weight": ["balanced"],
            },
            {
                "kernel": ["rbf"],
                "C": [0.1, 1, 10, 100],
                "gamma": ["scale", 0.01, 0.001],
                "class_weight": ["balanced"],
            },
        ])),

        "k-NN": list(ParameterGrid({
            "n_neighbors": [1, 3, 5, 11, 21, 41],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "cosine"],
        })),

        "Random Forest": list(ParameterGrid({
            "n_estimators": [300, 500],
            "max_depth": [None, 10, 20],
            "max_features": ["sqrt", 0.2],
            "min_samples_leaf": [1, 3],
            "class_weight": ["balanced_subsample"],
        })),

        "MLP": list(ParameterGrid({
            "hidden_layer_sizes": [
                (256,),
                (512,),
                (256, 128),
            ],
            "alpha": [1e-4, 1e-3, 1e-2],
            "learning_rate_init": [1e-3, 3e-4],
        })),
    }

    return grids


# 4. A function for constructing one classifier is defined
def build_classifier(
    classifier_name,
    parameters,
    random_state=RANDOM_SEED,
):

    parameters = dict(parameters)

    if classifier_name == "SVM":

        # The kernel cache only affects speed, not the fitted model.
        model = SVC(
            **parameters,
            cache_size=500,
        )

    elif classifier_name == "k-NN":

        model = KNeighborsClassifier(
            **parameters,
        )

    elif classifier_name == "Random Forest":

        model = RandomForestClassifier(
            **parameters,
            random_state=random_state,
            n_jobs=1,
        )

    elif classifier_name == "MLP":

        model = MLPClassifier(
            **parameters,
            activation="relu",
            solver="adam",
            batch_size=64,
            max_iter=1,
            warm_start=True,
            early_stopping=False,
            random_state=random_state,
        )

    else:
        raise ValueError(
            f"Unsupported classifier: {classifier_name}"
        )

    return model


# 5. A function for verifying classifier construction is defined
def verify_classifier_construction():

    print("\nTASK 5.3.6 - CLASSIFIER CONSTRUCTION VERIFICATION")
    print("=" * 65)

    grids = get_classifier_grids()

    checks = {}

    # 6. The four expected classifiers are verified
    checks["Four expected classifiers are defined"] = (
        set(grids) == set(EXPECTED_GRID_SIZES)
    )

    # 7. Hyperparameter configuration counts are verified
    actual_counts = {
        name: len(configurations)
        for name, configurations in grids.items()
    }

    checks["Individual grid sizes are correct"] = (
        actual_counts == EXPECTED_GRID_SIZES
    )

    total_configurations = sum(
        actual_counts.values()
    )

    checks["Total configurations equal 82"] = (
        total_configurations
        == EXPECTED_TOTAL_CONFIGURATIONS
    )

    # 8. Duplicate hyperparameter configurations are identified
    configuration_keys = []

    for name, configurations in grids.items():

        for parameters in configurations:

            key = json.dumps(
                {
                    "classifier": name,
                    "parameters": parameters,
                },
                sort_keys=True,
            )

            configuration_keys.append(key)

    checks["All 82 configurations are unique"] = (
        len(set(configuration_keys))
        == EXPECTED_TOTAL_CONFIGURATIONS
    )

    # 9. Every classifier configuration is constructed
    models = {}
    construction_valid = True

    for name, configurations in grids.items():

        models[name] = []

        for parameters in configurations:

            try:
                model = build_classifier(
                    name,
                    parameters,
                )

                models[name].append(model)

            except Exception as error:

                print(
                    f"Construction error ({name}): {error}"
                )

                construction_valid = False

    checks["All classifier configurations construct successfully"] = (
        construction_valid
        and sum(len(items) for items in models.values())
        == EXPECTED_TOTAL_CONFIGURATIONS
    )

    # 10. scikit-learn compatibility is verified
    compatibility_valid = True

    for classifier_models in models.values():

        for model in classifier_models:

            try:
                copied_model = clone(model)

                if not (
                    is_classifier(model)
                    and is_classifier(copied_model)
                ):
                    compatibility_valid = False

            except Exception:
                compatibility_valid = False

    checks["All classifiers support scikit-learn cloning"] = (
        compatibility_valid
    )

    # 11. SVM kernel and class-weight settings are verified
    checks["SVM uses the approved balanced configurations"] = (
        all(
            model.class_weight == "balanced"
            and model.kernel in ("linear", "rbf")
            for model in models["SVM"]
        )
    )

    checks["SVM RBF gamma configurations are correct"] = (
        all(
            model.gamma in ("scale", 0.01, 0.001)
            for model in models["SVM"]
            if model.kernel == "rbf"
        )
    )

    # 12. k-NN neighbor, distance, and weight settings are verified
    checks["k-NN uses the approved configurations"] = (
        all(
            model.n_neighbors in (1, 3, 5, 11, 21, 41)
            and model.weights in ("uniform", "distance")
            and model.metric in ("euclidean", "cosine")
            for model in models["k-NN"]
        )
    )

    # 13. Random Forest weighting and reproducibility are verified
    checks["Random Forest weighting and random seeds are correct"] = (
        all(
            model.class_weight == "balanced_subsample"
            and model.random_state == RANDOM_SEED
            for model in models["Random Forest"]
        )
    )

    checks["Random Forest uses one job per model"] = (
        all(
            model.n_jobs == 1
            for model in models["Random Forest"]
        )
    )

    # 14. MLP architecture and optimizer settings are verified
    checks["MLP architectures and hyperparameters are correct"] = (
        all(
            model.hidden_layer_sizes
            in ((256,), (512,), (256, 128))
            and model.alpha in (1e-4, 1e-3, 1e-2)
            and model.learning_rate_init in (1e-3, 3e-4)
            for model in models["MLP"]
        )
    )

    checks["MLP uses the approved fixed training settings"] = (
        all(
            model.activation == "relu"
            and model.solver == "adam"
            and model.batch_size == 64
            and model.max_iter == 1
            and model.warm_start is True
            and model.early_stopping is False
            and model.random_state == RANDOM_SEED
            for model in models["MLP"]
        )
    )

    # 15. Manual early-stopping limits are verified
    checks["Manual MLP early-stopping policy is defined"] = (
        MLP_MAX_EPOCHS == 300
        and MLP_PATIENCE == 15
    )

    # 16. The classifiers are verified to remain unfitted
    checks["No classifier training has been performed"] = (
        all(
            not hasattr(model, "classes_")
            for classifier_models in models.values()
            for model in classifier_models
        )
    )

    # 17. Unsupported classifier names are rejected
    invalid_name_rejected = False

    try:
        build_classifier(
            "Unsupported",
            {},
        )

    except ValueError:
        invalid_name_rejected = True

    checks["Unsupported classifier names are rejected"] = (
        invalid_name_rejected
    )

    # 18. Classifier construction results are reported
    print("Random seed:", RANDOM_SEED)
    print("Random Forest jobs per model: 1")
    print("MLP maximum epochs:", MLP_MAX_EPOCHS)
    print("MLP early-stopping patience:", MLP_PATIENCE)

    print()
    print("CLASSIFIER CONFIGURATIONS")
    print("-" * 65)

    for name, count in actual_counts.items():
        print(f"{name:<18} {count:>3} configurations")

    print("-" * 65)
    print(f"{'TOTAL':<18} {total_configurations:>3} configurations")

    # 19. Individual verification checks are reported
    print("\nVALIDATION RESULTS")
    print("-" * 65)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status:<6} {name}")

    print("-" * 65)

    print(
        f"Checks passed: {sum(checks.values())}/{len(checks)}"
    )

    # 20. The verification outcome is determined
    if all(checks.values()):
        print("\nTASK 5.3.6 VERIFICATION: PASSED")

    else:
        print("\nTASK 5.3.6 VERIFICATION: FAILED")
        raise SystemExit(1)


# 21. The classifier construction verification is executed
if __name__ == "__main__":
    verify_classifier_construction()