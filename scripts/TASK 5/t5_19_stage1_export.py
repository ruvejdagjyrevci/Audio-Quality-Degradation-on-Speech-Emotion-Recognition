# Selected Stage 1 configurations are verified and exported for Stage 2.

# 1. Required libraries are imported
import argparse
import csv
import hashlib
import json
import math
import os
import tempfile

from pathlib import Path

from t5_06_classifier_factory import build_classifier

from t5_11_stage1_recorder import (
    PLAN_FILE,
    RESULTS_FILE,
    Stage1Recorder,
    load_search_plan,
)

from t5_18_stage1_selection import (
    CLASSIFIERS,
    EXPECTED_TRIALS,
    EXPECTED_CONFIGURATIONS,
    RANKING_FILE,
    REPORT_FILE,
    SUPERVISOR_LOCK,
)


# 2. Project paths are defined
ROOT = Path(__file__).resolve().parents[2]

SELECTION_DIR = ROOT / "outputs/TASK 5/selection"

EXPORT_FILE = (
    SELECTION_DIR / "stage1_selected_configurations.json"
)


# 3. Command-line options are defined
def get_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--action",
        choices=("validate-interface", "export"),
        default="validate-interface",
    )

    return parser.parse_args()


# 4. Selected parameters are prepared for model reconstruction
def prepare_parameters(classifier, parameters):

    prepared = dict(parameters)

    if classifier == "MLP":

        if "hidden_layer_sizes" not in prepared:
            raise RuntimeError(
                "MLP hidden-layer configuration is missing."
            )

        prepared["hidden_layer_sizes"] = tuple(
            prepared["hidden_layer_sizes"]
        )

    return prepared


# 5. A selected classifier is reconstructed without training
def verify_classifier(classifier, parameters):

    prepared = prepare_parameters(
        classifier,
        parameters,
    )

    model = build_classifier(
        classifier,
        prepared,
        random_state=42,
    )

    model_parameters = model.get_params()

    for name, value in prepared.items():

        if model_parameters.get(name) != value:
            raise RuntimeError(
                f"Parameter reconstruction failed: "
                f"{classifier}, {name}"
            )

    return model.__class__.__name__


# 6. The configuration interface is tested without final results
def validate_interface():

    examples = {
        "SVM": {
            "kernel": "linear",
            "C": 1.0,
        },
        "k-NN": {
            "n_neighbors": 5,
            "weights": "distance",
            "metric": "euclidean",
        },
        "Random Forest": {
            "n_estimators": 300,
            "max_depth": None,
            "max_features": "sqrt",
            "min_samples_leaf": 1,
        },
        "MLP": {
            "hidden_layer_sizes": [256],
            "alpha": 0.001,
            "learning_rate_init": 0.001,
        },
    }

    print("TASK 5.5.8 - CONFIGURATION INTERFACE VALIDATION")
    print("=" * 60)

    for classifier in CLASSIFIERS:

        parameters = examples[classifier]

        restored = json.loads(
            json.dumps(parameters)
        )

        model_name = verify_classifier(
            classifier,
            restored,
        )

        print(
            f"{classifier}: {model_name} - PASSED"
        )

    print("Model training performed: No")
    print("Final configurations exported: No")
    print("CONFIGURATION INTERFACE VALIDATION: PASSED")


# 7. A file checksum function is defined
def file_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


# 8. Stage 1 selection dependencies are verified
def load_verified_selection():

    if SUPERVISOR_LOCK.exists():
        raise RuntimeError(
            "Stage 1 training is still active. "
            "Final export is not permitted."
        )

    if not REPORT_FILE.is_file():
        raise FileNotFoundError(
            "The Task 5.5.7 selection report is missing."
        )

    if not RANKING_FILE.is_file():
        raise FileNotFoundError(
            "The Task 5.5.7 configuration ranking is missing."
        )

    with REPORT_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        report = json.load(file)

    if (
        report.get("activity") != "5.5.7"
        or report.get("status") != "PASSED"
        or report.get("trials_verified") != EXPECTED_TRIALS
        or report.get("configurations_ranked")
        != EXPECTED_CONFIGURATIONS
        or report.get("test_data_used") is not False
        or report.get("partitions") != list(range(5))
    ):

        raise RuntimeError(
            "The Task 5.5.7 selection report is invalid."
        )

    source_hashes = report["source_sha256"]

    expected_sources = {
        "search_plan": PLAN_FILE,
        "validation_results": RESULTS_FILE,
        "ranking": RANKING_FILE,
    }

    for name, path in expected_sources.items():

        if (
            not path.is_file()
            or file_sha256(path) != source_hashes[name]
        ):

            raise RuntimeError(
                f"Stage 1 source verification failed: {name}"
            )

    plan_rows, planned_keys = load_search_plan()

    recorder = Stage1Recorder(
        RESULTS_FILE
    )

    if (
        len(plan_rows) != EXPECTED_TRIALS
        or set(recorder.records) != set(planned_keys)
    ):

        raise RuntimeError(
            "All 2460 frozen trial results are required."
        )

    with RANKING_FILE.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:

        ranking = list(
            csv.DictReader(file)
        )

    if len(ranking) != EXPECTED_CONFIGURATIONS:
        raise RuntimeError(
            "The configuration ranking is incomplete."
        )

    winners = report["winners"]

    if set(winners) != set(CLASSIFIERS):
        raise RuntimeError(
            "Exactly four selected classifiers are required."
        )

    return report, ranking, plan_rows


# 9. Winners are verified against the complete ranking and plan
def verify_winners(report, ranking, plan_rows):

    selected = {}

    for classifier in CLASSIFIERS:

        winner = report["winners"][classifier]

        pca_dim = winner["pca_dim"]

        if pca_dim not in (
            None, 16, 32, 64, 128, 256
        ):

            raise RuntimeError(
                f"Invalid PCA dimension: {classifier}"
            )

        parameters = winner["hyperparameters"]

        if not isinstance(parameters, dict):
            raise RuntimeError(
                f"Invalid hyperparameters: {classifier}"
            )

        top_rows = [
            row
            for row in ranking
            if row["classifier"] == classifier
            and int(row["rank"]) == 1
        ]

        if len(top_rows) != 1:
            raise RuntimeError(
                f"Expected exactly one winner for {classifier}."
            )

        top = top_rows[0]

        top_pca = (
            int(top["pca_dim"])
            if top["pca_dim"]
            else None
        )

        if (
            top_pca != pca_dim
            or json.loads(top["hyperparams_json"])
            != parameters
        ):

            raise RuntimeError(
                f"Ranking and selected configuration disagree: "
                f"{classifier}"
            )

        for metric in (
            "mean_val_macro_f1",
            "mean_val_accuracy",
        ):

            actual = float(
                winner[metric]
            )

            ranked = float(
                top[metric]
            )

            if (
                not math.isfinite(actual)
                or not math.isclose(
                    actual,
                    ranked,
                    rel_tol=0,
                    abs_tol=1e-12,
                )
            ):

                raise RuntimeError(
                    f"Selection metric mismatch: "
                    f"{classifier}, {metric}"
                )

        # 10. The selected configuration must exist in all five partitions
        matching_partitions = set()

        for row in plan_rows:

            row_pca = (
                int(row["pca_dim"])
                if row["pca_dim"]
                else None
            )

            if (
                row["classifier"] == classifier
                and row_pca == pca_dim
                and json.loads(
                    row["hyperparams_json"]
                ) == parameters
            ):

                matching_partitions.add(
                    int(row["partition"])
                )

        if matching_partitions != set(range(5)):
            raise RuntimeError(
                f"Selected configuration lacks five-partition "
                f"coverage: {classifier}"
            )

        model_class = verify_classifier(
            classifier,
            parameters,
        )

        selected[classifier] = {
            "pca_dim": pca_dim,
            "hyperparameters": parameters,
            "random_state": 42,
            "model_class": model_class,
            "selection_mean_val_macro_f1": (
                winner["mean_val_macro_f1"]
            ),
            "selection_mean_val_accuracy": (
                winner["mean_val_accuracy"]
            ),
        }

    return selected


# 11. The selected configurations are written atomically
def write_export(payload):

    SELECTION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=SELECTION_DIR,
            suffix=".tmp",
            delete=False,
        ) as file:

            temporary_path = Path(file.name)

            json.dump(
                payload,
                file,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )

        os.replace(
            temporary_path,
            EXPORT_FILE,
        )

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):

            temporary_path.unlink()


# 12. The final Stage 1 configurations are exported
def export_configurations():

    report, ranking, plan_rows = load_verified_selection()

    selected = verify_winners(
        report,
        ranking,
        plan_rows,
    )

    payload = {
        "schema_version": 1,
        "activity": "5.5.8",
        "status": "PASSED",
        "source_activity": "5.5.7",
        "experiment_arm": "mismatched_only",
        "training_condition": "clean",
        "validation_condition": "clean",
        "selection_metric": (
            "mean_clean_validation_macro_f1"
        ),
        "selection_partitions": list(range(5)),
        "test_data_used_for_selection": False,
        "classifier_count": 4,
        "stage1_trials_verified": EXPECTED_TRIALS,
        "selection_report_sha256": file_sha256(
            REPORT_FILE
        ),
        "classifiers": selected,
    }

    write_export(
        payload
    )

    # 13. The saved export is read back and verified
    with EXPORT_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        recovered = json.load(file)

    if recovered != payload:
        raise RuntimeError(
            "The exported configuration file failed verification."
        )

    print("TASK 5.5.8 - FINAL CONFIGURATION EXPORT")
    print("=" * 60)

    for classifier in CLASSIFIERS:

        configuration = selected[classifier]

        print(
            f"{classifier}: "
            f"PCA={configuration['pca_dim']}, "
            f"model={configuration['model_class']} - PASSED"
        )

    print("Selected classifiers: 4/4")
    print("Frozen trials verified: 2460/2460")
    print("Model training performed: No")
    print("Test data used for selection: No")
    print(f"Output: {EXPORT_FILE.relative_to(ROOT)}")
    print("TASK 5.5.8: PASSED")


# 14. The selected operation is executed
def main():

    arguments = get_arguments()

    if arguments.action == "validate-interface":
        validate_interface()

    elif arguments.action == "export":
        export_configurations()


if __name__ == "__main__":
    main()

