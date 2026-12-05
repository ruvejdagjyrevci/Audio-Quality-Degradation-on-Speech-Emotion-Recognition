# The complete Stage 2 experiment schedule is prepared and validated.

# 1. Required libraries are imported
import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile

from pathlib import Path

import numpy as np


# 2. Project paths are defined
ROOT = Path(__file__).resolve().parents[2]

TASK3_SCRIPTS = ROOT / "scripts/TASK 3"

MANIFEST_FILE = ROOT / "outputs/TASK 1/manifest.csv"

PARTITION_DIR = ROOT / "outputs/TASK 2/partitions"

FEATURE_DIR = ROOT / "data/features/xlsr_300m"

SELECTION_DIR = ROOT / "outputs/TASK 5/selection"

RESULTS_DIR = ROOT / "outputs/TASK 5/results"

SELECTED_FILE = (
    SELECTION_DIR / "stage1_selected_configurations.json"
)

SELECTION_REPORT = (
    SELECTION_DIR / "stage1_selection_report.json"
)

MODEL_SCHEDULE_FILE = (
    RESULTS_DIR / "stage2_model_fit_schedule.csv"
)

EVALUATION_SCHEDULE_FILE = (
    RESULTS_DIR / "stage2_evaluation_schedule.csv"
)

REPORT_FILE = (
    RESULTS_DIR / "stage2_schedule_report.json"
)


# 3. The Task 3 codec configuration is imported
sys.path.insert(0, str(TASK3_SCRIPTS))

from codec_config import CODEC_CONDITIONS


# 4. Frozen experimental requirements are defined
CLASSIFIERS = (
    "SVM",
    "k-NN",
    "Random Forest",
    "MLP",
)

CLASSIFIER_IDS = {
    "SVM": "svm",
    "k-NN": "knn",
    "Random Forest": "random_forest",
    "MLP": "mlp",
}

EXPECTED_SAMPLES = 7442
EXPECTED_FEATURE_DIMENSIONS = 2048
EXPECTED_PARTITIONS = 100
EXPECTED_CONDITIONS = 27
EXPECTED_MODEL_FITS = 400
EXPECTED_EVALUATIONS = 10800

PCA_DIMENSIONS = (
    None, 16, 32, 64, 128, 256
)

CONTROL_CONDITIONS = (
    "clean",
    "identity",
)

# 4.1 Fixed-rate codecs use their standardized nominal bitrates
NOMINAL_BITRATES_KBPS = {
    "g711_ulaw": 64.0,
    "g711_alaw": 64.0,
    "gsm_fr": 13.0,
}

MODEL_COLUMNS = (
    "arm",
    "model_id",
    "classifier",
    "partition",
    "seed",
    "pca_dim",
    "hyperparams_json",
    "n_train",
    "n_val",
    "n_test",
)

EVALUATION_COLUMNS = (
    "arm",
    "evaluation_id",
    "model_id",
    "classifier",
    "partition",
    "condition",
    "family",
    "severity",
    "feature_path",
)


# 5. Command-line options are defined
def get_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--action",
        choices=("validate-inputs", "build"),
        default="validate-inputs",
    )

    return parser.parse_args()


# 6. File checksums are calculated for reproducibility
def file_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


# 7. The original manifest is verified
def verify_manifest():

    if not MANIFEST_FILE.is_file():
        raise FileNotFoundError(MANIFEST_FILE)

    with MANIFEST_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.reader(file)

        header = next(reader, None)

        if not header:
            raise RuntimeError(
                "The original manifest has no header."
            )

        row_count = sum(
            1 for row in reader if row
        )

    if row_count != EXPECTED_SAMPLES:
        raise RuntimeError(
            f"Incorrect manifest size: {row_count}"
        )

    return row_count


# 8. All 100 frozen partitions are validated
def verify_partitions():

    partitions = []

    reference_speakers = None

    for partition_id in range(EXPECTED_PARTITIONS):

        path = (
            PARTITION_DIR / f"p{partition_id:03d}.json"
        )

        if not path.is_file():
            raise FileNotFoundError(path)

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:

            partition = json.load(file)

        if (
            partition["partition"] != partition_id
            or partition["seed"] != 1000 + partition_id
        ):

            raise RuntimeError(
                f"Invalid partition metadata: p{partition_id:03d}"
            )

        groups = {
            "train": partition["train_speakers"],
            "val": partition["val_speakers"],
            "test": partition["test_speakers"],
        }

        expected_speaker_counts = {
            "train": 64,
            "val": 9,
            "test": 18,
        }

        for role, speakers in groups.items():

            if (
                len(speakers) != expected_speaker_counts[role]
                or len(set(speakers)) != len(speakers)
            ):

                raise RuntimeError(
                    f"Invalid {role} speakers: p{partition_id:03d}"
                )

        train = set(groups["train"])
        validation = set(groups["val"])
        test = set(groups["test"])

        if (
            train & validation
            or train & test
            or validation & test
        ):

            raise RuntimeError(
                f"Speaker leakage: p{partition_id:03d}"
            )

        all_speakers = train | validation | test

        if len(all_speakers) != 91:
            raise RuntimeError(
                f"Incorrect speaker coverage: p{partition_id:03d}"
            )

        if reference_speakers is None:
            reference_speakers = all_speakers

        elif reference_speakers != all_speakers:
            raise RuntimeError(
                f"Inconsistent speaker population: p{partition_id:03d}"
            )

        counts = {
            "n_train": int(partition["n_train"]),
            "n_val": int(partition["n_val"]),
            "n_test": int(partition["n_test"]),
        }

        if (
            any(value <= 0 for value in counts.values())
            or sum(counts.values()) != EXPECTED_SAMPLES
        ):

            raise RuntimeError(
                f"Invalid sample counts: p{partition_id:03d}"
            )

        partitions.append(
            {
                "partition": partition_id,
                "seed": partition["seed"],
                **counts,
            }
        )

    return partitions


# 9. The 27 frozen audio conditions are discovered
def get_audio_conditions():

    paths = [
        FEATURE_DIR / "clean.npy",
        FEATURE_DIR / "identity.npy",
    ]

    family_b_dir = FEATURE_DIR / "family_b"

    if not family_b_dir.is_dir():
        raise FileNotFoundError(family_b_dir)

    codec_paths = sorted(
        family_b_dir.glob("*.npy")
    )

    if len(codec_paths) != 25:
        raise RuntimeError(
            f"Expected 25 degraded conditions, "
            f"found {len(codec_paths)}."
        )

    # 9.1 Feature arrays must match the Task 3 codec configuration
    if {path.stem for path in codec_paths} != set(CODEC_CONDITIONS):
        raise RuntimeError(
            "Feature arrays do not match the Task 3 codec configuration."
        )

    paths.extend(codec_paths)

    conditions = []

    names = set()

    for path in paths:

        if not path.is_file():
            raise FileNotFoundError(path)

        condition = path.stem

        if condition in names:
            raise RuntimeError(
                f"Duplicate condition: {condition}"
            )

        names.add(condition)

        # Only the array header is inspected through memory mapping.
        array = np.load(
            path,
            mmap_mode="r",
            allow_pickle=False,
        )

        if array.shape != (
            EXPECTED_SAMPLES,
            EXPECTED_FEATURE_DIMENSIONS,
        ):

            raise RuntimeError(
                f"Invalid feature shape: {condition}"
            )

        if array.dtype != np.dtype("float16"):
            raise RuntimeError(
                f"Invalid feature dtype: {condition}"
            )

        del array

        conditions.append(
            {
                "condition": condition,
                "feature_path": path.relative_to(
                    ROOT
                ).as_posix(),
            }
        )

    if len(conditions) != EXPECTED_CONDITIONS:
        raise RuntimeError(
            "The complete condition set must contain 27 arrays."
        )

    return conditions


# 10. Family and severity metadata are assigned to each condition
def get_condition_metadata(condition):

    # 10.1 Controls have no codec family or severity
    if condition in CONTROL_CONDITIONS:
        return condition, ""

    if condition not in CODEC_CONDITIONS:
        raise RuntimeError(
            f"Unknown codec condition: {condition}"
        )

    # 10.2 Fixed-rate codecs use their standardized bitrate
    if condition in NOMINAL_BITRATES_KBPS:
        severity = NOMINAL_BITRATES_KBPS[condition]

    # 10.3 Configured bitrates are converted to kbit/s
    else:
        bitrate_bps = CODEC_CONDITIONS[condition]["bitrate_bps"]

        # Undefined bitrates are left empty rather than invented.
        if bitrate_bps is None:
            return "family_b", ""

        severity = bitrate_bps / 1000

    return "family_b", f"{severity:g}"


# 11. Stage 2 input availability is verified without training
def validate_inputs():

    print("TASK 5.6.1 - STAGE 2 INPUT VALIDATION")
    print("=" * 60)

    manifest_count = verify_manifest()

    partitions = verify_partitions()

    conditions = get_audio_conditions()

    model_count = len(partitions) * len(CLASSIFIERS)

    evaluation_count = model_count * len(conditions)

    if model_count != EXPECTED_MODEL_FITS:
        raise RuntimeError(
            "Incorrect expected model-fit count."
        )

    if evaluation_count != EXPECTED_EVALUATIONS:
        raise RuntimeError(
            "Incorrect expected evaluation count."
        )

    print(
        f"Manifest recordings: "
        f"{manifest_count}/{EXPECTED_SAMPLES}"
    )

    print(
        f"Frozen partitions: "
        f"{len(partitions)}/{EXPECTED_PARTITIONS}"
    )

    print(
        f"Planned classifiers: {len(CLASSIFIERS)}/4"
    )

    print(
        f"Audio conditions: "
        f"{len(conditions)}/{EXPECTED_CONDITIONS}"
    )

    print(
        f"Expected model fits: "
        f"{model_count}/{EXPECTED_MODEL_FITS}"
    )

    print(
        f"Expected evaluations: "
        f"{evaluation_count}/{EXPECTED_EVALUATIONS}"
    )

    print("Model training performed: No")
    print("Test evaluation performed: No")
    print("STAGE 2 INPUT VALIDATION: PASSED")

    return partitions, conditions


# 12. The four final Stage 1 configurations are loaded
def load_selected_configurations():

    if not SELECTED_FILE.is_file():
        raise RuntimeError(
            "Stage 1 selection is not complete. "
            "Run Task 5.5.8 before building the final schedule."
        )

    with SELECTED_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        selection = json.load(file)

    if (
        selection.get("activity") != "5.5.8"
        or selection.get("status") != "PASSED"
        or selection.get("classifier_count") != 4
        or selection.get("stage1_trials_verified") != 2460
        or selection.get("experiment_arm") != "mismatched_only"
        or selection.get("test_data_used_for_selection") is not False
    ):

        raise RuntimeError(
            "The final Stage 1 selection export is invalid."
        )

    if not SELECTION_REPORT.is_file():
        raise FileNotFoundError(SELECTION_REPORT)

    if (
        selection["selection_report_sha256"]
        != file_sha256(SELECTION_REPORT)
    ):

        raise RuntimeError(
            "Stage 1 selection report checksum mismatch."
        )

    selected = selection["classifiers"]

    if set(selected) != set(CLASSIFIERS):
        raise RuntimeError(
            "Exactly four selected classifiers are required."
        )

    for classifier in CLASSIFIERS:

        configuration = selected[classifier]

        if configuration["pca_dim"] not in PCA_DIMENSIONS:
            raise RuntimeError(
                f"Invalid selected PCA: {classifier}"
            )

        if not isinstance(
            configuration["hyperparameters"],
            dict,
        ):
            raise RuntimeError(
                f"Invalid hyperparameters: {classifier}"
            )

        if configuration["random_state"] != 42:
            raise RuntimeError(
                f"Unexpected random state: {classifier}"
            )

    return selected


# 13. The complete model-fit and evaluation schedules are generated
def generate_schedules(
    partitions,
    conditions,
    selected,
):

    model_rows = []

    evaluation_rows = []

    for classifier in CLASSIFIERS:

        configuration = selected[classifier]

        parameters_json = json.dumps(
            configuration["hyperparameters"],
            sort_keys=True,
            separators=(",", ":"),
        )

        pca_dim = configuration["pca_dim"]

        for partition in partitions:

            partition_id = partition["partition"]

            model_id = (
                f"{CLASSIFIER_IDS[classifier]}"
                f"_p{partition_id:03d}"
            )

            model_rows.append(
                {
                    "arm": "X",
                    "model_id": model_id,
                    "classifier": classifier,
                    "partition": partition_id,
                    "seed": partition["seed"],
                    "pca_dim": (
                        pca_dim
                        if pca_dim is not None
                        else ""
                    ),
                    "hyperparams_json": parameters_json,
                    "n_train": partition["n_train"],
                    "n_val": partition["n_val"],
                    "n_test": partition["n_test"],
                }
            )

            for condition in conditions:

                condition_name = condition["condition"]

                family, severity = get_condition_metadata(
                    condition_name
                )

                evaluation_rows.append(
                    {
                        "arm": "X",
                        "evaluation_id": (
                            f"{model_id}__{condition_name}"
                        ),
                        "model_id": model_id,
                        "classifier": classifier,
                        "partition": partition_id,
                        "condition": condition_name,
                        "family": family,
                        "severity": severity,
                        "feature_path": condition["feature_path"],
                    }
                )

    return model_rows, evaluation_rows


# 14. Schedule uniqueness and completeness are checked
def verify_generated_schedules(
    model_rows,
    evaluation_rows,
):

    if len(model_rows) != EXPECTED_MODEL_FITS:
        raise RuntimeError(
            "The model-fit schedule is incomplete."
        )

    if len(evaluation_rows) != EXPECTED_EVALUATIONS:
        raise RuntimeError(
            "The evaluation schedule is incomplete."
        )

    model_ids = {
        row["model_id"]
        for row in model_rows
    }

    evaluation_ids = {
        row["evaluation_id"]
        for row in evaluation_rows
    }

    if len(model_ids) != EXPECTED_MODEL_FITS:
        raise RuntimeError(
            "Duplicate model identifiers were generated."
        )

    if len(evaluation_ids) != EXPECTED_EVALUATIONS:
        raise RuntimeError(
            "Duplicate evaluation identifiers were generated."
        )

    for row in evaluation_rows:

        if row["model_id"] not in model_ids:
            raise RuntimeError(
                "Evaluation references an unknown model."
            )

        # 14.1 Controls and codecs carry consistent family labels
        expected_family = (
            row["condition"]
            if row["condition"] in CONTROL_CONDITIONS
            else "family_b"
        )

        if row["family"] != expected_family:
            raise RuntimeError(
                f"Incorrect family label: {row['evaluation_id']}"
            )

    return True


# 15. CSV files are saved atomically
def write_csv_atomic(path, columns, rows):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as file:

            temporary_path = Path(file.name)

            writer = csv.DictWriter(
                file,
                fieldnames=columns,
            )

            writer.writeheader()

            writer.writerows(rows)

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


# 16. The final schedule report is saved atomically
def write_json_atomic(path, payload):

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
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
            path,
        )

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()


# 17. The final schedule is built after Stage 1 selection
def build_schedule():

    partitions, conditions = validate_inputs()

    selected = load_selected_configurations()

    selection_hash = file_sha256(
        SELECTED_FILE
    )

    model_rows, evaluation_rows = generate_schedules(
        partitions,
        conditions,
        selected,
    )

    verify_generated_schedules(
        model_rows,
        evaluation_rows,
    )

    if file_sha256(SELECTED_FILE) != selection_hash:
        raise RuntimeError(
            "Selected configurations changed during scheduling."
        )

    write_csv_atomic(
        MODEL_SCHEDULE_FILE,
        MODEL_COLUMNS,
        model_rows,
    )

    write_csv_atomic(
        EVALUATION_SCHEDULE_FILE,
        EVALUATION_COLUMNS,
        evaluation_rows,
    )

    report = {
        "activity": "5.6.1",
        "status": "PASSED",
        "experiment_arm": "mismatched_only",
        "result_arm_label": "X",
        "training_condition": "clean",
        "validation_condition": "clean",
        "severity_unit": "kbit/s",
        "severity_notes": {
            "g711_ulaw": "standardized nominal bitrate (64 kbit/s)",
            "g711_alaw": "standardized nominal bitrate (64 kbit/s)",
            "gsm_fr": "standardized nominal bitrate (13 kbit/s)",
            "speex_nb": "no configured bitrate; severity left empty",
            "clean": "control; no severity",
            "identity": "control; no severity",
        },
        "selection_source": str(
            SELECTED_FILE.relative_to(ROOT)
        ),
        "selection_sha256": selection_hash,
        "partition_count": len(partitions),
        "classifier_count": len(CLASSIFIERS),
        "condition_count": len(conditions),
        "model_fit_count": len(model_rows),
        "evaluation_count": len(evaluation_rows),
        "model_schedule": str(
            MODEL_SCHEDULE_FILE.relative_to(ROOT)
        ),
        "evaluation_schedule": str(
            EVALUATION_SCHEDULE_FILE.relative_to(ROOT)
        ),
        "model_schedule_sha256": file_sha256(
            MODEL_SCHEDULE_FILE
        ),
        "evaluation_schedule_sha256": file_sha256(
            EVALUATION_SCHEDULE_FILE
        ),
        "model_training_performed": False,
        "test_evaluation_performed": False,
    }

    write_json_atomic(
        REPORT_FILE,
        report,
    )

    print()
    print("TASK 5.6.1 - FULL EXPERIMENT SCHEDULE")
    print("=" * 60)
    print("Frozen partitions: 100/100")
    print("Selected classifiers: 4/4")
    print("Audio conditions: 27/27")
    print("Family and severity metadata: PASSED")
    print("Scheduled model fits: 400/400")
    print("Scheduled evaluations: 10800/10800")
    print("Model training performed: No")
    print("Test evaluation performed: No")
    print("TASK 5.6.1: PASSED")


# 18. The selected operation is executed
def main():

    arguments = get_arguments()

    if arguments.action == "validate-inputs":
        validate_inputs()

    elif arguments.action == "build":
        build_schedule()


if __name__ == "__main__":
    main()