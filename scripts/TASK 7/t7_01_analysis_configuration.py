# TASK 7.1 - Analysis Preparation

import csv
import hashlib
import itertools
import json
import platform
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

# 1. Project directory structure
ROOT = Path(__file__).resolve().parents[2]

TASK5 = ROOT / "outputs/TASK 5"
TASK6 = ROOT / "outputs/TASK 6"
TASK7 = ROOT / "outputs/TASK 7"

FIGURES = TASK7 / "figures"
TABLES = TASK7 / "tables"
VALIDATION = TASK7 / "validation"
DOCUMENTATION = TASK7 / "documentation"

MANIFEST = ROOT / "outputs/TASK 1/manifest.csv"
PARTITIONS = ROOT / "outputs/TASK 2/partitions"

SOURCE = TASK5 / "results/stage2/mismatched_results.csv"
SELECTION = TASK5 / "selection"

REPORT = VALIDATION / "analysis_preparation_verification.json"
CONFIGURATION = DOCUMENTATION / "analysis_configuration.json"

TOLERANCE = 1e-12


# 2. Experimental scope and analysis configuration
CLASSIFIERS = [
    "SVM",
    "MLP",
    "Random Forest",
    "k-NN",
]

EMOTIONS = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]

EMOTION_LABELS = {
    "ANG": "Anger",
    "DIS": "Disgust",
    "FEA": "Fear",
    "HAP": "Happiness",
    "NEU": "Neutral",
    "SAD": "Sadness",
}

CODEC_GROUPS = {
    "G.711": ["g711_alaw", "g711_ulaw"],
    "G.722": ["g722_64k"],
    "G.726": [
        "g726_16k",
        "g726_24k",
        "g726_32k",
        "g726_40k",
    ],
    "GSM-FR": ["gsm_fr"],
    "Opus": [
        "opus_6k",
        "opus_8k",
        "opus_12k",
        "opus_16k",
        "opus_24k",
        "opus_32k",
        "opus_64k",
    ],
    "Speex": ["speex_nb"],
    "Codec2": [
        "codec2_1600",
        "codec2_2400",
        "codec2_3200",
    ],
    "MP3": ["mp3_32k", "mp3_64k", "mp3_128k"],
    "AAC": ["aac_32k", "aac_64k", "aac_128k"],
}

CODECS = [
    condition
    for conditions in CODEC_GROUPS.values()
    for condition in conditions
]

CONDITIONS = ["clean", "identity", *CODECS]

CONDITION_LABELS = {
    "clean": "Clean",
    "identity": "Identity",
    "g711_alaw": "G.711 A-law",
    "g711_ulaw": "G.711 mu-law",
    "g722_64k": "G.722 64k",
    "gsm_fr": "GSM-FR",
    "speex_nb": "Speex NB",
    "codec2_1600": "Codec2 1.6k",
    "codec2_2400": "Codec2 2.4k",
    "codec2_3200": "Codec2 3.2k",
}

for group in ["G.726", "Opus", "MP3", "AAC"]:
    for condition in CODEC_GROUPS[group]:
        rate = condition.rsplit("_", 1)[1]
        CONDITION_LABELS[condition] = f"{group} {rate}"

PARTITION_IDS = list(range(100))

CHANCE_UNIFORM = 1 / 6
CHANCE_MAJORITY = 1271 / 7442

SCOPE = {
    "semester": 1,
    "corpus": "CREMA-D",
    "recordings": 7442,
    "speakers": 91,
    "extractor": "xlsr_300m",
    "embedding_dimension": 2048,
    "evaluation_arm": "X",
    "training_condition": "clean",
    "degradation_family": "family_b",
    "codec_conditions": 25,
    "evaluation_conditions": 27,
    "partitions": 100,
    "classifiers": CLASSIFIERS,
    "primary_metric": "macro_f1",
    "secondary_metric": "accuracy",
    "additional_training": False,
    "additional_feature_extraction": False,
    "pca_analysis": "Existing clean-validation results only",
    "cross_extractor_comparison": "Deferred",
    "matched_vs_mismatched_comparison": "Deferred",
}


# 3. Visualization standards and figure export configuration
CLASSIFIER_COLORS = {
    "SVM": "#0072B2",
    "MLP": "#D55E00",
    "Random Forest": "#009E73",
    "k-NN": "#CC79A7",
}

EMOTION_COLORS = {
    "ANG": "#C44E52",
    "DIS": "#8172B3",
    "FEA": "#4C72B0",
    "HAP": "#DD8452",
    "NEU": "#8C8C8C",
    "SAD": "#55A6A6",
}

CLASSIFIER_MARKERS = {
    "SVM": "o",
    "MLP": "s",
    "Random Forest": "^",
    "k-NN": "D",
}

FIGURE_CATEGORIES = [
    "experimental_design",
    "hyperparameter_pca",
    "performance",
    "robustness",
    "statistical_significance",
    "emotion_level",
    "confusion_matrices",
]

FIGURE_DPI = 300
FIGURE_FORMATS = ["png"]

PERFORMANCE_CMAP = "viridis"
DIFFERENCE_CMAP = "RdBu"
CONFUSION_CMAP = "Blues"

PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "figure.figsize": (10, 6),
    "figure.dpi": 120,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "axes.grid": False,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "grid.color": "#DDDDDD",
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.8,
    "savefig.dpi": FIGURE_DPI,
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def configure_plotting():
    matplotlib.rcParams.update(PLOT_STYLE)


configure_plotting()

# 4. Shared utilities for loading and verifying statistical datasets
EXPECTED_DATASETS = {
    "performance_aggregation.csv": 108,
    "clean_baseline.csv": 400,
    "paired_baseline_differences.csv": 10400,
    "aggregated_baseline_differences.csv": 104,
    "statistical_significance.csv": 200,
    "partition_emotion_f1.csv": 64800,
    "aggregated_emotion_f1.csv": 648,
    "paired_emotion_differences.csv": 62400,
    "aggregated_emotion_differences.csv": 624,
    "aggregated_confusion_matrices.csv": 3888,
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def write_json(path, content):
    path.write_text(
        json.dumps(
            content,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


def relative(path):
    return path.relative_to(ROOT).as_posix()


def csv_row_count(path):
    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.reader(file)
        next(reader)
        return sum(1 for row in reader if row)


def load_task6(filename):
    require(
        filename in EXPECTED_DATASETS,
        f"Unknown statistical dataset: {filename}"
    )

    return pd.read_csv(
        TASK6 / "results" / filename,
        keep_default_na=False,
        float_precision="round_trip",
    )


def save_figure(fig, category, name):
    require(
        category in FIGURE_CATEGORIES,
        f"Unknown figure category: {category}"
    )

    require(
        name and Path(name).name == name
        and not Path(name).suffix,
        "Provide a filename without path or extension."
    )

    destination = FIGURES / category

    require(
        destination.is_dir(),
        f"Missing figure directory: {destination}"
    )

    exported = []

    for extension in FIGURE_FORMATS:

        path = destination / f"{name}.{extension}"

        options = {
            "dpi": FIGURE_DPI,
            "bbox_inches": "tight",
            "facecolor": "white",
        }

        if extension == "pdf":
            options["metadata"] = {
                "CreationDate": None,
                "ModDate": None,
            }

        fig.savefig(path, **options)

        require(
            path.stat().st_size > 0,
            f"Empty figure export: {path.name}"
        )

        exported.append(relative(path))

    return exported



# 5. TASK 7.1.1 - Confirm analysis scope
def verify_scope():

    require(
        len(CLASSIFIERS) == 4,
        "Incorrect classifier count."
    )

    require(
        len(EMOTIONS) == 6,
        "Incorrect emotion count."
    )

    require(
        len(CODECS) == len(set(CODECS)) == 25,
        "Incorrect codec condition inventory."
    )

    require(
        len(CONDITIONS) == 27,
        "Incorrect evaluation condition count."
    )

    require(
        set(CONDITION_LABELS) == set(CONDITIONS),
        "Incomplete condition labels."
    )

    print("Corpus: CREMA-D")
    print("Extractor: XLS-R 300M")
    print("Evaluation arm: mismatched (X)")
    print("Degradation family: Family B")
    print("Classifiers:", len(CLASSIFIERS))
    print("Codec conditions:", len(CODECS))
    print("Evaluation conditions:", len(CONDITIONS))
    print("Frozen partitions:", len(PARTITION_IDS))
    print("Additional training required: No")

    print("\n7.1.1 - Confirm analysis scope: PASSED")


# 6. TASK 7.1.2 - Verify analysis inputs
def verify_inputs():

    verified = {}

    def register(path, expected_hash=None):

        require(
            path.is_file() and path.stat().st_size > 0,
            f"Missing or empty input: {path}"
        )

        checksum = sha256(path)

        if expected_hash is not None:

            require(
                checksum == expected_hash,
                f"Checksum mismatch: {path}"
            )

        verified[relative(path)] = checksum

    # Task 1 - Manifest

    metadata_path = (
        ROOT / "outputs/TASK 4/metadata/xlsr_300m/clean.json"
    )

    register(metadata_path)

    metadata = read_json(metadata_path)

    register(
        MANIFEST,
        metadata["manifest_sha256"],
    )

    manifest = pd.read_csv(MANIFEST)

    require(len(manifest) == 7442, "Incorrect manifest size.")
    require(
        manifest["speaker_id"].nunique() == 91,
        "Incorrect speaker count."
    )

    emotion_counts = (
        manifest["emotion"].astype(str)
        .str.upper()
        .value_counts()
        .to_dict()
    )

    require(
        emotion_counts == {
            emotion: 1087 if emotion == "NEU" else 1271
            for emotion in EMOTIONS
        },
        "Incorrect emotion distribution."
    )

    print("\nTASK 1 - Manifest: VERIFIED")

    # Task 2 - Frozen partitions

    emotion_report_path = (
        TASK6 / "validation/emotion_metrics_verification.json"
    )

    register(emotion_report_path)

    emotion_report = read_json(emotion_report_path)

    require(
        emotion_report["status"] == "PASSED",
        "Emotion metrics validation did not pass."
    )

    historical_inputs = emotion_report["input_sha256"]

    expected_partition_names = {
        f"p{i:03d}.json"
        for i in PARTITION_IDS
    }

    require(
        {p.name for p in PARTITIONS.glob("p*.json")}
        == expected_partition_names,
        "Incorrect frozen partition inventory."
    )

    for partition in PARTITION_IDS:

        path = PARTITIONS / f"p{partition:03d}.json"

        require(
            relative(path) in historical_inputs,
            f"Missing recorded partition checksum: {path.name}"
        )

        register(
            path,
            historical_inputs[relative(path)]
        )

    print("TASK 2 - Frozen partitions: 100/100 VERIFIED")

    # Task 3 - Codec configuration

    register(
        ROOT / "scripts/TASK 3/codec_config.py"
    )

    print("TASK 3 - Codec configuration: AVAILABLE")

    # Task 4 - Feature provenance

    print("TASK 4 - Clean feature metadata and manifest hash: VERIFIED")

    # Task 5 - Original evaluation results

    task5_report_path = (
        TASK5 / "validation/final_validation_summary.json"
    )

    register(task5_report_path)

    task5_report = read_json(task5_report_path)

    require(
        task5_report["status"] == "PASSED",
        "Task 5 final validation did not pass."
    )

    register(
        SOURCE,
        task5_report["results_sha256"],
    )

    source = pd.read_csv(
        SOURCE,
        keep_default_na=False,
    )

    require(
        len(source) == 10800,
        "Incorrect Task 5 evaluation count."
    )

    expected_keys = set(
        itertools.product(
            CLASSIFIERS,
            CONDITIONS,
            PARTITION_IDS,
        )
    )

    actual_keys = set(
        source[
            ["classifier", "condition", "partition"]
        ].itertuples(index=False, name=None)
    )

    require(
        actual_keys == expected_keys
        and len(actual_keys) == len(source),
        "Missing or duplicate evaluation combinations."
    )

    require(
        set(source["arm"]) == {"X"}
        and set(source["extractor"]) == {"xlsr_300m"},
        "Unexpected experimental scope."
    )

    values = source[
        ["test_macro_f1", "test_accuracy"]
    ].to_numpy(dtype=float)

    require(
        np.isfinite(values).all()
        and (values >= 0).all()
        and (values <= 1).all(),
        "Invalid source metric values."
    )

    print("TASK 5 - Evaluation results: 10800/10800 VERIFIED")

    # Task 5 - Stage 1 model-selection evidence

    final_report_path = (
        TASK6 / "validation/final_metrics_validation.json"
    )

    register(final_report_path)

    final_report = read_json(final_report_path)

    reference_commit = final_report[
        "preservation"
    ]["task5_git_reference_commit"]

    stage1_files = {
        "stage1_search_plan.csv": 2460,
        "stage1_validation_results.csv": 2460,
        "stage1_configuration_ranking.csv": 492,
        "stage1_search_metadata.json": None,
        "stage1_selection_report.json": None,
        "stage1_selected_configurations.json": None,
    }

    for name, expected_rows in stage1_files.items():

        path = SELECTION / name

        register(path)

        if expected_rows is not None:

            require(
                csv_row_count(path) == expected_rows,
                f"Incorrect Stage 1 row count: {name}"
            )

        else:
            read_json(path)

        # Verify the file existed in the Task 5 reference commit.

        tracked = subprocess.run(
            [
                "git", "cat-file", "-e",
                f"{reference_commit}:{relative(path)}"
            ],
            cwd=ROOT,
            capture_output=True,
        )

        require(
            tracked.returncode == 0,
            f"Missing historical Git artifact: {name}"
        )

        comparison = subprocess.run(
            [
                "git", "diff", "--quiet",
                reference_commit, "--", relative(path)
            ],
            cwd=ROOT,
            capture_output=True,
        )

        require(
            comparison.returncode == 0,
            f"Stage 1 artifact differs from reference: {name}"
        )

    print("TASK 5 - Stage 1 selection artifacts: VERIFIED")

    # Task 6 - Final validation and statistical datasets

    require(
        final_report["status"] == "PASSED_WITH_LIMITATION",
        "Unexpected Task 6 final validation status."
    )

    require(
        final_report["discrepancies"] == 0,
        "Unresolved Task 6 numerical discrepancies."
    )

    require(
        final_report["output_inventory"]
        == EXPECTED_DATASETS,
        "Incorrect Task 6 dataset inventory."
    )

    for name, expected_rows in EXPECTED_DATASETS.items():

        path = TASK6 / "results" / name

        expected_hash = final_report[
            "reproducibility"
        ]["dataset_comparisons"][name]["original_sha256"]

        register(path, expected_hash)

        require(
            csv_row_count(path) == expected_rows,
            f"Incorrect statistical dataset size: {name}"
        )

    total_rows = sum(EXPECTED_DATASETS.values())

    require(
        total_rows == final_report["total_output_rows"],
        "Incorrect total statistical record count."
    )

    print("TASK 6 - Statistical datasets: 10/10 VERIFIED")
    print("TASK 6 - Statistical rows:", total_rows)
    print("TASK 6 - Numerical discrepancies: 0")

    # Statistical environment compatibility

    statistical_report_path = (
        TASK6 / "validation/statistical_significance_verification.json"
    )

    register(statistical_report_path)

    statistical_report = read_json(statistical_report_path)

    require(
        statistical_report["status"] == "PASSED",
        "Statistical significance validation did not pass."
    )

    require(
        np.__version__ == statistical_report["numpy_version"],
        "NumPy version changed since Task 6."
    )

    require(
        pd.__version__ == statistical_report["pandas_version"],
        "pandas version changed since Task 6."
    )

    print("\n7.1.2 - Verify analysis inputs: PASSED")

    return verified


# 7. TASK 7.1.3 - Configure visualization standards
def verify_visualization():

    from matplotlib.colors import is_color_like
    from matplotlib import font_manager

    require(
        set(CLASSIFIER_COLORS) == set(CLASSIFIERS),
        "Incomplete classifier colors."
    )

    require(
        set(EMOTION_COLORS) == set(EMOTIONS),
        "Incomplete emotion colors."
    )

    require(
        all(
            is_color_like(color)
            for color in [
                *CLASSIFIER_COLORS.values(),
                *EMOTION_COLORS.values(),
            ]
        ),
        "Invalid visualization colors."
    )

    require(
        len(set(CLASSIFIER_COLORS.values())) == 4,
        "Duplicate classifier colors."
    )

    font_manager.findfont(
        "DejaVu Sans",
        fallback_to_default=False,
    )

    for colormap in [
        PERFORMANCE_CMAP,
        DIFFERENCE_CMAP,
        CONFUSION_CMAP,
    ]:
        require(
            colormap in matplotlib.colormaps,
            f"Unavailable colormap: {colormap}"
        )

    require(
        matplotlib.get_backend().lower() == "agg",
        "Incorrect non-interactive plotting backend."
    )

    print("\nVISUALIZATION ENVIRONMENT")
    print("Python:", platform.python_version())
    print("Matplotlib:", matplotlib.__version__)
    print("NumPy:", np.__version__)
    print("pandas:", pd.__version__)
    print("Backend:", matplotlib.get_backend())
    print("Figure resolution:", FIGURE_DPI, "DPI")
    print("Export formats:", ", ".join(FIGURE_FORMATS))
    print("Font: DejaVu Sans")

    print("\n7.1.3 - Configure visualization standards: PASSED")



# 8. TASK 7.1.4 - Prepare analysis structure
def verify_structure():

    directories = [
        ROOT / "scripts/TASK 7",
        FIGURES,
        *[
            FIGURES / category
            for category in FIGURE_CATEGORIES
        ],
        TABLES,
        VALIDATION,
        DOCUMENTATION,
        ROOT / "pilot/TASK 7/scripts",
        ROOT / "pilot/TASK 7/output",
    ]

    for directory in directories:

        require(
            directory.is_dir(),
            f"Missing directory: {directory}"
        )

    configuration = {
        "scope": SCOPE,
        "classifier_order": CLASSIFIERS,
        "classifier_colors": CLASSIFIER_COLORS,
        "classifier_markers": CLASSIFIER_MARKERS,
        "emotion_order": EMOTIONS,
        "emotion_labels": EMOTION_LABELS,
        "emotion_colors": EMOTION_COLORS,
        "codec_groups": CODEC_GROUPS,
        "condition_order": CONDITIONS,
        "condition_labels": CONDITION_LABELS,
        "figure_categories": FIGURE_CATEGORIES,
        "figure_dpi": FIGURE_DPI,
        "figure_formats": FIGURE_FORMATS,
        "performance_colormap": PERFORMANCE_CMAP,
        "difference_colormap": DIFFERENCE_CMAP,
        "confusion_colormap": CONFUSION_CMAP,
        "plot_style": PLOT_STYLE,
        "numerical_tolerance": TOLERANCE,
        "performance_display_unit": "percent",
        "difference_display_unit": "percentage_points",
        "chance_accuracy_uniform": CHANCE_UNIFORM,
        "chance_accuracy_majority_corpus": CHANCE_MAJORITY,
        "chance_references_apply_to": "accuracy_only",
        "difference_definition": "condition_minus_clean",
        "aggregation": "unweighted_partition_level",
        "standard_deviation_ddof": 1,
        "percentiles": [2.5, 97.5],
        "percentile_method": "linear",
        "interval_type": "empirical_percentile_interval",
        "significance_alpha": 0.05,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "backend": matplotlib.get_backend(),
        },
        "directories": [
            relative(path) for path in directories
        ],
    }

    write_json(CONFIGURATION, configuration)

    require(
        read_json(CONFIGURATION)["condition_order"]
        == CONDITIONS,
        "Configuration export verification failed."
    )

    print("\nANALYSIS STRUCTURE")
    print("Required directories verified:", len(directories))
    print("Shared loading utilities: CONFIGURED")
    print("Shared figure export utilities: CONFIGURED")
    print("Analysis configuration: SAVED")

    print("\n7.1.4 - Prepare analysis structure: PASSED")

    return len(directories)



# 9. Execution and final verification
def main():

    print("TASK 7.1 - ANALYSIS PREPARATION")
    print("=" * 70)

    verify_scope()
    verified_inputs = verify_inputs()
    verify_visualization()
    directory_count = verify_structure()

    # Confirm that every inspected source remains unchanged.

    for name, expected_hash in verified_inputs.items():

        require(
            sha256(ROOT / name) == expected_hash,
            f"Source modified during preparation: {name}"
        )

    report = {
        "task": "7.1",
        "status": "PASSED",
        "activities": {
            "7.1.1": "PASSED",
            "7.1.2": "PASSED",
            "7.1.3": "PASSED",
            "7.1.4": "PASSED",
        },
        "scope": SCOPE,
        "input_files_checked": len(verified_inputs),
        "input_sha256": verified_inputs,
        "statistical_datasets_verified": 10,
        "statistical_rows_verified": sum(
            EXPECTED_DATASETS.values()
        ),
        "evaluation_records_verified": 10800,
        "frozen_partitions_verified": 100,
        "stage1_trials_verified": 2460,
        "directories_verified": directory_count,
        "configuration_file": relative(CONFIGURATION),
        "configuration_sha256": sha256(CONFIGURATION),
        "source_files_unchanged": True,
        "model_training_performed": False,
        "feature_extraction_performed": False,
        "figures_generated": 0,
        "discrepancies": 0,
        "limitations": [
            "Task 6 historical source-preservation limitation retained.",
            "Raw audio, feature arrays and individual confusion matrices "
            "were not revalidated because Task 7 uses existing statistical outputs.",
            "Repeated partition dependence remains applicable.",
        ],
    }

    write_json(REPORT, report)

    print("\nFINAL VALIDATION SUMMARY")
    print("=" * 70)
    print("Activities executed: 4")
    print("Statistical datasets verified: 10")
    print("Statistical rows verified: 143572")
    print("Original evaluation records: 10800")
    print("Stage 1 validation trials: 2460")
    print("Frozen partitions verified: 100")
    print("Input files checked:", len(verified_inputs))
    print("Source files unchanged: Yes")
    print("Model training performed: No")
    print("Feature extraction performed: No")
    print("Figures generated: 0")
    print("Discrepancies: 0")

    print("\nGENERATED FILES")
    print(relative(CONFIGURATION))
    print(relative(REPORT))

    print("\nTASK 7.1: PASSED")


if __name__ == "__main__":
    main()