# Task 7.8 - Figure generation and validation

import argparse
import html
import importlib
import itertools
import os
import runpy
import shutil
import tempfile

from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from PIL import Image, ImageChops

from t7_01_analysis_configuration import (
    ROOT,
    TASK6,
    FIGURES,
    TABLES,
    VALIDATION,
    DOCUMENTATION,
    CLASSIFIERS,
    CONDITIONS,
    CODECS,
    CODEC_GROUPS,
    CONDITION_LABELS,
    EMOTIONS,
    EMOTION_LABELS,
    FIGURE_FORMATS,
    FIGURE_DPI,
    TOLERANCE,
    require,
    sha256,
    read_json,
    write_json,
    relative,
)

from matplotlib.figure import Figure


# 1. Project configuration

TASK7 = ROOT / "outputs/TASK 7"
SCRIPTS = ROOT / "scripts/TASK 7"
RESULTS = TASK6 / "results"

REPORT = VALIDATION / "figure_generation_verification.json"

INVENTORY_FILE = DOCUMENTATION / "figure_inventory.csv"
CAPTIONS_FILE = DOCUMENTATION / "figure_captions.md"
GALLERY_FILE = DOCUMENTATION / "figure_gallery.html"

DIRECTORIES = [
    FIGURES,
    TABLES,
    VALIDATION,
    DOCUMENTATION,
]

STAGES = [
    (
        "7.1",
        "t7_01_analysis_configuration.py",
        "analysis_preparation_verification.json",
        0,
        0,
    ),
    (
        "7.2",
        "t7_02_experimental_design.py",
        "experimental_design_verification.json",
        6,
        4,
    ),
    (
        "7.3",
        "t7_03_hyperparameter_pca.py",
        "hyperparameter_pca_verification.json",
        5,
        4,
    ),
    (
        "7.4",
        "t7_04_performance_analysis.py",
        "performance_analysis_verification.json",
        10,
        4,
    ),
    (
        "7.5",
        "t7_05_classifier_robustness.py",
        "classifier_robustness_verification.json",
        6,
        4,
    ),
    (
        "7.6",
        "t7_06_statistical_analysis.py",
        "statistical_analysis_verification.json",
        5,
        3,
    ),
    (
        "7.7",
        "t7_07_emotion_analysis.py",
        "emotion_analysis_verification.json",
        115,
        6,
    ),
]

EXPECTED_MAIN_FIGURES = 39
EXPECTED_CONFUSION_MATRICES = 108
EXPECTED_FIGURES = 147
EXPECTED_TABLES = 25

PLOT_TOLERANCE = TOLERANCE * 100

METRICS = ["macro_f1", "accuracy"]

CLASSIFIER_FILENAMES = {
    "SVM": "svm",
    "MLP": "mlp",
    "Random Forest": "random_forest",
    "k-NN": "knn",
}

CONFUSION_NAMES = {
    f"{CLASSIFIER_FILENAMES[classifier]}_"
    f"{condition}_confusion_matrix": (
        classifier,
        condition,
    )
    for classifier, condition in itertools.product(
        CLASSIFIERS,
        CONDITIONS,
    )
}

MANAGED_CATEGORIES = {
    "experimental_design",
    "hyperparameter_pca",
    "performance",
    "robustness",
    "statistical_significance",
    "emotion_level",
    "confusion_matrices",
}


# 2. Source and output utilities

def read_csv(path):

    return pd.read_csv(
        path,
        keep_default_na=False,
        float_precision="round_trip",
    )


def verify_checksum(filename, expected):

    path = ROOT / filename

    require(
        path.is_file(),
        f"Missing file: {filename}"
    )

    require(
        sha256(path) == expected,
        f"Checksum mismatch: {filename}"
    )


def verify_png(path):

    require(
        path.is_file()
        and path.stat().st_size > 0,
        f"Missing or empty PNG: {path.name}"
    )

    with Image.open(path) as image:

        require(
            image.format == "PNG",
            f"Incorrect image format: {path.name}"
        )

        width, height = image.size

        require(
            width > 0 and height > 0,
            f"Invalid image dimensions: {path.name}"
        )

        dpi = image.info.get("dpi")

        require(
            dpi is not None
            and abs(dpi[0] - FIGURE_DPI) < 1
            and abs(dpi[1] - FIGURE_DPI) < 1,
            f"Incorrect image resolution: {path.name}"
        )

        image.verify()

    with Image.open(path) as image:

        rgb = image.convert("RGB")

        extrema = rgb.getextrema()

        require(
            any(
                minimum != maximum
                for minimum, maximum in extrema
            ),
            f"Blank or uniform image: {path.name}"
        )

    return width, height


# 3. Existing stage reports and inventories are validated

def collect_inventory(require_complete=True):

    report_paths = [
        VALIDATION / report_name
        for _, _, report_name, _, _ in STAGES
    ]

    available = [
        path.is_file()
        for path in report_paths
    ]

    if not any(available):

        require(
            not require_complete,
            "No Task 7 verification reports were found."
        )

        require(
            not list(FIGURES.rglob("*.png"))
            and not list(FIGURES.rglob("*.pdf"))
            and not list(TABLES.glob("*.csv")),
            "Unverified existing outputs were found."
        )

        return None

    require(
        all(available),
        "The existing Task 7 verification inventory "
        "is incomplete."
    )

    figures = []
    tables = {}
    protected = {}
    pdf_files = {}
    stage_reports = {}

    for stage, script, report_name, expected_figures, expected_tables in STAGES:

        path = VALIDATION / report_name

        report = read_json(path)

        require(
            report["status"] == "PASSED"
            and report["discrepancies"] == 0,
            f"Previous verification did not pass: {stage}"
        )

        stage_reports[stage] = relative(path)

        require(
            not report.get(
                "model_training_performed",
                False,
            )
            and not report.get(
                "feature_extraction_performed",
                False,
            ),
            f"Unexpected computational activity: {stage}"
        )

        # 3.1 Protected source files are identified

        for filename, checksum in report.get(
            "input_sha256",
            {},
        ).items():

            verify_checksum(
                filename,
                checksum,
            )

            source_path = (
                ROOT / filename
            ).resolve()

            if not source_path.is_relative_to(
                TASK7.resolve()
            ):

                require(
                    filename not in protected
                    or protected[filename] == checksum,
                    f"Inconsistent source checksum: {filename}"
                )

                protected[filename] = checksum

        # 3.2 Generated figure exports are verified

        stage_figures = report.get(
            "figure_inventory",
            [],
        )

        require(
            len(stage_figures) == expected_figures,
            f"Unexpected figure count: {stage}"
        )

        stage_exports = []

        for figure in stage_figures:

            files = figure["files"]

            checksums = figure["sha256"]

            require(
                set(files) == set(checksums),
                f"Incomplete figure checksums: {stage}"
            )

            for filename in files:

                if (
                    not require_complete
                    and Path(filename).suffix.lower() == ".pdf"
                    and not (ROOT / filename).exists()
                ):
                    print(f"Legacy PDF already absent: {filename}")
                else:
                    verify_checksum(
                        filename,
                        checksums[filename],
                    )

                stage_exports.append(filename)

            png_files = [
                filename
                for filename in files
                if Path(filename).suffix.lower() == ".png"
            ]

            require(
                len(png_files) == 1,
                f"Incorrect PNG coverage: {figure['figure']}"
            )

            filename = png_files[0]

            image_path = ROOT / filename

            require(
                image_path.resolve().is_relative_to(
                    FIGURES.resolve()
                ),
                f"Unexpected figure location: {filename}"
            )

            category = image_path.parent.name

            require(
                category in MANAGED_CATEGORIES,
                f"Unexpected figure category: {category}"
            )

            figures.append({
                "stage": stage,
                "figure": figure["figure"],
                "category": category,
                "caption": figure["caption"],
                "path": filename,
                "sha256": checksums[filename],
            })

            for exported in files:

                if Path(exported).suffix.lower() == ".pdf" and (ROOT / exported).is_file():

                    pdf_files[exported] = checksums[exported]

        if "figure_exports" in report:

            require(
                report["figure_exports"] == len(stage_exports),
                f"Incorrect reported export count: {stage}"
            )

        # 3.3 Analytical tables are verified

        stage_tables = report.get("tables", {})

        require(
            len(stage_tables) == expected_tables,
            f"Unexpected analytical table count: {stage}"
        )

        for filename, checksum in stage_tables.items():

            require(
                filename not in tables,
                f"Duplicate analytical table: {filename}"
            )

            verify_checksum(
                filename,
                checksum,
            )

            tables[filename] = checksum

        # 3.4 Generated documentation is verified

        if (
            "documentation" in report
            and "documentation_sha256" in report
        ):

            verify_checksum(
                report["documentation"],
                report["documentation_sha256"],
            )

        if stage == "7.1":

            verify_checksum(
                relative(
                    DOCUMENTATION
                    / "analysis_configuration.json"
                ),
                report["configuration_sha256"],
            )

    # 3.5 The consolidated inventory is verified

    figure_paths = {
        figure["path"]
        for figure in figures
    }

    require(
        len(figures)
        == len(figure_paths)
        == EXPECTED_FIGURES,
        "Incorrect consolidated figure inventory."
    )

    confusion_count = sum(
        figure["category"] == "confusion_matrices"
        for figure in figures
    )

    require(
        confusion_count == EXPECTED_CONFUSION_MATRICES
        and len(figures) - confusion_count
            == EXPECTED_MAIN_FIGURES,
        "Incorrect principal or supplementary figure count."
    )

    require(
        len(tables) == EXPECTED_TABLES,
        "Incorrect consolidated analytical table inventory."
    )

    expected_confusions = {
        relative(
            FIGURES
            / "confusion_matrices"
            / f"{name}.png"
        )
        for name in CONFUSION_NAMES
    }

    actual_confusions = {
        figure["path"]
        for figure in figures
        if figure["category"] == "confusion_matrices"
    }

    require(
        actual_confusions == expected_confusions,
        "Incomplete confusion-matrix figure coverage."
    )

    actual_png_files = {
        relative(path)
        for path in FIGURES.rglob("*.png")
    }

    actual_csv_files = {
        relative(path)
        for path in TABLES.glob("*.csv")
    }

    require(
        actual_png_files == figure_paths,
        "Unexpected or missing PNG files."
    )

    require(
        actual_csv_files == set(tables),
        "Unexpected or missing analytical CSV files."
    )

    return {
        "figures": figures,
        "tables": tables,
        "pdf_files": pdf_files,
        "protected": protected,
        "stage_reports": stage_reports,
    }


# 4. Independent numerical heatmap references are prepared

def build_plot_references():

    performance = read_csv(
        RESULTS / "performance_aggregation.csv"
    )

    differences = read_csv(
        RESULTS / "aggregated_baseline_differences.csv"
    )

    significance = read_csv(
        RESULTS / "statistical_significance.csv"
    )

    emotion = read_csv(
        RESULTS / "aggregated_emotion_f1.csv"
    )

    emotion_differences = read_csv(
        RESULTS / "aggregated_emotion_differences.csv"
    )

    confusion = read_csv(
        RESULTS / "aggregated_confusion_matrices.csv"
    )

    references = {}

    def performance_matrix(data, column, conditions):

        return data.pivot(
            index="condition",
            columns="classifier",
            values=column,
        ).loc[
            conditions,
            CLASSIFIERS,
        ].to_numpy(dtype=float)

    def emotion_matrix(data, classifier, column):

        return data.loc[
            data["classifier"] == classifier
        ].pivot(
            index="condition",
            columns="emotion",
            values=column,
        ).reindex(
            index=CONDITIONS,
            columns=EMOTIONS,
            fill_value=0,
        ).to_numpy(dtype=float)

    def confusion_matrix(classifier, condition):

        return confusion.loc[
            (confusion["classifier"] == classifier)
            & (confusion["condition"] == condition)
        ].pivot(
            index="true_emotion",
            columns="predicted_emotion",
            values="mean_partition_row_fraction",
        ).loc[
            EMOTIONS,
            EMOTIONS,
        ].to_numpy(dtype=float)

    # 4.1 Overall performance heatmaps

    references["degradation_performance_heatmaps"] = [
        performance_matrix(
            performance,
            f"{metric}_mean",
            CONDITIONS,
        ) * 100
        for metric in METRICS
    ]

    references["degradation_baseline_difference_heatmaps"] = [
        differences.pivot(
            index="condition",
            columns="classifier",
            values=f"delta_{metric}_mean",
        ).reindex(
            index=CONDITIONS,
            columns=CLASSIFIERS,
            fill_value=0,
        ).to_numpy(dtype=float) * 100
        for metric in METRICS
    ]

    references["partition_standard_deviation_heatmaps"] = [
        performance_matrix(
            performance,
            f"{metric}_std",
            CONDITIONS,
        ) * 100
        for metric in METRICS
    ]

    # 4.2 Classifier performance and robustness rankings

    degraded = performance.loc[
        performance["condition"].isin(CODECS)
    ].copy()

    losses = differences.loc[
        differences["condition"].isin(CODECS)
    ].copy()

    references["condition_specific_classifier_rankings"] = [
        pd.DataFrame(
            performance_matrix(
                degraded,
                f"{metric}_mean",
                CODECS,
            )
        ).round(12).rank(
            axis=1,
            method="min",
            ascending=False,
        ).to_numpy()
        for metric in METRICS
    ]

    references["condition_specific_robustness_rankings"] = [
        pd.DataFrame(
            -performance_matrix(
                losses,
                f"delta_{metric}_mean",
                CODECS,
            )
        ).round(12).rank(
            axis=1,
            method="min",
            ascending=True,
        ).to_numpy()
        for metric in METRICS
    ]

    codec_lookup = {
        condition: codec
        for codec, conditions in CODEC_GROUPS.items()
        for condition in conditions
    }

    losses["codec"] = losses["condition"].map(
        codec_lookup
    )

    codec_means = losses.groupby(
        ["codec", "classifier"],
        as_index=False,
    )[
        [
            "delta_macro_f1_mean",
            "delta_accuracy_mean",
        ]
    ].mean()

    references["codec_specific_classifier_robustness"] = [
        -codec_means.pivot(
            index="codec",
            columns="classifier",
            values=f"delta_{metric}_mean",
        ).loc[
            list(CODEC_GROUPS),
            CLASSIFIERS,
        ].to_numpy(dtype=float) * 100
        for metric in METRICS
    ]

    # 4.3 Statistical significance heatmaps

    for metric in METRICS:

        subset = significance.loc[
            significance["metric"] == metric
        ]

        references[
            f"{metric}_statistical_significance_heatmaps"
        ] = [
            (
                performance_matrix(
                    subset,
                    column,
                    CODECS,
                ) <= 0.05
            ).astype(int)
            for column in [
                "p_raw",
                "p_holm_classifier",
                "p_holm_global",
            ]
        ]

    # 4.4 Emotion-level performance and vulnerability heatmaps

    references["clean_emotion_f1_heatmap"] = [
        emotion.loc[
            emotion["condition"] == "clean"
        ].pivot(
            index="emotion",
            columns="classifier",
            values="f1_mean",
        ).loc[
            EMOTIONS,
            CLASSIFIERS,
        ].to_numpy(dtype=float) * 100
    ]

    references["emotion_condition_f1_heatmaps"] = [
        emotion_matrix(
            emotion,
            classifier,
            "f1_mean",
        ) * 100
        for classifier in CLASSIFIERS
    ]

    references["emotion_degradation_loss_heatmaps"] = [
        -emotion_matrix(
            emotion_differences,
            classifier,
            "delta_f1_mean",
        ) * 100
        for classifier in CLASSIFIERS
    ]

    # 4.5 Clean and degraded confusion matrices

    references["clean_confusion_matrices_overview"] = [
        confusion_matrix(
            classifier,
            "clean",
        ) * 100
        for classifier in CLASSIFIERS
    ]

    for name, (
        classifier,
        condition,
    ) in CONFUSION_NAMES.items():

        references[name] = [
            confusion_matrix(
                classifier,
                condition,
            ) * 100
        ]

    # 4.6 Mean classification error shifts

    references["classification_error_shift_heatmaps"] = [
        (
            np.mean(
                [
                    confusion_matrix(
                        classifier,
                        condition,
                    )
                    for condition in CODECS
                ],
                axis=0,
            )
            - confusion_matrix(
                classifier,
                "clean",
            )
        ) * 100
        for classifier in CLASSIFIERS
    ]

    require(
        len(references) == 121,
        "Incorrect numerical plot reference inventory."
    )

    return references


# 5. Rendered numerical plot values are independently audited

def audit_figure(fig, name, references):

    if name not in references:

        return False

    expected_images = references[name]

    image_artists = [
        (ax, image)
        for ax in fig.axes
        for image in ax.images
    ]

    require(
        len(image_artists) == len(expected_images),
        f"Incorrect number of heatmap panels: {name}"
    )

    for (ax, image), expected in zip(
        image_artists,
        expected_images,
    ):

        actual = np.asarray(
            image.get_array(),
            dtype=float,
        )

        require(
            actual.shape == expected.shape
            and np.isfinite(actual).all(),
            f"Invalid plotted matrix: {name}"
        )

        require(
            np.allclose(
                actual,
                expected,
                atol=PLOT_TOLERANCE,
                rtol=0,
            ),
            f"Plotted numerical values differ from source: {name}"
        )

        # 5.1 Confusion-matrix conventions are verified

        if (
            name in CONFUSION_NAMES
            or name == "clean_confusion_matrices_overview"
        ):

            require(
                image.get_clim() == (0, 100),
                f"Incorrect confusion color scale: {name}"
            )

            require(
                ax.get_xlabel() == "Predicted emotion"
                and ax.get_ylabel() == "True emotion",
                f"Incorrect confusion axis orientation: {name}"
            )

            expected_labels = (
                [
                    EMOTION_LABELS[emotion]
                    for emotion in EMOTIONS
                ]
                if name in CONFUSION_NAMES
                else EMOTIONS
            )

            actual_x = [
                label.get_text()
                for label in ax.get_xticklabels()
            ]

            actual_y = [
                label.get_text()
                for label in ax.get_yticklabels()
            ]

            require(
                actual_x == expected_labels
                and actual_y == expected_labels,
                f"Incorrect confusion emotion order: {name}"
            )

            require(
                np.allclose(
                    actual.sum(axis=1),
                    np.full(6, 100.0),
                    atol=PLOT_TOLERANCE,
                    rtol=0,
                ),
                f"Invalid confusion row normalization: {name}"
            )

        # 5.2 Absolute performance color scales are verified

        if name in [
            "degradation_performance_heatmaps",
            "clean_emotion_f1_heatmap",
            "emotion_condition_f1_heatmaps",
        ]:

            require(
                image.get_clim() == (0, 100),
                f"Incorrect absolute performance scale: {name}"
            )

        # 5.3 Signed difference scales are centered on zero

        if name in [
            "degradation_baseline_difference_heatmaps",
            "codec_specific_classifier_robustness",
            "emotion_degradation_loss_heatmaps",
            "classification_error_shift_heatmaps",
        ]:

            minimum, maximum = image.get_clim()

            require(
                abs(minimum + maximum) <= PLOT_TOLERANCE,
                f"Non-symmetric difference color scale: {name}"
            )

    return True


# 6. The complete figure-generation pipeline is executed

def run_pipeline(references):

    require(
        list(FIGURE_FORMATS) == ["png"],
        "Set FIGURE_FORMATS to ['png'] in Task 7.1 first."
    )

    require(
        FIGURE_DPI == 300,
        "Unexpected scientific figure resolution."
    )

    original_savefig = Figure.savefig

    audited = set()
    rendered = set()

    def audited_savefig(fig, filename, *args, **kwargs):

        path = Path(filename)

        require(
            path.suffix.lower() == ".png",
            f"Non-PNG export attempted: {path.name}"
        )

        require(
            path.resolve().is_relative_to(
                FIGURES.resolve()
            ),
            f"Unexpected figure destination: {path}"
        )

        name = path.stem

        if audit_figure(
            fig,
            name,
            references,
        ):

            audited.add(name)

        result = original_savefig(
            fig,
            filename,
            *args,
            **kwargs,
        )

        rendered.add(relative(path))

        return result

    # 6.1 Original stage scripts are executed in sequence

    Figure.savefig = audited_savefig

    try:

        for stage, filename, _, _, _ in STAGES:

            script = SCRIPTS / filename

            require(
                script.is_file(),
                f"Missing analysis script: {filename}"
            )

            print(f"\nEXECUTING TASK {stage}")
            print("-" * 70)

            runpy.run_path(
                str(script),
                run_name="__main__",
            )

    finally:

        Figure.savefig = original_savefig

    require(
        len(rendered) == EXPECTED_FIGURES,
        "Incorrect number of regenerated PNG figures."
    )

    require(
        audited == set(references),
        "Incomplete independent numerical plot audit."
    )

    print("\nComplete analysis pipeline: PASSED")
    print("Independently audited heatmap figures:", len(audited))

    return audited


# 7. Existing outputs are backed up for safe regeneration

def create_backup(destination):

    destination.mkdir(
        parents=True,
        exist_ok=False,
    )

    for directory in DIRECTORIES:

        if directory.exists():

            shutil.copytree(
                directory,
                destination / directory.name,
            )


def restore_backup(destination):

    for directory in DIRECTORIES:

        if directory.exists():

            shutil.rmtree(directory)

        saved = destination / directory.name

        if saved.exists():

            shutil.copytree(
                saved,
                directory,
            )


def backup_path(destination, filename):

    path = ROOT / filename

    return (
        destination
        / path.relative_to(TASK7)
    )


# 8. Task 7.8.3 - Verify reproducibility

def compare_png(original, regenerated):

    with Image.open(original) as first:

        with Image.open(regenerated) as second:

            require(
                first.size == second.size,
                f"Image dimensions changed: {regenerated.name}"
            )

            first_rgb = first.convert("RGB")
            second_rgb = second.convert("RGB")

            difference = ImageChops.difference(
                first_rgb,
                second_rgb,
            )

            require(
                difference.getbbox() is None,
                f"Regenerated image pixels differ: "
                f"{regenerated.name}"
            )


def compare_tables(original, regenerated):

    if sha256(original) == sha256(regenerated):

        return True

    first = read_csv(original)

    second = read_csv(regenerated)

    pd.testing.assert_frame_equal(
        first,
        second,
        check_dtype=False,
        check_exact=False,
        atol=TOLERANCE,
        rtol=0,
    )

    return False


def verify_reproducibility(
    previous,
    current,
    backup,
):

    previous_figures = {
        figure["path"]: figure
        for figure in previous["figures"]
    }

    current_figures = {
        figure["path"]: figure
        for figure in current["figures"]
    }

    require(
        set(previous_figures) == set(current_figures),
        "Figure inventory changed during regeneration."
    )

    require(
        set(previous["tables"]) == set(current["tables"]),
        "Analytical table inventory changed during regeneration."
    )

    image_checks = 0
    byte_identical_images = 0

    table_checks = 0
    byte_identical_tables = 0

    for filename in sorted(current_figures):

        original = backup_path(
            backup,
            filename,
        )

        regenerated = ROOT / filename

        compare_png(
            original,
            regenerated,
        )

        image_checks += 1

        if sha256(original) == sha256(regenerated):

            byte_identical_images += 1

        require(
            previous_figures[filename]["caption"]
            == current_figures[filename]["caption"],
            f"Figure caption changed: {filename}"
        )

    for filename in sorted(current["tables"]):

        original = backup_path(
            backup,
            filename,
        )

        regenerated = ROOT / filename

        identical = compare_tables(
            original,
            regenerated,
        )

        table_checks += 1

        if identical:

            byte_identical_tables += 1

    require(
        image_checks == EXPECTED_FIGURES
        and table_checks == EXPECTED_TABLES,
        "Incomplete reproducibility checks."
    )

    print("\n7.8.3 - Verify reproducibility: PASSED")
    print("Pixel-identical PNG figures:", image_checks)
    print("Byte-identical PNG figures:", byte_identical_images)
    print("Numerically equivalent tables:", table_checks)
    print("Byte-identical tables:", byte_identical_tables)

    return {
        "pixel_identical_figures": image_checks,
        "byte_identical_figures": byte_identical_images,
        "numerically_equivalent_tables": table_checks,
        "byte_identical_tables": byte_identical_tables,
    }


# 9. Protected source artifacts are independently verified

def verify_protected_sources(previous, current):

    if previous is not None:

        require(
            previous["protected"] == current["protected"],
            "Protected source inventory changed."
        )

    for filename, checksum in current["protected"].items():

        verify_checksum(
            filename,
            checksum,
        )

    print(
        "Protected source files verified:",
        len(current["protected"]),
    )


# 10. Previously inventoried PDF exports are removed

def remove_legacy_pdfs(previous, current):

    require(
        not current["pdf_files"],
        "New verification reports still contain PDF exports."
    )

    expected = (
        previous["pdf_files"]
        if previous is not None
        else {}
    )

    actual = {
        relative(path)
        for path in FIGURES.rglob("*.pdf")
    }

    require(
        actual == set(expected),
        "Unexpected PDF inventory. No PDFs were removed."
    )

    for filename, checksum in expected.items():

        verify_checksum(
            filename,
            checksum,
        )

    for filename in sorted(expected):

        path = ROOT / filename

        require(
            path.resolve().is_relative_to(
                FIGURES.resolve()
            )
            and path.suffix.lower() == ".pdf",
            f"Unsafe PDF removal path: {filename}"
        )

        path.unlink()

    require(
        not list(FIGURES.rglob("*.pdf")),
        "PDF figure exports remain."
    )

    print("Redundant PDF exports removed:", len(expected))

    return len(expected)


# 11. Task 7.8.4 - Finalize figure exports

def finalize_inventory(current):

    records = []

    for index, figure in enumerate(
        current["figures"],
        start=1,
    ):

        path = ROOT / figure["path"]

        width, height = verify_png(path)

        require(
            sha256(path) == figure["sha256"],
            f"Final image checksum mismatch: {path.name}"
        )

        records.append({
            "inventory_id": f"F{index:03d}",
            "stage": figure["stage"],
            "category": figure["category"],
            "figure": figure["figure"],
            "figure_type": (
                "supplementary_confusion_matrix"
                if figure["category"] == "confusion_matrices"
                else "principal_scientific_figure"
            ),
            "path": figure["path"],
            "format": "PNG",
            "dpi": FIGURE_DPI,
            "width_px": width,
            "height_px": height,
            "file_size_bytes": path.stat().st_size,
            "sha256": figure["sha256"],
            "caption": figure["caption"],
        })

    inventory = pd.DataFrame(records)

    require(
        len(inventory) == EXPECTED_FIGURES
        and inventory["path"].is_unique,
        "Incorrect final figure inventory."
    )

    inventory.to_csv(
        INVENTORY_FILE,
        index=False,
    )

    # 11.1 All figure captions are consolidated

    lines = [
        "# Task 7 - Figure Captions",
        "",
        "Principal scientific figures: 39.",
        "",
        "Supplementary confusion matrices: 108.",
        "",
        "Inventory identifiers are not final research "
        "report figure numbers.",
        "",
    ]

    previous_category = None

    for row in records:

        category = row["category"]

        if category != previous_category:

            lines.extend([
                f"## {category.replace('_', ' ').title()}",
                "",
            ])

            previous_category = category

        lines.extend([
            f"### {row['inventory_id']} - {row['figure']}",
            "",
            row["caption"],
            "",
            f"File: `{row['path']}`",
            "",
        ])

    CAPTIONS_FILE.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    # 11.2 A local visual inspection gallery is generated

    build_gallery(records)

    print("Final figure inventory:", len(inventory))
    print("All PNG formats and resolutions: VERIFIED")
    print("\n7.8.4 - Finalize figure exports: PASSED")

    return records


# 12. The complete visual review gallery is generated

def build_gallery(records):

    sections = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="UTF-8">',
        "<title>Task 7 - Scientific Figure Gallery</title>",
        """
        <style>
            body {
                font-family: Arial, sans-serif;
                background: #f4f4f4;
                color: #222;
                max-width: 1500px;
                margin: auto;
                padding: 32px;
            }
            h1, h2 {
                margin-bottom: 16px;
            }
            .grid {
                display: grid;
                grid-template-columns:
                    repeat(auto-fit, minmax(360px, 1fr));
                gap: 20px;
            }
            .figure {
                background: white;
                border: 1px solid #ddd;
                padding: 20px;
            }
            img {
                display: block;
                width: 100%;
                height: auto;
            }
            p {
                font-size: 14px;
                line-height: 1.5;
            }
            a {
                color: #0072B2;
            }
        </style>
        """,
        "</head>",
        "<body>",
        "<h1>Task 7 - Scientific Figure Gallery</h1>",
        "<p>39 principal figures and "
        "108 supplementary confusion matrices.</p>",
        "<p>Click any image to inspect its full resolution.</p>",
        "<p>Review labels, legends, scales, annotations, "
        "reference lines, readability and captions.</p>",
    ]

    for category in dict.fromkeys(
        row["category"]
        for row in records
    ):

        title = category.replace(
            "_",
            " ",
        ).title()

        sections.extend([
            f"<h2>{html.escape(title)}</h2>",
            '<div class="grid">',
        ])

        for row in records:

            if row["category"] != category:

                continue

            path = ROOT / row["path"]

            relative_url = quote(
                os.path.relpath(
                    path,
                    GALLERY_FILE.parent,
                ).replace("\\", "/"),
                safe="/",
            )

            title = html.escape(
                row["inventory_id"]
                + " - "
                + row["figure"]
            )

            caption = html.escape(
                row["caption"]
            )

            sections.extend([
                '<div class="figure">',
                f"<h3>{title}</h3>",
                f'<a href="{relative_url}" '
                'target="_blank" rel="noopener">',
                f'<img src="{relative_url}" '
                f'alt="{title}" loading="lazy">',
                "</a>",
                f"<p>{caption}</p>",
                "</div>",
            ])

        sections.append("</div>")

    sections.extend([
        "</body>",
        "</html>",
    ])

    GALLERY_FILE.write_text(
        "\n".join(sections),
        encoding="utf-8",
    )


# 13. The final implementation report is recorded

def write_final_report(
    current,
    records,
    audited,
    reproducibility,
    removed_pdfs,
    comparison_reference,
):

    report = {
        "task": "7.8",
        "status": "PASSED_PENDING_VISUAL_REVIEW",
        "activities": {
            "7.8.1": "PASSED",
            "7.8.2": "AUTOMATED_CHECKS_PASSED_PENDING_VISUAL_REVIEW",
            "7.8.3": "PASSED",
            "7.8.4": "PASSED",
        },
        "analysis_scripts_executed": [
            filename
            for _, filename, _, _, _ in STAGES
        ],
        "stage_reports": current["stage_reports"],
        "principal_scientific_figures": EXPECTED_MAIN_FIGURES,
        "supplementary_confusion_matrices": (
            EXPECTED_CONFUSION_MATRICES
        ),
        "total_png_figures": len(records),
        "analytical_tables": len(current["tables"]),
        "pdf_exports_remaining": 0,
        "legacy_pdf_exports_removed": removed_pdfs,
        "figure_dpi": FIGURE_DPI,
        "figure_formats": ["png"],
        "numerical_heatmap_figures_audited": len(audited),
        "numerically_audited_figures": sorted(audited),
        "confusion_axis_orientation_verified": True,
        "confusion_emotion_order_verified": True,
        "confusion_normalization_verified": True,
        "absolute_performance_color_scales_verified": True,
        "signed_difference_color_scales_verified": True,
        "reproducibility_reference": comparison_reference,
        "reproducibility": reproducibility,
        "numerical_tolerance": TOLERANCE,
        "plot_tolerance_percentage_points": PLOT_TOLERANCE,
        "protected_source_files_verified": (
            len(current["protected"])
        ),
        "protected_source_sha256": current["protected"],
        "figure_inventory": relative(INVENTORY_FILE),
        "figure_inventory_sha256": sha256(INVENTORY_FILE),
        "figure_captions": relative(CAPTIONS_FILE),
        "figure_captions_sha256": sha256(CAPTIONS_FILE),
        "visual_review_gallery": relative(GALLERY_FILE),
        "visual_review_gallery_sha256": sha256(GALLERY_FILE),
        "figure_sha256": {
            row["path"]: row["sha256"]
            for row in records
        },
        "table_sha256": current["tables"],
        "visual_review_completed": False,
        "source_files_unchanged": True,
        "model_training_performed": False,
        "feature_extraction_performed": False,
        "new_hypothesis_tests_performed": False,
        "discrepancies": 0,
        "limitations": [
            "Independent artist-level numerical audits "
            "cover the 121 designated heatmap figures.",
            "The remaining figures retain their original "
            "stage-specific numerical validations and "
            "pixel-level reproducibility checks.",
            "Pixel reproducibility does not establish "
            "that every figure is visually clear or "
            "scientifically well communicated.",
            "Human visual inspection remains required.",
            "Earlier historical source-preservation "
            "limitations remain applicable.",
        ],
    }

    write_json(
        REPORT,
        report,
    )


# 14. Human visual review is confirmed separately

def confirm_visual_review():

    require(
        REPORT.is_file(),
        "Final automated verification report is missing."
    )

    report = read_json(REPORT)

    require(
        report["status"] in [
            "PASSED_PENDING_VISUAL_REVIEW",
            "PASSED",
        ],
        "Automated verification has not passed."
    )

    current = collect_inventory()

    expected_figures = {
        figure["path"]: figure["sha256"]
        for figure in current["figures"]
    }

    require(
        expected_figures == report["figure_sha256"]
        and current["tables"] == report["table_sha256"],
        "Final analytical output inventory has changed."
    )

    for filename, checksum in report["figure_sha256"].items():

        verify_checksum(
            filename,
            checksum,
        )

    for filename, checksum in report["table_sha256"].items():

        verify_checksum(
            filename,
            checksum,
        )

    for filename, checksum in report[
        "protected_source_sha256"
    ].items():

        verify_checksum(
            filename,
            checksum,
        )

    for key in [
        "figure_inventory",
        "figure_captions",
        "visual_review_gallery",
    ]:

        verify_checksum(
            report[key],
            report[f"{key}_sha256"],
        )

    require(
        not list(FIGURES.rglob("*.pdf")),
        "Unexpected PDF exports remain."
    )

    # This command records the user's explicit visual review.

    report["visual_review_completed"] = True

    report["visual_review_confirmation"] = (
        "User-confirmed visual inspection"
    )

    report["activities"]["7.8.2"] = "PASSED"

    report["status"] = "PASSED"

    write_json(
        REPORT,
        report,
    )

    print("7.8.2 - Verify figure accuracy: PASSED")
    print("All four Task 7.8 activities: PASSED")
    print("Implementation activities completed: 30/30")
    print("Implementation completion: 100%")
    print("Discrepancies: 0")
    print("\nTASK 7.8: PASSED")


# 15. Final execution and rollback protection

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--confirm-visual-review",
        action="store_true",
        help="Record completed manual visual inspection.",
    )

    args = parser.parse_args()

    if args.confirm_visual_review:

        confirm_visual_review()

        return

    print("TASK 7.8 - FIGURE GENERATION AND VALIDATION")
    print("=" * 70)

    require(
        list(FIGURE_FORMATS) == ["png"],
        "Previous generators must be configured "
        "for PNG-only export."
    )

    previous = collect_inventory(
        require_complete=False
    )

    references = build_plot_references()

    # 15.1 Existing outputs are protected before regeneration

    workspace = Path(
        tempfile.mkdtemp(
            prefix="task7_verification_",
            dir=TASK7.parent,
        )
    )

    original_backup = workspace / "original"

    create_backup(original_backup)

    print("Temporary backup:", workspace)

    if previous is not None:

        print(
            "Existing PNG reference figures:",
            len(previous["figures"]),
        )

        print(
            "Existing analytical reference tables:",
            len(previous["tables"]),
        )

    try:

        # 15.2 The complete pipeline is regenerated

        audited = run_pipeline(references)

        current = collect_inventory()

        verify_protected_sources(
            previous,
            current,
        )

        require(
            not current["pdf_files"],
            "Generated reports contain non-PNG figure exports."
        )

        print("\n7.8.1 - Consolidate figure generation: PASSED")

        print(
            "7.8.2 - Automated numerical plot checks: PASSED"
        )

        # 15.3 Reproducibility is evaluated

        if previous is not None:

            reproducibility = verify_reproducibility(
                previous,
                current,
                original_backup,
            )

            comparison_reference = (
                "existing_verified_task7_outputs"
            )

        else:

            # A fresh execution requires a second reference run.

            first_pass = current

            first_backup = workspace / "first_pass"

            create_backup(first_backup)

            audited = run_pipeline(references)

            current = collect_inventory()

            verify_protected_sources(
                first_pass,
                current,
            )

            reproducibility = verify_reproducibility(
                first_pass,
                current,
                first_backup,
            )

            comparison_reference = (
                "independent_first_generation"
            )

        # 15.4 Redundant PDF figures are safely removed

        removed_pdfs = remove_legacy_pdfs(
            previous,
            current,
        )

        # 15.5 Final PNG outputs and documentation are consolidated

        records = finalize_inventory(current)

        verify_protected_sources(
            previous,
            current,
        )

        write_final_report(
            current,
            records,
            audited,
            reproducibility,
            removed_pdfs,
            comparison_reference,
        )

    except BaseException:

        print("\nTask 7.8 verification failed.")

        print("Restoring original Task 7 outputs.")

        restore_backup(
            original_backup
        )

        print(
            "Original outputs restored. "
            f"Backup retained at: {workspace}"
        )

        raise

    else:

        shutil.rmtree(workspace)

    # 15.6 The final automated verification summary is displayed

    print("\nFINAL VALIDATION SUMMARY")
    print("=" * 70)

    print("Analysis scripts executed: 7")
    print("Principal scientific figures: 39")
    print("Supplementary confusion matrices: 108")
    print("Total PNG figures: 147")
    print("Analytical tables: 25")
    print("Independent numerical heatmap audits:", len(audited))

    print(
        "Pixel-identical PNG figures:",
        reproducibility["pixel_identical_figures"],
    )

    print(
        "Numerically equivalent analytical tables:",
        reproducibility["numerically_equivalent_tables"],
    )

    print("Redundant PDF exports removed:", removed_pdfs)
    print("PDF exports remaining: 0")
    print("Source files unchanged: Yes")
    print("Temporary backup removed: Yes")
    print("Model training performed: No")
    print("Feature extraction performed: No")
    print("New hypothesis tests performed: No")
    print("Numerical discrepancies: 0")

    print("\nGENERATED DOCUMENTATION")
    print(relative(INVENTORY_FILE))
    print(relative(CAPTIONS_FILE))
    print(relative(GALLERY_FILE))
    print(relative(REPORT))

    print("\nTASK 7.8 AUTOMATED VALIDATION: PASSED")
    print("Final human visual inspection: PENDING")


if __name__ == "__main__":
    main()