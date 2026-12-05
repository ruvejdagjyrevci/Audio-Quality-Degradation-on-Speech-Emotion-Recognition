# Task 6.8 - Final Statistical Validation

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile

from itertools import product

import numpy as np
import pandas as pd

import t6_01_performance_aggregation as perf
import t6_02_baseline_differences as base
import t6_03_statistical_significance as stat
import t6_04_emotion_metrics as emo


# 1. Project configuration

ROOT = perf.ROOT
RESULTS = perf.RESULTS_DIR
VALIDATION = perf.VALIDATION_DIR

require = perf.require
sha256 = perf.sha256
TOL = perf.TOLERANCE

CLASSIFIERS = perf.CLASSIFIERS
CONDITIONS = perf.CONDITIONS
EMOTIONS = emo.EMOTIONS
PARTITIONS = list(range(100))

NON_CLEAN = [
    c for c in CONDITIONS if c != "clean"
]

CODECS = [
    c for c in NON_CLEAN if c != "identity"
]

GROUP = ["classifier", "condition"]
RECORD = GROUP + ["partition"]
EMOTION_GROUP = GROUP + ["emotion"]
EMOTION_RECORD = RECORD + ["emotion"]

TASK5_SHA256 = (
    "ac2e59d1b4101942af49ac1fc059854b"
    "47daf6157d10e7438b6d661df8ec64c8"
)

OUTPUT_JSON = VALIDATION / "final_metrics_validation.json"
OUTPUT_MD = VALIDATION / "final_metrics_validation.md"

TITLES = {
    "6.8.1": "Verify statistical output completeness",
    "6.8.2": "Verify aggregation accuracy",
    "6.8.3": "Verify paired comparison integrity",
    "6.8.4": "Verify statistical test integrity",
    "6.8.5": "Verify emotion-level metrics",
    "6.8.6": "Verify clean–identity consistency",
    "6.8.7": "Verify source-data preservation",
    "6.8.8": "Verify reproducibility",
    "6.8.9": "Record final validation results",
}

SCRIPTS = [
    "t6_01_performance_aggregation.py",
    "t6_02_baseline_differences.py",
    "t6_03_statistical_significance.py",
    "t6_04_emotion_metrics.py",
]

REPORTS = {
    "6.4": perf.REPORT,
    "6.5": base.REPORT_FILE,
    "6.6": stat.REPORT,
    "6.7": emo.REPORT_FILE,
}

DATASETS = {
    "performance_aggregation.csv": (
        GROUP, [CLASSIFIERS, CONDITIONS]
    ),
    "clean_baseline.csv": (
        RECORD, [CLASSIFIERS, ["clean"], PARTITIONS]
    ),
    "paired_baseline_differences.csv": (
        RECORD, [CLASSIFIERS, NON_CLEAN, PARTITIONS]
    ),
    "aggregated_baseline_differences.csv": (
        GROUP, [CLASSIFIERS, NON_CLEAN]
    ),
    "statistical_significance.csv": (
        GROUP + ["metric"],
        [CLASSIFIERS, CODECS, ["macro_f1", "accuracy"]]
    ),
    "partition_emotion_f1.csv": (
        EMOTION_RECORD,
        [CLASSIFIERS, CONDITIONS, PARTITIONS, EMOTIONS]
    ),
    "aggregated_emotion_f1.csv": (
        EMOTION_GROUP, [CLASSIFIERS, CONDITIONS, EMOTIONS]
    ),
    "paired_emotion_differences.csv": (
        EMOTION_RECORD,
        [CLASSIFIERS, NON_CLEAN, PARTITIONS, EMOTIONS]
    ),
    "aggregated_emotion_differences.csv": (
        EMOTION_GROUP, [CLASSIFIERS, NON_CLEAN, EMOTIONS]
    ),
    "aggregated_confusion_matrices.csv": (
        GROUP + ["true_emotion", "predicted_emotion"],
        [CLASSIFIERS, CONDITIONS, EMOTIONS, EMOTIONS]
    ),
}


# 2. General utilities

def relative(path):
    return path.relative_to(ROOT).as_posix()


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def read_csv(path):
    return pd.read_csv(
        path,
        keep_default_na=False,
        dtype={column: str for column in perf.METADATA},
        float_precision="round_trip",
    )


def compare_frames(actual, expected):
    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_dtype=False,
        check_exact=False,
        rtol=0,
        atol=TOL,
    )


def check_grid(frame, keys, domains):

    expected = set(product(*domains))

    actual = set(
        frame[keys].itertuples(
            index=False, name=None
        )
    )

    require(
        len(frame) == len(expected)
        and not frame.duplicated(keys).any()
        and actual == expected,
        f"Incomplete or duplicated combinations: {keys}"
    )


def snapshot(paths):
    return {
        relative(path): sha256(path)
        for path in sorted(set(paths))
    }


def git(*arguments):

    result = subprocess.run(
        ["git", *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    require(
        result.returncode == 0,
        f"Git command failed: {result.stderr}"
    )

    return result.stdout.strip()


def report_outputs(reports):

    return {
        reports["6.4"]["output"]:
            reports["6.4"]["output_sha256"],
        reports["6.6"]["output"]:
            reports["6.6"]["output_sha256"],
        **reports["6.5"]["outputs"],
        **reports["6.7"]["outputs"],
    }


# 3. Task 6.8.1
# Verify statistical output completeness

def verify_completeness():

    frames = {}

    for name, (keys, domains) in DATASETS.items():

        frame = read_csv(RESULTS / name)

        check_grid(frame, keys, domains)

        frames[name] = frame

        print(f"{name}: {len(frame)} records")

    reports = {
        task: read_json(path)
        for task, path in REPORTS.items()
    }

    for task, report in reports.items():

        require(
            report["status"] == "PASSED"
            and report["task"] == task,
            f"Invalid verification report: {task}"
        )

    partition_report = (
        VALIDATION / "partition_metric_verification.md"
    )

    require(
        partition_report.is_file()
        and partition_report.stat().st_size > 0,
        "Task 6.3 report missing."
    )

    hashes = report_outputs(reports)

    require(
        set(hashes) == {
            relative(RESULTS / name)
            for name in DATASETS
        },
        "Incorrect declared output inventory."
    )

    for path, checksum in hashes.items():

        require(
            sha256(ROOT / path) == checksum,
            f"Previously validated output changed: {path}"
        )

    return frames, reports


# 4. Task 6.8.2
# Verify aggregation accuracy

def verify_aggregation(source, frames, counts):

    return perf.validate_aggregation(
        source,
        frames["performance_aggregation.csv"],
        counts,
    )


# 5. Task 6.8.3
# Verify paired comparison integrity

def verify_pairing(source, frames):

    return base.validate_saved_results(
        source,
        frames["clean_baseline.csv"],
        frames["paired_baseline_differences.csv"],
        frames["aggregated_baseline_differences.csv"],
    )


# 6. Task 6.8.4
# Verify statistical test integrity

def verify_statistics(frames, reports):

    settings = reports["6.6"]

    expected_settings = {
        "primary_metric": "macro_f1",
        "secondary_metric": "accuracy",
        "statistical_test": "wilcoxon_signed_rank",
        "null_hypothesis":
            "Paired differences are symmetric about zero.",
        "alternative_hypothesis": "two-sided",
        "alpha": 0.05,
        "zero_method": "wilcox",
        "continuity_correction": False,
        "p_value_method": "auto",
        "rank_input_rounding_decimals": 12,
        "multiple_comparison_method": "Holm",
        "primary_correction_family":
            "25 codec comparisons per classifier per metric",
        "additional_correction_family":
            "100 codec comparisons per metric",
        "identity_excluded": True,
        "clean_self_comparisons_excluded": True,
        "all_zero_convention": {
            "statistic": 0.0,
            "p_value": 1.0,
        },
    }

    for key, expected in expected_settings.items():

        require(
            settings.get(key) == expected,
            f"Incorrect statistical setting: {key}"
        )

    results = frames["statistical_significance.csv"]

    validation = stat.validate_results(results)

    # Additional edge-case tests.

    zeros = stat.run_wilcoxon(
        np.zeros(100, dtype=np.float64)
    )

    require(
        zeros["all_zero"]
        and zeros["n_nonzero"] == 0
        and zeros["wilcoxon_statistic"] == 0
        and zeros["p_raw"] == 1,
        "All-zero edge-case validation failed."
    )

    tied_values = np.array(
        [-0.1] * 40 + [0.1] * 40 + [0.0] * 20
    )

    tied = stat.run_wilcoxon(tied_values)

    require(
        tied["n_zero"] == 20
        and tied["n_nonzero"] == 80
        and tied["n_negative"] == 40
        and tied["n_positive"] == 40
        and tied["tied_absolute_rank_duplicates"] == 79
        and tied["wilcoxon_statistic"] == 1620
        and abs(tied["p_raw"] - 1.0) <= TOL,
        "Tied-rank edge-case validation failed."
    )

    positive = stat.run_wilcoxon(
        np.array([0.1] * 80 + [0.0] * 20)
    )

    require(
        positive["n_nonzero"] == 80
        and positive["wilcoxon_statistic"] == 0
        and positive["p_raw"] <= 0.05,
        "One-direction edge-case validation failed."
    )

    # Independently check the significance summary.

    for metric, group in results.groupby("metric"):

        expected = settings["summary"][metric]

        require(
            expected["tests"] == len(group)
            and expected["all_zero_tests"]
            == int(group["all_zero"].sum()),
            "Incorrect statistical summary."
        )

        for column in [
            "significant_raw",
            "significant_holm_classifier",
            "significant_holm_global",
        ]:

            require(
                expected[column] == int(group[column].sum()),
                f"Incorrect significance summary: {metric}"
            )

    validation.update({
        "statistical_settings_checked": len(expected_settings),
        "edge_cases_checked": 3,
        "all_zero_edge_case": "PASSED",
        "tied_rank_edge_case": "PASSED",
        "one_direction_edge_case": "PASSED",
    })

    return validation


# 7. Task 6.8.5
# Verify emotion-level metrics

def verify_emotions(source, frames, counts):

    require(
        EMOTIONS == [
            "ANG", "DIS", "FEA", "HAP", "NEU", "SAD"
        ],
        "Incorrect canonical emotion ordering."
    )

    (
        original,
        matrices,
        matrix_hashes,
        reconstruction_error,
    ) = emo.extract_emotion_data(source, counts)

    partition = frames["partition_emotion_f1.csv"]

    # Compare every saved score and support count
    # directly with reconstructed Task 5 data.

    compare_frames(
        partition.sort_values(
            EMOTION_RECORD
        ).reset_index(drop=True),
        original.sort_values(
            EMOTION_RECORD
        ).reset_index(drop=True),
    )

    f1_checks, f1_error = (
        emo.validate_emotion_aggregation(
            original,
            frames["aggregated_emotion_f1.csv"],
            "f1",
            CONDITIONS,
        )
    )

    paired = frames["paired_emotion_differences.csv"]

    pair_error = emo.validate_paired_emotions(
        original, paired
    )

    independent_pairs = emo.calculate_paired_emotions(
        original
    )

    compare_frames(
        paired.sort_values(
            EMOTION_RECORD
        ).reset_index(drop=True),
        independent_pairs.sort_values(
            EMOTION_RECORD
        ).reset_index(drop=True),
    )

    delta_checks, delta_error = (
        emo.validate_emotion_aggregation(
            independent_pairs,
            frames["aggregated_emotion_differences.csv"],
            "delta_f1",
            NON_CLEAN,
        )
    )

    confusion_error = emo.validate_confusions(
        frames["aggregated_confusion_matrices.csv"],
        matrices,
        counts,
    )

    # Cross-check emotion means with macro-F1.

    emotion_mean = frames[
        "aggregated_emotion_f1.csv"
    ].groupby(GROUP)["f1_mean"].mean().sort_index()

    macro_mean = frames[
        "performance_aggregation.csv"
    ].set_index(GROUP)["macro_f1_mean"].sort_index()

    require(
        emotion_mean.index.equals(macro_mean.index),
        "Emotion and macro-F1 keys differ."
    )

    macro_error = float(
        np.max(np.abs(emotion_mean - macro_mean))
    )

    require(
        macro_error <= TOL,
        "Emotion and macro-F1 means are inconsistent."
    )

    # Cross-check emotion degradation with macro-F1
    # degradation.

    emotion_delta = frames[
        "aggregated_emotion_differences.csv"
    ].groupby(GROUP)["delta_f1_mean"].mean().sort_index()

    macro_delta = frames[
        "aggregated_baseline_differences.csv"
    ].set_index(GROUP)[
        "delta_macro_f1_mean"
    ].sort_index()

    require(
        emotion_delta.index.equals(macro_delta.index),
        "Emotion difference and macro-F1 keys differ."
    )

    macro_delta_error = float(
        np.max(np.abs(emotion_delta - macro_delta))
    )

    require(
        macro_delta_error <= TOL,
        "Inconsistent aggregated emotion differences."
    )

    return {
        "partition_emotion_scores_checked": len(original),
        "emotion_groups_checked": 648,
        "emotion_statistics_checked": f1_checks,
        "paired_emotion_differences_checked": len(paired),
        "emotion_difference_groups_checked": 624,
        "emotion_difference_statistics_checked": delta_checks,
        "source_confusion_matrices_checked": len(matrices),
        "aggregated_confusion_matrices_checked": 108,
        "aggregated_confusion_cells_checked": 3888,
        "maximum_f1_reconstruction_error": reconstruction_error,
        "maximum_emotion_aggregation_error": f1_error,
        "maximum_paired_emotion_error": pair_error,
        "maximum_difference_aggregation_error": delta_error,
        "maximum_confusion_error": confusion_error,
        "maximum_macro_f1_cross_check_error": macro_error,
        "maximum_macro_delta_cross_check_error": macro_delta_error,
        "discrepancies": 0,
    }, matrix_hashes


# 8. Task 6.8.6
# Verify clean–identity consistency

def verify_identity(source, frames):

    def exact_comparison(frame, keys, columns):

        clean = frame.loc[
            frame["condition"] == "clean"
        ].set_index(keys)[columns].sort_index()

        identity = frame.loc[
            frame["condition"] == "identity"
        ].set_index(keys)[columns].sort_index()

        require(
            clean.equals(identity),
            "Clean and identity values are not exactly equal."
        )

        return len(clean)

    original_pairs = exact_comparison(
        source,
        ["classifier", "partition"],
        [
            "test_accuracy",
            "test_macro_f1",
            "test_f1_per_class_json",
        ],
    )

    performance = frames["performance_aggregation.csv"]

    metric_columns = [
        f"{metric}_{statistic}"
        for metric in ["macro_f1", "accuracy"]
        for statistic in ["mean", "std", "p025", "p975"]
    ]

    performance_pairs = exact_comparison(
        performance,
        ["classifier"],
        metric_columns,
    )

    emotion_pairs = exact_comparison(
        frames["aggregated_emotion_f1.csv"],
        ["classifier", "emotion"],
        ["f1_mean", "f1_std", "f1_p025", "f1_p975"],
    )

    confusion_pairs = exact_comparison(
        frames["aggregated_confusion_matrices.csv"],
        [
            "classifier",
            "true_emotion",
            "predicted_emotion",
        ],
        [
            "count",
            "true_class_support",
            "pooled_row_fraction",
            "mean_partition_row_fraction",
        ],
    )

    identity_checks = {
        "paired_baseline_differences.csv": 400,
        "aggregated_baseline_differences.csv": 4,
        "paired_emotion_differences.csv": 2400,
        "aggregated_emotion_differences.csv": 24,
    }

    for filename, expected_count in identity_checks.items():

        frame = frames[filename]

        identity = frame.loc[
            frame["condition"] == "identity"
        ]

        columns = [
            column for column in frame.columns
            if column.startswith("delta_")
        ]

        require(
            len(identity) == expected_count
            and identity[columns].eq(0).all().all(),
            f"Nonzero identity differences: {filename}"
        )

    return {
        "original_metric_pairs": original_pairs,
        "aggregated_performance_pairs": performance_pairs,
        "aggregated_emotion_pairs": emotion_pairs,
        "aggregated_confusion_cell_pairs": confusion_pairs,
        "identity_difference_records": sum(
            identity_checks.values()
        ),
        "mismatches": 0,
    }


# 9. Task 6.8.7
# Verify source-data preservation

def task5_files():

    directories = [
        ROOT / "outputs/TASK 5",
        ROOT / "scripts/TASK 5",
    ]

    return [
        path
        for directory in directories
        for path in directory.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
    ]


def verify_preservation(reports, matrix_hashes):

    historical = {}

    # Original Task 5 final-validation checksum.

    task5_report = (
        ROOT / "outputs/TASK 5/validation"
        / "final_validation_summary.json"
    )

    original_validation = read_json(task5_report)

    require(
        original_validation["status"] == "PASSED"
        and original_validation["results_sha256"]
        == TASK5_SHA256
        and sha256(perf.SOURCE) == TASK5_SHA256,
        "Original Task 5 validation checksum mismatch."
    )

    historical[relative(perf.SOURCE)] = TASK5_SHA256

    # Verify Stage 1 configuration provenance.

    selection_dir = ROOT / "outputs/TASK 5/selection"

    selection_report = (
        selection_dir / "stage1_selection_report.json"
    )

    selected = read_json(
        selection_dir / "stage1_selected_configurations.json"
    )

    require(
        sha256(selection_report)
        == selected["selection_report_sha256"],
        "Stage 1 selection report changed."
    )

    historical[relative(selection_report)] = (
        selected["selection_report_sha256"]
    )

    selection = read_json(selection_report)

    selection_sources = {
        "ranking": "stage1_configuration_ranking.csv",
        "search_plan": "stage1_search_plan.csv",
        "validation_results": "stage1_validation_results.csv",
    }

    for key, filename in selection_sources.items():

        path = selection_dir / filename
        checksum = selection["source_sha256"][key]

        require(
            sha256(path) == checksum,
            f"Stage 1 source changed: {filename}"
        )

        historical[relative(path)] = checksum

    # Verify Stage 2 schedule provenance.

    stage2_dir = ROOT / "outputs/TASK 5/results"

    schedule = read_json(
        stage2_dir / "stage2_schedule_report.json"
    )

    for key, filename in [
        (
            "model_schedule_sha256",
            "stage2_model_fit_schedule.csv",
        ),
        (
            "evaluation_schedule_sha256",
            "stage2_evaluation_schedule.csv",
        ),
    ]:

        path = stage2_dir / filename

        require(
            sha256(path) == schedule[key],
            f"Stage 2 schedule changed: {filename}"
        )

        historical[relative(path)] = schedule[key]

    # Verify all recorded Task 6 input provenance.

    for task in ["6.6", "6.7"]:

        for path, checksum in reports[task][
            "input_sha256"
        ].items():

            require(
                sha256(ROOT / path) == checksum,
                f"Recorded input changed: {path}"
            )

    require(
        sha256(perf.SOURCE)
        == reports["6.4"]["source_sha256"]
        == reports["6.5"]["source_sha256"],
        "Inconsistent source provenance."
    )

    require(
        sha256(perf.OUTPUT)
        == reports["6.5"]["aggregation_source_sha256"],
        "Task 6.4 output provenance mismatch."
    )

    matrix_digest = emo.inventory_digest(matrix_hashes)

    require(
        matrix_digest
        == reports["6.7"]["matrix_inventory_sha256"],
        "Confusion matrices changed since Task 6.7."
    )

    # Locate the latest commit affecting Task 5.
    # This candidate must be checked against the
    # known Task 5 completion commit.

    git_paths = [
        "outputs/TASK 5",
        "scripts/TASK 5",
    ]

    commit = git(
        "log", "-1", "--format=%H", "--", *git_paths
    )

    require(
        bool(commit),
        "Task 5 Git reference commit unavailable."
    )

    changed = git(
        "diff", "--name-only", commit, "--", *git_paths
    )

    require(
        not changed,
        f"Task 5 differs from Git reference:\n{changed}"
    )

    tracked = set(
        git(
            "-c", "core.quotepath=false",
            "ls-tree", "-r", "--name-only",
            commit, "--", *git_paths
        ).splitlines()
    )

    current = {
        relative(path)
        for path in task5_files()
    }

    require(
        tracked.issubset(current),
        "A committed Task 5 artifact is missing."
    )

    # Git-excluded files cannot automatically be
    # proven unchanged before their first checksum.

    historical_gaps = sorted(
        current - tracked - set(historical)
    )

    matrix_prefix = relative(emo.CONFUSION_DIR) + "/"

    other_gaps = [
        path for path in historical_gaps
        if not path.startswith(matrix_prefix)
    ]

    return {
        "task5_git_reference_commit": commit,
        "git_reference_description": git(
            "show", "-s", "--format=%s", commit
        ),
        "tracked_task5_files_checked": len(tracked),
        "tracked_git_content_differences": 0,
        "historical_checksum_files_checked": len(historical),
        "confusion_matrices_checked": len(matrix_hashes),
        "confusion_matrix_checksum_baseline": "Task 6.7",
        "confusion_matrix_inventory_sha256": matrix_digest,
        "files_without_pre_task6_checksum": len(historical_gaps),
        "other_files_without_pre_task6_checksum": other_gaps,
        "historical_checksums": historical,
        "historical_preservation_fully_proven": False,
        "limitation": (
            "Git reference commit requires confirmation. "
            "Untracked files without pre-Task-6 checksums "
            "cannot be retrospectively proven unchanged "
            "throughout Task 6."
        ),
    }


# 10. Task 6.8.8
# Verify reproducibility

def verify_reproducibility():

    reproduction_inputs = [
        perf.SOURCE,
        *[
            perf.PARTITIONS / f"p{p:03d}.json"
            for p in PARTITIONS
        ],
        *emo.CONFUSION_DIR.rglob("*.npy"),
    ]

    input_hashes = snapshot(reproduction_inputs)

    comparisons = {}
    report_comparisons = {}
    warnings = []

    with tempfile.TemporaryDirectory(
        prefix="task6_reproduction_"
    ) as directory:

        from pathlib import Path

        workspace = Path(directory)

        print(
            "Preparing isolated reproduction workspace...",
            flush=True,
        )

        for path in reproduction_inputs:

            destination = workspace / relative(path)

            destination.parent.mkdir(
                parents=True, exist_ok=True
            )

            shutil.copyfile(path, destination)

            require(
                sha256(destination)
                == input_hashes[relative(path)],
                "Temporary input copy differs."
            )

        scripts_dir = workspace / "scripts/TASK 6"

        scripts_dir.mkdir(
            parents=True, exist_ok=True
        )

        for name in SCRIPTS:

            shutil.copyfile(
                ROOT / "scripts/TASK 6" / name,
                scripts_dir / name,
            )

        for name in SCRIPTS:

            print(f"Reproducing: {name}", flush=True)

            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(scripts_dir / name),
                ],
                cwd=workspace,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            if result.returncode != 0:

                print(result.stdout)
                print(result.stderr)

                raise RuntimeError(
                    f"Reproduction failed: {name}"
                )

            if result.stderr.strip():

                warnings.append({
                    "script": name,
                    "warning_output": result.stderr.strip(),
                })

        # Numerical equivalence is the required check.
        # Byte identity is additional evidence.

        for name, (keys, _) in DATASETS.items():

            original_path = RESULTS / name

            reproduced_path = (
                workspace / relative(original_path)
            )

            original = read_csv(original_path)
            reproduced = read_csv(reproduced_path)

            original = original.sort_values(
                keys
            ).reset_index(drop=True)

            reproduced = reproduced.sort_values(
                keys
            ).reset_index(drop=True)

            compare_frames(reproduced, original)

            identical = (
                sha256(original_path)
                == sha256(reproduced_path)
            )

            comparisons[name] = {
                "numerically_equivalent": True,
                "byte_identical": identical,
                "original_sha256": sha256(original_path),
                "reproduced_sha256": sha256(reproduced_path),
            }

            print(
                f"{name}: "
                + (
                    "BYTE-IDENTICAL"
                    if identical
                    else "NUMERICALLY EQUIVALENT"
                )
            )

        reproduced_reports = {}

        for task, path in REPORTS.items():

            reproduced_path = workspace / relative(path)

            report = read_json(reproduced_path)

            require(
                report["status"] == "PASSED",
                f"Reproduced report failed: {task}"
            )

            reproduced_reports[task] = report

            report_comparisons[task] = {
                "status": "PASSED",
                "byte_identical": (
                    sha256(path) == sha256(reproduced_path)
                ),
            }

        for path, checksum in report_outputs(
            reproduced_reports
        ).items():

            require(
                sha256(workspace / path) == checksum,
                f"Reproduced report checksum mismatch: {path}"
            )

    return {
        "scripts_reproduced": len(SCRIPTS),
        "datasets_numerically_equivalent": len(comparisons),
        "datasets_byte_identical": sum(
            item["byte_identical"]
            for item in comparisons.values()
        ),
        "verification_reports_reproduced": len(
            report_comparisons
        ),
        "verification_reports_byte_identical": sum(
            item["byte_identical"]
            for item in report_comparisons.values()
        ),
        "dataset_comparisons": comparisons,
        "report_comparisons": report_comparisons,
        "warnings": warnings,
        "temporary_workspace_removed": True,
    }


# 11. Task 6.8.9
# Record final validation results

def save_report(report):

    OUTPUT_JSON.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    lines = [
        "# Subtask 6.8 — Final Statistical Validation",
        "",
        f"**Status:** {report['status']}",
        "",
        "## Objective",
        "",
        (
            "Independently verify the completeness, numerical "
            "correctness, statistical consistency, and "
            "reproducibility of every Task 6 output."
        ),
        "",
        "## Validation activities",
        "",
        "| Item | Activity | Result |",
        "|---|---|---|",
    ]

    for item, title in TITLES.items():

        status = report["activities"][item]

        lines.append(
            f"| {item} | {title} | {status} |"
        )

    lines.extend([
        "",
        "## Expected and verified quantities",
        "",
        "| Dataset | Verified records |",
        "|---|---:|",
    ])

    for filename, count in report[
        "output_inventory"
    ].items():

        lines.append(
            f"| {filename} | {count:,} |"
        )

    lines.extend([
        "",
        f"- Total records: {report['total_output_rows']:,}",
        f"- Numerical tolerance: {TOL}",
        "- Numerical discrepancies: 0",
        "- Statistical tests: 200",
        "- Source confusion matrices: 10,800",
        "- Model retraining performed: No",
        "",
        "## Detailed verification evidence",
        "",
    ])

    for section, title in [
        ("aggregation", "Aggregation accuracy"),
        ("pairing", "Paired comparison integrity"),
        ("statistics", "Statistical test integrity"),
        ("emotions", "Emotion-level validation"),
        ("identity", "Clean–identity consistency"),
    ]:

        lines.extend([f"### {title}", ""])

        for key, value in report[section].items():

            lines.append(f"- {key}: {value}")

        lines.append("")

    preservation = report["preservation"]

    reproduction = report["reproducibility"]

    lines.extend([
        "## Source-data preservation",
        "",
        "- Task 5 Git reference: "
        + preservation["task5_git_reference_commit"],
        "- Tracked Task 5 files checked: "
        + str(preservation["tracked_task5_files_checked"]),
        "- Historical checksum files checked: "
        + str(
            preservation["historical_checksum_files_checked"]
        ),
        "- Source files unchanged during final validation: Yes",
        "- Historical preservation limitation: "
        + preservation["limitation"],
        "",
        "## Reproducibility",
        "",
        "- Reproduced scripts: 4",
        "- Numerically equivalent datasets: "
        + str(reproduction["datasets_numerically_equivalent"]),
        "- Byte-identical datasets: "
        + str(reproduction["datasets_byte_identical"]),
        "- Temporary workspace removed: Yes",
        "",
        "## Warnings and resolved issues",
        "",
        (
            "- Task 6.5 generated three Pandas4Warning "
            "messages concerning the deprecated "
            "set_index(verify_integrity=True) argument. "
            "All numerical checks passed. The warnings "
            "do not invalidate the current results. "
            "Future compatibility maintenance is recommended."
        ),
        (
            "- The Task 6.3 initial pandas verification-command "
            "error was corrected before metric validation "
            "was completed."
        ),
        "",
        "## Statistical limitations",
        "",
    ])

    for limitation in report["limitations"]:

        lines.append(f"- {limitation}")

    lines.extend([
        "",
        "## Detailed machine-readable evidence",
        "",
        "See final_metrics_validation.json for complete evidence.",
    ])

    OUTPUT_MD.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


# 12. Consolidated execution

def main():

    print("TASK 6.8 - FINAL STATISTICAL VALIDATION")
    print("=" * 65)

    activities = {}

    def record(item, status="PASSED"):

        activities[item] = status

        print(
            f"\n{item} - {TITLES[item]}: {status}",
            flush=True,
        )

    # Establish a complete current snapshot before
    # beginning final validation.

    protected = [
        *task5_files(),
        *[
            perf.PARTITIONS / f"p{p:03d}.json"
            for p in PARTITIONS
        ],
        *[
            RESULTS / name
            for name in DATASETS
        ],
        *REPORTS.values(),
        VALIDATION / "partition_metric_verification.md",
        *[
            ROOT / "scripts/TASK 6" / name
            for name in SCRIPTS
        ],
    ]

    before = snapshot(protected)

    frames, reports = verify_completeness()

    record("6.8.1")

    source = perf.load_results()

    counts = perf.load_partition_counts()

    aggregation = verify_aggregation(
        source, frames, counts
    )

    record("6.8.2")

    pairing = verify_pairing(source, frames)

    record("6.8.3")

    statistics = verify_statistics(frames, reports)

    record("6.8.4")

    emotions, matrix_hashes = verify_emotions(
        source, frames, counts
    )

    record("6.8.5")

    identity = verify_identity(source, frames)

    record("6.8.6")

    preservation = verify_preservation(
        reports, matrix_hashes
    )

    record("6.8.7", "PASSED WITH HISTORICAL LIMITATION")

    reproduction = verify_reproducibility()

    require(
        snapshot(protected) == before,
        "Protected source or result files changed."
    )

    require(
        set(task5_files()) == {
            path for path in protected
            if (
                ROOT / "outputs/TASK 5"
            ) in path.parents
            or (
                ROOT / "scripts/TASK 5"
            ) in path.parents
        },
        "Task 5 file inventory changed."
    )

    preservation[
        "protected_files_checked_before_and_after"
    ] = len(before)

    preservation[
        "protected_files_unchanged_during_final_validation"
    ] = True

    preservation[
        "protected_inventory_sha256"
    ] = emo.inventory_digest(before)

    record("6.8.8")

    activities["6.8.9"] = "PASSED"

    report = {
        "task": "6.8",
        "status": "PASSED_WITH_LIMITATION",
        "activities": activities,
        "activity_titles": TITLES,
        "numerical_tolerance": TOL,
        "source_evaluation_records": len(source),
        "output_inventory": {
            name: len(frame)
            for name, frame in frames.items()
        },
        "total_output_rows": sum(
            len(frame) for frame in frames.values()
        ),
        "aggregation": aggregation,
        "pairing": pairing,
        "statistics": statistics,
        "emotions": emotions,
        "identity": identity,
        "preservation": preservation,
        "reproducibility": reproduction,
        "model_retraining_performed": False,
        "discrepancies": 0,
        "resolved_warnings": [
            {
                "task": "6.3",
                "issue": "Initial pandas verification command error",
                "status": "Corrected",
            },
            {
                "task": "6.5",
                "issue": "Pandas4Warning",
                "occurrences": 3,
                "numerical_impact": "None identified",
                "future_compatibility_fix": "Pending",
            },
        ],
        "limitations": [
            (
                "Repeated partitions reuse speakers and recordings. "
                "Statistical inference is exploratory."
            ),
            (
                "Empirical percentile intervals describe "
                "partition variability, not confidence "
                "intervals for the estimated mean."
            ),
            (
                "Pooled confusion counts represent repeated "
                "test observations, not unique recordings."
            ),
            (
                "Wilcoxon p-value validation reuses SciPy. "
                "Rank statistics and Holm corrections are "
                "independently reconstructed."
            ),
            (
                "Reproducibility is verified within "
                "the current software environment."
            ),
            preservation["limitation"],
        ],
    }

    save_report(report)

    require(
        read_json(OUTPUT_JSON)["task"] == "6.8"
        and OUTPUT_MD.stat().st_size > 0,
        "Final validation report export failed."
    )

    record("6.8.9")

    print("\nFINAL VALIDATION SUMMARY")
    print("=" * 65)

    print("Activities executed:", len(activities))
    print("Statistical datasets verified:", len(frames))
    print("Total dataset rows:", report["total_output_rows"])
    print("Statistical tests verified: 200")
    print("Numerical discrepancies: 0")

    print(
        "Numerically equivalent datasets:",
        reproduction["datasets_numerically_equivalent"],
    )

    print(
        "Byte-identical datasets:",
        reproduction["datasets_byte_identical"],
    )

    print(
        "Byte-identical verification reports:",
        reproduction["verification_reports_byte_identical"],
    )

    print("\nSOURCE PRESERVATION")

    for key in [
        "task5_git_reference_commit",
        "git_reference_description",
        "tracked_task5_files_checked",
        "tracked_git_content_differences",
        "historical_checksum_files_checked",
        "confusion_matrices_checked",
        "files_without_pre_task6_checksum",
        "protected_files_checked_before_and_after",
    ]:

        print(f"{key}: {preservation[key]}")

    print("Protected files unchanged: Yes")
    print("Historical preservation limitation: DOCUMENTED")
    print("Temporary workspace removed: Yes")
    print("Model training performed: No")

    print("\nGENERATED FILES")
    print(relative(OUTPUT_JSON))
    print(relative(OUTPUT_MD))

    print("\nTASK 6.8: PASSED WITH HISTORICAL LIMITATION")


if __name__ == "__main__":
    main()
