# Task 6.5 - Consolidated Clean Baseline Differences

import json
import math
import statistics

from itertools import product

import numpy as np
import pandas as pd

from t6_01_performance_aggregation import (
    ROOT,
    SOURCE,
    RESULTS_DIR,
    VALIDATION_DIR,
    CLASSIFIERS,
    CONDITIONS,
    METADATA,
    TOLERANCE,
    require,
    sha256,
    load_results,
    summarize,
    independent_percentile,
)


# 1. Input and output paths

AGGREGATION_FILE = (
    RESULTS_DIR / "performance_aggregation.csv"
)

AGGREGATION_REPORT = (
    VALIDATION_DIR / "performance_aggregation_verification.json"
)

BASELINE_FILE = RESULTS_DIR / "clean_baseline.csv"

PAIRED_FILE = RESULTS_DIR / "paired_baseline_differences.csv"

AGGREGATED_FILE = (
    RESULTS_DIR / "aggregated_baseline_differences.csv"
)

REPORT_FILE = (
    VALIDATION_DIR / "baseline_differences_verification.json"
)

PAIR_KEYS = ["classifier", "partition"]

GROUP_KEYS = ["classifier", "condition"]

RECORD_KEYS = ["classifier", "condition", "partition"]

NON_CLEAN = [
    condition for condition in CONDITIONS
    if condition != "clean"
]

METRICS = {
    "macro_f1": "test_macro_f1",
    "accuracy": "test_accuracy",
}


# 2. Verify previously validated inputs

def verify_inputs():

    report = json.loads(
        AGGREGATION_REPORT.read_text(encoding="utf-8")
    )

    require(
        report["status"] == "PASSED",
        "Task 6.4 has not passed validation."
    )

    require(
        sha256(SOURCE) == report["source_sha256"],
        "Task 5 results differ from the validated source."
    )

    require(
        sha256(AGGREGATION_FILE) == report["output_sha256"],
        "Task 6.4 aggregated results have changed."
    )

    return report["source_sha256"]


# 3. Task 6.5.1 - Extract clean baseline

def extract_baseline(df):

    baseline = df.loc[
        df["condition"] == "clean"
    ].copy()

    require(
        len(baseline) == 400,
        "Expected 400 clean baseline records."
    )

    require(
        not baseline.duplicated(PAIR_KEYS).any(),
        "Duplicate clean baseline keys."
    )

    expected_keys = set(
        product(CLASSIFIERS, range(100))
    )

    actual_keys = set(
        baseline[PAIR_KEYS].itertuples(
            index=False, name=None
        )
    )

    require(
        actual_keys == expected_keys,
        "Incomplete clean baseline coverage."
    )

    return baseline.sort_values(
        PAIR_KEYS
    ).reset_index(drop=True)


# 4. Tasks 6.5.2-6.5.4 - Pair and calculate differences

def calculate_differences(df, baseline):

    non_clean = df.loc[
        df["condition"] != "clean"
    ].copy()

    clean_metrics = baseline[
        PAIR_KEYS + list(METRICS.values())
    ].rename(
        columns={
            column: f"{column}_clean"
            for column in METRICS.values()
        }
    )

    paired = non_clean.merge(
        clean_metrics,
        on=PAIR_KEYS,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    require(
        len(paired) == 10400,
        "Incorrect number of paired records."
    )

    require(
        paired["_merge"].eq("both").all(),
        "Unmatched clean baseline records."
    )

    paired = paired.drop(columns="_merge")

    expected_keys = set(
        product(CLASSIFIERS, NON_CLEAN, range(100))
    )

    actual_keys = set(
        paired[RECORD_KEYS].itertuples(
            index=False, name=None
        )
    )

    require(
        actual_keys == expected_keys
        and not paired.duplicated(RECORD_KEYS).any(),
        "Incorrect paired record coverage."
    )

    for prefix, column in METRICS.items():

        difference_column = f"delta_{prefix}"

        paired[difference_column] = (
            paired[column]
            - paired[f"{column}_clean"]
        )

        values = paired[difference_column].to_numpy(
            dtype=np.float64
        )

        require(
            np.isfinite(values).all()
            and ((values >= -1) & (values <= 1)).all(),
            f"Invalid differences: {prefix}"
        )

    columns = (
        RECORD_KEYS
        + METADATA
        + [
            "test_macro_f1_clean",
            "test_macro_f1",
            "delta_macro_f1",
            "test_accuracy_clean",
            "test_accuracy",
            "delta_accuracy",
        ]
    )

    return paired[columns].sort_values(
        RECORD_KEYS
    ).reset_index(drop=True)


# 5. Task 6.5.5 - Aggregate paired differences

def aggregate_differences(paired):

    records = []

    for (classifier, condition), group in paired.groupby(
        GROUP_KEYS, sort=True
    ):

        require(
            len(group) == 100
            and set(group["partition"]) == set(range(100)),
            f"Incomplete paired group: {classifier}, {condition}"
        )

        row = {
            "classifier": classifier,
            "condition": condition,
            "n_partitions": len(group),
        }

        for column in METADATA:

            require(
                group[column].nunique(dropna=False) == 1,
                f"Inconsistent metadata: {column}"
            )

            row[column] = group[column].iloc[0]

        for prefix in METRICS:

            name = f"delta_{prefix}"

            row.update(
                summarize(group[name], name)
            )

        records.append(row)

    aggregated = pd.DataFrame(records)

    require(
        len(aggregated) == 104,
        "Expected 104 aggregated comparison groups."
    )

    return aggregated


# 6. Task 6.5.6 - Verify identity control

def verify_identity(paired, aggregated):

    identity = paired.loc[
        paired["condition"] == "identity"
    ]

    identity_summary = aggregated.loc[
        aggregated["condition"] == "identity"
    ]

    require(
        len(identity) == 400,
        "Incorrect identity comparison count."
    )

    require(
        len(identity_summary) == 4,
        "Incorrect identity aggregation count."
    )

    require(
        identity[
            ["delta_macro_f1", "delta_accuracy"]
        ].eq(0).all().all(),
        "Nonzero identity differences detected."
    )

    delta_columns = [
        column for column in aggregated.columns
        if column.startswith("delta_")
    ]

    require(
        identity_summary[delta_columns].eq(0).all().all(),
        "Nonzero aggregated identity differences."
    )


# 7. Task 6.5.7 - Prepare temporary output files

def prepare_csv(df, destination):

    temporary = destination.with_suffix(".csv.tmp")

    df.to_csv(
        temporary,
        index=False,
        float_format="%.17g",
    )

    return temporary


def read_saved_csv(path):

    return pd.read_csv(
        path,
        keep_default_na=False,
        dtype={column: str for column in METADATA},
        float_precision="round_trip",
    )


# 8. Task 6.5.8 - Independently verify saved results

def validate_saved_results(
    df, baseline, paired, aggregated
):

    expected_baseline = extract_baseline(df)

    pd.testing.assert_frame_equal(
        baseline,
        expected_baseline,
        check_dtype=False,
        check_exact=False,
        rtol=0,
        atol=TOLERANCE,
    )

    source_lookup = df.set_index(
        RECORD_KEYS, verify_integrity=True
    )

    baseline_lookup = expected_baseline.set_index(
        PAIR_KEYS, verify_integrity=True
    )

    expected_keys = set(
        product(CLASSIFIERS, NON_CLEAN, range(100))
    )

    require(
        len(paired) == 10400
        and not paired.duplicated(RECORD_KEYS).any()
        and set(
            paired[RECORD_KEYS].itertuples(
                index=False, name=None
            )
        ) == expected_keys,
        "Saved paired records are incomplete."
    )

    max_pair_difference = 0.0
    pair_values_checked = 0

    # Independently reconstruct every paired difference.

    for row in paired.to_dict("records"):

        classifier = row["classifier"]
        condition = row["condition"]
        partition = row["partition"]

        source = source_lookup.loc[
            (classifier, condition, partition)
        ]

        clean = baseline_lookup.loc[
            (classifier, partition)
        ]

        for column in METADATA:

            require(
                row[column] == source[column],
                f"Saved paired metadata mismatch: {column}"
            )

        for prefix, column in METRICS.items():

            expected = float(source[column]) - float(
                clean[column]
            )

            actual = float(row[f"delta_{prefix}"])

            require(
                math.isfinite(actual),
                "Non-finite saved difference."
            )

            require(
                math.isclose(
                    float(row[column]),
                    float(source[column]),
                    rel_tol=0,
                    abs_tol=TOLERANCE,
                )
                and math.isclose(
                    float(row[f"{column}_clean"]),
                    float(clean[column]),
                    rel_tol=0,
                    abs_tol=TOLERANCE,
                ),
                "Saved source metric mismatch."
            )

            difference = abs(actual - expected)

            require(
                difference <= TOLERANCE,
                "Incorrect saved paired difference."
            )

            max_pair_difference = max(
                max_pair_difference, difference
            )

            pair_values_checked += 1

    # Independently reconstruct aggregated statistics.

    groups = paired.groupby(GROUP_KEYS, sort=True)

    expected_groups = set(
        product(CLASSIFIERS, NON_CLEAN)
    )

    require(
        len(aggregated) == 104
        and not aggregated.duplicated(GROUP_KEYS).any()
        and set(
            aggregated[GROUP_KEYS].itertuples(
                index=False, name=None
            )
        ) == expected_groups,
        "Incorrect saved aggregation coverage."
    )

    performance = read_saved_csv(
        AGGREGATION_FILE
    ).set_index(GROUP_KEYS, verify_integrity=True)

    max_aggregate_difference = 0.0
    statistics_checked = 0
    mean_checks = 0

    for row in aggregated.to_dict("records"):

        key = (row["classifier"], row["condition"])

        group = groups.get_group(key)

        require(
            int(row["n_partitions"]) == len(group) == 100,
            f"Invalid partition count: {key}"
        )

        for column in METADATA:

            require(
                row[column] == group[column].iloc[0],
                f"Aggregated metadata mismatch: {key}"
            )

        for prefix in METRICS:

            name = f"delta_{prefix}"

            values = group[name].astype(float).tolist()

            expected = {
                "mean": math.fsum(values) / len(values),
                "std": statistics.stdev(values),
                "p025": independent_percentile(values, 0.025),
                "p975": independent_percentile(values, 0.975),
            }

            for statistic, reference in expected.items():

                actual = float(row[f"{name}_{statistic}"])

                require(
                    math.isfinite(actual),
                    "Non-finite aggregated difference."
                )

                difference = abs(actual - reference)

                require(
                    difference <= TOLERANCE,
                    f"Invalid aggregate: {key}, {name}"
                )

                max_aggregate_difference = max(
                    max_aggregate_difference, difference
                )

                statistics_checked += 1

            # Cross-check against Task 6.4 mean performances.

            clean_mean = performance.loc[
                (key[0], "clean"), f"{prefix}_mean"
            ]

            condition_mean = performance.loc[
                key, f"{prefix}_mean"
            ]

            expected_mean = condition_mean - clean_mean

            require(
                math.isclose(
                    float(row[f"{name}_mean"]),
                    float(expected_mean),
                    rel_tol=0,
                    abs_tol=TOLERANCE,
                ),
                f"Task 6.4 mean cross-check failed: {key}"
            )

            mean_checks += 1

    verify_identity(paired, aggregated)

    return {
        "paired_records_checked": len(paired),
        "paired_differences_checked": pair_values_checked,
        "aggregated_groups_checked": len(aggregated),
        "aggregated_statistics_checked": statistics_checked,
        "task_6_4_mean_cross_checks": mean_checks,
        "maximum_paired_absolute_difference": (
            max_pair_difference
        ),
        "maximum_aggregated_absolute_difference": (
            max_aggregate_difference
        ),
        "identity_pairs_checked": 400,
        "identity_mismatches": 0,
        "discrepancies": 0,
    }


# 9. Consolidated execution

def main():

    print("TASK 6.5 - CLEAN BASELINE DIFFERENCES")
    print("=" * 65)

    source_hash = verify_inputs()

    aggregation_hash = sha256(AGGREGATION_FILE)

    df = load_results()

    baseline = extract_baseline(df)

    print("6.5.1 - Clean baseline extraction: PASSED")
    print("Clean baseline records:", len(baseline))

    paired = calculate_differences(df, baseline)

    print("6.5.2 - Partition-level pairing: PASSED")
    print("Paired comparisons:", len(paired))
    print("Codec comparisons: 10000")
    print("Identity comparisons: 400")
    print("Unmatched records: 0")

    print("6.5.3 - Macro-F1 differences: PASSED")
    print("6.5.4 - Accuracy differences: PASSED")

    aggregated = aggregate_differences(paired)

    print("6.5.5 - Difference aggregation: PASSED")
    print("Aggregated groups:", len(aggregated))

    verify_identity(paired, aggregated)

    print("6.5.6 - Identity control: PASSED")

    destinations = [
        BASELINE_FILE,
        PAIRED_FILE,
        AGGREGATED_FILE,
    ]

    temporary_files = []

    try:

        for frame, destination in zip(
            [baseline, paired, aggregated],
            destinations,
        ):

            temporary_files.append(
                prepare_csv(frame, destination)
            )

        saved_baseline, saved_paired, saved_aggregated = [
            read_saved_csv(path)
            for path in temporary_files
        ]

        validation = validate_saved_results(
            df,
            saved_baseline,
            saved_paired,
            saved_aggregated,
        )

        require(
            sha256(SOURCE) == source_hash,
            "Task 5 source CSV changed."
        )

        require(
            sha256(AGGREGATION_FILE) == aggregation_hash,
            "Task 6.4 source CSV changed."
        )

        for temporary, destination in zip(
            temporary_files, destinations
        ):

            temporary.replace(destination)

    finally:

        for path in temporary_files:

            path.unlink(missing_ok=True)

    print("6.5.7 - Results export: PASSED")
    print("6.5.8 - Independent validation: PASSED")

    report = {
        "task": "6.5",
        "status": "PASSED",
        "activities": {
            f"6.5.{i}": "PASSED"
            for i in range(1, 9)
        },
        "source_sha256": source_hash,
        "aggregation_source_sha256": aggregation_hash,
        "source_csv_unchanged": True,
        "aggregation_csv_unchanged": True,
        "clean_baseline_records": len(baseline),
        "paired_records": len(paired),
        "codec_comparisons": 10000,
        "identity_comparisons": 400,
        "aggregated_groups": len(aggregated),
        "partitions_per_group": 100,
        "pairing_keys": PAIR_KEYS,
        "difference_definition": "condition_minus_clean",
        "difference_units": "absolute_metric_difference",
        "negative_difference": "performance_deterioration",
        "positive_difference": "performance_improvement",
        "standard_deviation_ddof": 1,
        "percentiles": [2.5, 97.5],
        "percentile_method": "linear",
        "interval_type": "empirical_percentile_interval",
        "numerical_tolerance": TOLERANCE,
        "validation": validation,
        "outputs": {
            path.relative_to(ROOT).as_posix(): sha256(path)
            for path in destinations
        },
    }

    REPORT_FILE.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nFINAL VALIDATION")
    print("=" * 65)

    for key, value in validation.items():

        print(f"{key}: {value}")

    print("Task 5 source CSV unchanged: Yes")
    print("Task 6.4 aggregation CSV unchanged: Yes")
    print("Model training performed: No")

    # Descriptive preview; scientific interpretation is Task 7.

    codecs = aggregated.loc[
        aggregated["condition"] != "identity"
    ]

    preview_columns = [
        "classifier",
        "condition",
        "delta_macro_f1_mean",
        "delta_accuracy_mean",
    ]

    print("\nFIVE LARGEST MEAN MACRO-F1 DETERIORATIONS")

    print(
        codecs.nsmallest(
            5, "delta_macro_f1_mean"
        )[preview_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nGENERATED FILES")

    for path in destinations + [REPORT_FILE]:

        print(path.relative_to(ROOT))

    print("\nTASK 6.5: PASSED")


if __name__ == "__main__":
    main()
