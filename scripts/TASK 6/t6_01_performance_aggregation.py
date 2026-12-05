# Task 6.4 - Consolidated Performance Aggregation

import hashlib
import json
import math
import statistics

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


# 1. Project paths

ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "outputs/TASK 5/results/stage2/mismatched_results.csv"
PARTITIONS = ROOT / "outputs/TASK 2/partitions"

RESULTS_DIR = ROOT / "outputs/TASK 6/results"
VALIDATION_DIR = ROOT / "outputs/TASK 6/validation"

OUTPUT = RESULTS_DIR / "performance_aggregation.csv"
REPORT = VALIDATION_DIR / "performance_aggregation_verification.json"


# 2. Frozen experimental settings

CLASSIFIERS = [
    "SVM", "k-NN", "Random Forest", "MLP"
]

CONDITIONS = [
    "clean", "identity",
    "aac_128k", "aac_32k", "aac_64k",
    "codec2_1600", "codec2_2400", "codec2_3200",
    "g711_alaw", "g711_ulaw", "g722_64k",
    "g726_16k", "g726_24k", "g726_32k", "g726_40k",
    "gsm_fr",
    "mp3_128k", "mp3_32k", "mp3_64k",
    "opus_12k", "opus_16k", "opus_24k",
    "opus_32k", "opus_64k", "opus_6k", "opus_8k",
    "speex_nb",
]

METRICS = {
    "macro_f1": "test_macro_f1",
    "accuracy": "test_accuracy",
}

METADATA = [
    "arm", "extractor", "family", "severity",
    "pca_dim", "hyperparams_json",
]

EXPECTED_PARTITIONS = set(range(100))
EXPECTED_GROUPS = 108
EXPECTED_RECORDS = 10800

TOLERANCE = 1e-12
UNIFORM_CHANCE = 1 / 6
MAJORITY_CHANCE = 1271 / 7442


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


# 3. Task 6.4.1 - Load and validate aggregation groups

def load_results():

    df = pd.read_csv(
        SOURCE,
        keep_default_na=False,
        dtype={column: str for column in METADATA},
    )

    require(
        len(df) == EXPECTED_RECORDS,
        "Incorrect evaluation record count."
    )

    keys = ["classifier", "condition", "partition"]

    require(
        not df.duplicated(keys).any(),
        "Duplicate evaluation keys."
    )

    expected_keys = set(
        product(CLASSIFIERS, CONDITIONS, range(100))
    )

    actual_keys = set(
        df[keys].itertuples(index=False, name=None)
    )

    require(
        actual_keys == expected_keys,
        "Missing or unexpected evaluation keys."
    )

    require(
        set(df["arm"]) == {"X"},
        "Unexpected evaluation arm."
    )

    require(
        set(df["extractor"]) == {"xlsr_300m"},
        "Unexpected feature extractor."
    )

    for column in METRICS.values():

        df[column] = pd.to_numeric(
            df[column], errors="raise"
        )

        values = df[column].to_numpy(dtype=np.float64)

        require(
            np.isfinite(values).all()
            and ((values >= 0) & (values <= 1)).all(),
            f"Invalid metric values: {column}"
        )

    groups = df.groupby(
        ["classifier", "condition"],
        sort=True,
    )

    require(
        groups.ngroups == EXPECTED_GROUPS,
        "Incorrect aggregation group count."
    )

    for key, group in groups:

        require(
            len(group) == 100
            and set(group["partition"]) == EXPECTED_PARTITIONS,
            f"Incomplete group: {key}"
        )

    return df


# 4. Task 6.4.4 - Load frozen test sample counts

def load_partition_counts():

    counts = {}

    for partition in range(100):

        path = PARTITIONS / f"p{partition:03d}.json"

        data = json.loads(
            path.read_text(encoding="utf-8-sig")
        )

        require(
            data["partition"] == partition,
            f"Incorrect partition metadata: {partition}"
        )

        count = int(data["n_test"])

        require(
            count > 0,
            f"Invalid test sample count: {partition}"
        )

        counts[partition] = count

    return counts


# 5. Tasks 6.4.2 and 6.4.3 - Calculate statistics

def summarize(values, prefix):

    values = np.asarray(values, dtype=np.float64)

    lower, upper = np.percentile(
        values,
        [2.5, 97.5],
        method="linear",
    )

    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values, ddof=1)),
        f"{prefix}_p025": float(lower),
        f"{prefix}_p975": float(upper),
    }


# 6. Tasks 6.4.4 and 6.4.5 - Assemble results and metadata

def aggregate(df, partition_counts):

    records = []

    for (classifier, condition), group in df.groupby(
        ["classifier", "condition"],
        sort=True,
    ):

        row = {
            "classifier": classifier,
            "condition": condition,
            "n_partitions": len(group),
        }

        for column in METADATA:

            require(
                group[column].nunique(dropna=False) == 1,
                f"Inconsistent metadata: "
                f"{classifier}, {condition}, {column}"
            )

            row[column] = group[column].iloc[0]

        expected_family = (
            condition
            if condition in {"clean", "identity"}
            else "family_b"
        )

        require(
            row["family"] == expected_family,
            f"Incorrect family: {condition}"
        )

        sample_counts = [
            partition_counts[int(partition)]
            for partition in group["partition"]
        ]

        row.update({
            "n_test_min": min(sample_counts),
            "n_test_max": max(sample_counts),
            "n_test_total": sum(sample_counts),
            "chance_accuracy_uniform": UNIFORM_CHANCE,
            "chance_accuracy_majority_corpus": MAJORITY_CHANCE,
        })

        for prefix, column in METRICS.items():

            row.update(
                summarize(group[column], prefix)
            )

        records.append(row)

    return pd.DataFrame(records)


# 7. Task 6.4.7 - Independent numerical validation

def independent_percentile(values, probability):

    ordered = sorted(values)

    position = (len(ordered) - 1) * probability

    lower = math.floor(position)
    upper = math.ceil(position)

    fraction = position - lower

    return (
        ordered[lower]
        + fraction * (ordered[upper] - ordered[lower])
    )


def validate_aggregation(df, aggregated, partition_counts):

    keys = ["classifier", "condition"]

    require(
        not aggregated.duplicated(keys).any(),
        "Duplicate aggregated groups."
    )

    expected_groups = set(
        df[keys].itertuples(index=False, name=None)
    )

    actual_groups = set(
        aggregated[keys].itertuples(index=False, name=None)
    )

    require(
        expected_groups == actual_groups,
        "Aggregated group coverage is incorrect."
    )

    maximum_difference = 0.0
    statistics_checked = 0

    groups = df.groupby(keys, sort=True)

    for row in aggregated.to_dict("records"):

        key = (row["classifier"], row["condition"])
        group = groups.get_group(key)

        require(
            int(row["n_partitions"]) == len(group) == 100,
            f"Incorrect partition count: {key}"
        )

        for column in METADATA:

            require(
                str(row[column]) == str(group[column].iloc[0]),
                f"Incorrect metadata: {key}, {column}"
            )

        counts = [
            partition_counts[int(p)]
            for p in group["partition"]
        ]

        require(
            int(row["n_test_min"]) == min(counts)
            and int(row["n_test_max"]) == max(counts)
            and int(row["n_test_total"]) == sum(counts),
            f"Incorrect sample counts: {key}"
        )

        for column, reference in [
            ("chance_accuracy_uniform", UNIFORM_CHANCE),
            ("chance_accuracy_majority_corpus", MAJORITY_CHANCE),
        ]:

            require(
                math.isclose(
                    float(row[column]),
                    reference,
                    rel_tol=0,
                    abs_tol=TOLERANCE,
                ),
                f"Incorrect chance reference: {key}"
            )

        for prefix, column in METRICS.items():

            values = group[column].astype(float).tolist()

            expected = {
                "mean": math.fsum(values) / len(values),
                "std": statistics.stdev(values),
                "p025": independent_percentile(values, 0.025),
                "p975": independent_percentile(values, 0.975),
            }

            for statistic, reference in expected.items():

                actual = float(row[f"{prefix}_{statistic}"])

                require(
                    math.isfinite(actual),
                    f"Non-finite aggregate: {key}"
                )

                difference = abs(actual - reference)

                maximum_difference = max(
                    maximum_difference, difference
                )

                require(
                    difference <= TOLERANCE,
                    f"Aggregation discrepancy: "
                    f"{key}, {prefix}, {statistic}"
                )

                statistics_checked += 1

    return {
        "groups_checked": len(aggregated),
        "statistics_checked": statistics_checked,
        "maximum_absolute_difference": maximum_difference,
        "discrepancies": 0,
    }


# 8. Consolidated execution

def main():

    print("TASK 6.4 - PERFORMANCE AGGREGATION")
    print("=" * 65)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

    source_hash_before = sha256(SOURCE)

    df = load_results()
    partition_counts = load_partition_counts()

    print("6.4.1 - Aggregation groups: PASSED")
    print("Evaluation records:", len(df))
    print("Aggregation groups:", EXPECTED_GROUPS)
    print("Partitions per group: 100")

    # Lightweight pilot using existing results only.

    pilot_conditions = [
        "clean", "identity", "g711_ulaw",
        "opus_6k", "codec2_1600",
    ]

    pilot = df.loc[
        (df["classifier"] == "SVM")
        & df["condition"].isin(pilot_conditions)
    ]

    pilot_results = aggregate(pilot, partition_counts)

    require(
        len(pilot_results) == 5,
        "Incorrect pilot group count."
    )

    validate_aggregation(
        pilot, pilot_results, partition_counts
    )

    print("Aggregation pilot: PASSED (5 groups, 500 records)")

    # Complete aggregation.

    aggregated = aggregate(df, partition_counts)

    require(
        len(aggregated) == EXPECTED_GROUPS,
        "Unexpected aggregated row count."
    )

    print("6.4.2 - Macro-F1 aggregation: PASSED")
    print("6.4.3 - Accuracy aggregation: PASSED")
    print("6.4.4 - Counts and metadata: PASSED")
    print("6.4.5 - Chance references: PASSED")

    # Save to a temporary file before validating.

    temporary = OUTPUT.with_suffix(".csv.tmp")

    aggregated.to_csv(
        temporary,
        index=False,
        float_format="%.17g",
    )

    saved = pd.read_csv(
        temporary,
        keep_default_na=False,
        dtype={column: str for column in METADATA},
    )

    validation = validate_aggregation(
        df, saved, partition_counts
    )

    source_hash_after = sha256(SOURCE)

    require(
        source_hash_before == source_hash_after,
        "Task 5 source CSV has changed."
    )

    temporary.replace(OUTPUT)

    print("6.4.6 - Aggregated results export: PASSED")
    print("6.4.7 - Independent validation: PASSED")

    report = {
        "task": "6.4",
        "status": "PASSED",
        "activities": {
            f"6.4.{i}": "PASSED"
            for i in range(1, 8)
        },
        "source": SOURCE.relative_to(ROOT).as_posix(),
        "source_sha256": source_hash_before,
        "source_csv_unchanged": True,
        "evaluation_records": len(df),
        "aggregation_groups": len(saved),
        "partitions_per_group": 100,
        "primary_metric": "macro_f1",
        "secondary_metric": "accuracy",
        "aggregation": "unweighted_partition_level",
        "standard_deviation_ddof": 1,
        "percentiles": [2.5, 97.5],
        "percentile_method": "linear",
        "interval_type": "empirical_percentile_interval",
        "numerical_tolerance": TOLERANCE,
        "chance_accuracy_uniform": UNIFORM_CHANCE,
        "chance_accuracy_majority_corpus": MAJORITY_CHANCE,
        "sample_count_note": (
            "n_test_total counts test observations across "
            "partitions, not unique recordings."
        ),
        "validation": validation,
        "output": OUTPUT.relative_to(ROOT).as_posix(),
        "output_sha256": sha256(OUTPUT),
    }

    REPORT.write_text(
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

    print("Source CSV unchanged: Yes")
    print("Model training performed: No")

    print("\nCLEAN BASELINE SUMMARY")

    baseline = saved.loc[
        saved["condition"] == "clean",
        [
            "classifier",
            "macro_f1_mean",
            "macro_f1_std",
            "accuracy_mean",
            "accuracy_std",
        ],
    ]

    print(
        baseline.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nGENERATED FILES")
    print(OUTPUT.relative_to(ROOT))
    print(REPORT.relative_to(ROOT))

    print("\nTASK 6.4: PASSED")


if __name__ == "__main__":
    main()
