# Task 6.7 - Consolidated Emotion-Level Metrics

import hashlib
import io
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
    PARTITIONS,
    TOLERANCE,
    require,
    sha256,
    load_results,
    load_partition_counts,
    summarize,
    independent_percentile,
)


# 1. Paths and frozen configuration

CONFUSION_DIR = (
    ROOT / "outputs/TASK 5/results/stage2/confusions"
)

STATISTICAL_REPORT = (
    VALIDATION_DIR
    / "statistical_significance_verification.json"
)

PARTITION_FILE = (
    RESULTS_DIR / "partition_emotion_f1.csv"
)

AGGREGATED_FILE = (
    RESULTS_DIR / "aggregated_emotion_f1.csv"
)

PAIRED_FILE = (
    RESULTS_DIR / "paired_emotion_differences.csv"
)

DIFFERENCES_FILE = (
    RESULTS_DIR / "aggregated_emotion_differences.csv"
)

CONFUSION_FILE = (
    RESULTS_DIR / "aggregated_confusion_matrices.csv"
)

REPORT_FILE = (
    VALIDATION_DIR / "emotion_metrics_verification.json"
)

EMOTIONS = [
    "ANG", "DIS", "FEA", "HAP", "NEU", "SAD"
]

CLASSIFIER_FOLDERS = {
    "SVM": "svm",
    "k-NN": "knn",
    "Random Forest": "random_forest",
    "MLP": "mlp",
}

GROUP_KEYS = ["classifier", "condition", "emotion"]

RECORD_KEYS = [
    "classifier", "condition", "partition", "emotion"
]

NON_CLEAN = [
    condition for condition in CONDITIONS
    if condition != "clean"
]


# 2. Source verification and provenance

def verify_inputs():

    report = json.loads(
        STATISTICAL_REPORT.read_text(encoding="utf-8")
    )

    require(
        report["status"] == "PASSED",
        "Task 6.6 has not passed validation."
    )

    source_hash = sha256(SOURCE)

    source_key = SOURCE.relative_to(ROOT).as_posix()

    require(
        source_hash == report["input_sha256"][source_key],
        "Task 5 result CSV has changed."
    )

    statistical_output = ROOT / report["output"]

    require(
        sha256(statistical_output)
        == report["output_sha256"],
        "Task 6.6 statistical output has changed."
    )

    hashes = {
        SOURCE: source_hash,
        statistical_output: sha256(statistical_output),
    }

    for partition in range(100):

        path = PARTITIONS / f"p{partition:03d}.json"

        hashes[path] = sha256(path)

    return hashes


def matrix_path(classifier, condition, partition):

    return (
        CONFUSION_DIR
        / CLASSIFIER_FOLDERS[classifier]
        / f"p{partition:03d}"
        / f"{condition}.npy"
    )


def inventory_digest(hashes):

    payload = json.dumps(
        hashes,
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


# 3. Tasks 6.7.1 and 6.7.2
# Extract and verify emotion-level scores.

def extract_emotion_data(df, partition_counts):

    records = []
    matrices = {}
    matrix_hashes = {}
    partition_support = {}

    expected_paths = {
        matrix_path(
            row.classifier,
            row.condition,
            int(row.partition),
        )
        for row in df.itertuples(index=False)
    }

    actual_paths = set(
        CONFUSION_DIR.rglob("*.npy")
    )

    require(
        actual_paths == expected_paths
        and len(actual_paths) == 10800,
        "Incorrect confusion-matrix inventory."
    )

    maximum_error = 0.0

    for row in df.to_dict("records"):

        classifier = row["classifier"]
        condition = row["condition"]
        partition = int(row["partition"])

        key = (classifier, condition, partition)

        path = matrix_path(*key)

        raw_bytes = path.read_bytes()

        relative_path = path.relative_to(ROOT).as_posix()

        matrix_hashes[relative_path] = hashlib.sha256(
            raw_bytes
        ).hexdigest()

        matrix = np.load(
            io.BytesIO(raw_bytes),
            allow_pickle=False,
        )

        require(
            matrix.shape == (6, 6)
            and np.issubdtype(matrix.dtype, np.number)
            and np.isfinite(matrix).all()
            and (matrix >= 0).all()
            and (matrix == np.floor(matrix)).all(),
            f"Invalid confusion matrix: {key}"
        )

        matrix = matrix.astype(np.int64)

        support = matrix.sum(axis=1)
        predicted = matrix.sum(axis=0)

        require(
            matrix.sum() == partition_counts[partition]
            and (support > 0).all(),
            f"Invalid test support: {key}"
        )

        if partition not in partition_support:

            partition_support[partition] = support.copy()

        else:

            require(
                np.array_equal(
                    support,
                    partition_support[partition],
                ),
                f"Inconsistent class support: {key}"
            )

        denominator = support + predicted

        reconstructed = np.divide(
            2 * np.diag(matrix),
            denominator,
            out=np.zeros(6, dtype=np.float64),
            where=denominator != 0,
        )

        stored = json.loads(
            row["test_f1_per_class_json"]
        )

        require(
            list(stored) == EMOTIONS,
            f"Incorrect emotion mapping: {key}"
        )

        values = np.asarray(
            [stored[emotion] for emotion in EMOTIONS],
            dtype=np.float64,
        )

        require(
            np.isfinite(values).all()
            and ((values >= 0) & (values <= 1)).all(),
            f"Invalid emotion F1 scores: {key}"
        )

        error = float(
            np.max(np.abs(values - reconstructed))
        )

        require(
            error <= TOLERANCE,
            f"Emotion F1 reconstruction failed: {key}"
        )

        require(
            math.isclose(
                float(values.mean()),
                float(row["test_macro_f1"]),
                rel_tol=0,
                abs_tol=TOLERANCE,
            ),
            f"Macro-F1 consistency failed: {key}"
        )

        maximum_error = max(maximum_error, error)

        matrices[key] = matrix

        for i, emotion in enumerate(EMOTIONS):

            records.append({
                "classifier": classifier,
                "condition": condition,
                "partition": partition,
                "emotion": emotion,
                **{
                    column: row[column]
                    for column in METADATA
                },
                "support": int(support[i]),
                "f1": float(values[i]),
            })

    emotion_data = pd.DataFrame(records)

    expected_keys = set(
        product(
            CLASSIFIERS,
            CONDITIONS,
            range(100),
            EMOTIONS,
        )
    )

    actual_keys = set(
        emotion_data[RECORD_KEYS].itertuples(
            index=False, name=None
        )
    )

    require(
        len(emotion_data) == 64800
        and not emotion_data.duplicated(RECORD_KEYS).any()
        and actual_keys == expected_keys,
        "Incomplete emotion-level results."
    )

    return (
        emotion_data,
        matrices,
        matrix_hashes,
        maximum_error,
    )


# 4. Task 6.7.3 - Aggregate emotion-level scores

def aggregate_emotions(df, metric):

    records = []

    for key, group in df.groupby(
        GROUP_KEYS, sort=True
    ):

        classifier, condition, emotion = key

        require(
            len(group) == 100
            and set(group["partition"]) == set(range(100)),
            f"Incomplete emotion group: {key}"
        )

        row = {
            "classifier": classifier,
            "condition": condition,
            "emotion": emotion,
            "n_partitions": len(group),
            "support_total": int(group["support"].sum()),
        }

        for column in METADATA:

            require(
                group[column].nunique(dropna=False) == 1,
                f"Inconsistent metadata: {key}, {column}"
            )

            row[column] = group[column].iloc[0]

        row.update(
            summarize(group[metric], metric)
        )

        records.append(row)

    return pd.DataFrame(records)


# 5. Task 6.7.4 - Paired emotion-level differences

def calculate_paired_emotions(df):

    keys = [
        "classifier", "partition", "emotion"
    ]

    baseline = df.loc[
        df["condition"] == "clean",
        keys + ["f1"],
    ].rename(
        columns={"f1": "f1_clean"}
    )

    require(
        len(baseline) == 2400
        and not baseline.duplicated(keys).any(),
        "Invalid emotion-level clean baseline."
    )

    paired = df.loc[
        df["condition"] != "clean"
    ].merge(
        baseline,
        on=keys,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    require(
        len(paired) == 62400
        and paired["_merge"].eq("both").all(),
        "Incomplete paired emotion-level data."
    )

    paired = paired.drop(columns="_merge")

    paired["delta_f1"] = (
        paired["f1"] - paired["f1_clean"]
    )

    require(
        np.isfinite(paired["delta_f1"]).all()
        and paired["delta_f1"].between(-1, 1).all(),
        "Invalid emotion-level differences."
    )

    identity = paired.loc[
        paired["condition"] == "identity"
    ]

    require(
        len(identity) == 2400
        and identity["delta_f1"].eq(0).all(),
        "Nonzero identity emotion differences."
    )

    return paired


# 6. Task 6.7.5 - Aggregate confusion matrices

def aggregate_confusions(matrices):

    records = []

    for classifier, condition in product(
        CLASSIFIERS, CONDITIONS
    ):

        stack = np.stack([
            matrices[(classifier, condition, partition)]
            for partition in range(100)
        ])

        pooled = stack.sum(axis=0)

        support = pooled.sum(
            axis=1, keepdims=True
        )

        pooled_normalized = pooled / support

        normalized_stack = (
            stack / stack.sum(axis=2, keepdims=True)
        )

        mean_normalized = normalized_stack.mean(axis=0)

        for i, actual in enumerate(EMOTIONS):

            for j, predicted in enumerate(EMOTIONS):

                records.append({
                    "classifier": classifier,
                    "condition": condition,
                    "n_partitions": 100,
                    "true_emotion": actual,
                    "predicted_emotion": predicted,
                    "count": int(pooled[i, j]),
                    "true_class_support": int(support[i, 0]),
                    "pooled_row_fraction": float(
                        pooled_normalized[i, j]
                    ),
                    "mean_partition_row_fraction": float(
                        mean_normalized[i, j]
                    ),
                })

    return pd.DataFrame(records)


# 7. Independent validation of emotion aggregates

def validate_emotion_aggregation(
    source, aggregated, metric, conditions
):

    expected_keys = set(
        product(CLASSIFIERS, conditions, EMOTIONS)
    )

    actual_keys = set(
        aggregated[GROUP_KEYS].itertuples(
            index=False, name=None
        )
    )

    require(
        len(aggregated) == len(expected_keys)
        and not aggregated.duplicated(GROUP_KEYS).any()
        and expected_keys == actual_keys,
        "Incorrect emotion aggregation coverage."
    )

    groups = source.groupby(
        GROUP_KEYS, sort=True
    )

    maximum_error = 0.0
    statistics_checked = 0

    for row in aggregated.to_dict("records"):

        key = tuple(row[column] for column in GROUP_KEYS)

        group = groups.get_group(key)

        require(
            row["n_partitions"] == len(group) == 100
            and row["support_total"]
            == int(group["support"].sum()),
            f"Incorrect emotion sample counts: {key}"
        )

        for column in METADATA:

            require(
                row[column] == group[column].iloc[0],
                f"Incorrect emotion metadata: {key}"
            )

        values = group[metric].astype(float).tolist()

        expected = {
            "mean": math.fsum(values) / len(values),
            "std": statistics.stdev(values),
            "p025": independent_percentile(
                values, 0.025
            ),
            "p975": independent_percentile(
                values, 0.975
            ),
        }

        for statistic, reference in expected.items():

            actual = float(row[f"{metric}_{statistic}"])

            error = abs(actual - reference)

            require(
                math.isfinite(actual)
                and error <= TOLERANCE,
                f"Emotion aggregation mismatch: {key}"
            )

            maximum_error = max(maximum_error, error)

            statistics_checked += 1

    return statistics_checked, maximum_error


# 8. Independent validation of paired emotion differences

def validate_paired_emotions(source, paired):

    keys = [
        "classifier", "partition", "emotion"
    ]

    baseline = source.loc[
        source["condition"] == "clean"
    ]

    lookup = dict(
        zip(
            baseline[keys].itertuples(
                index=False, name=None
            ),
            baseline["f1"],
        )
    )

    source_lookup = dict(
        zip(
            source[RECORD_KEYS].itertuples(
                index=False, name=None
            ),
            source["f1"],
        )
    )

    expected_keys = set(
        product(
            CLASSIFIERS,
            NON_CLEAN,
            range(100),
            EMOTIONS,
        )
    )

    require(
        len(paired) == 62400
        and not paired.duplicated(RECORD_KEYS).any()
        and set(
            paired[RECORD_KEYS].itertuples(
                index=False, name=None
            )
        ) == expected_keys,
        "Incorrect saved paired emotion coverage."
    )

    maximum_error = 0.0

    for row in paired.to_dict("records"):

        baseline_key = tuple(
            row[column] for column in keys
        )

        source_key = tuple(
            row[column] for column in RECORD_KEYS
        )

        clean = lookup[baseline_key]

        condition_f1 = source_lookup[source_key]

        expected = condition_f1 - clean

        error = abs(
            row["delta_f1"] - expected
        )

        require(
            abs(row["f1_clean"] - clean) <= TOLERANCE
            and abs(row["f1"] - condition_f1) <= TOLERANCE
            and math.isfinite(row["delta_f1"])
            and error <= TOLERANCE,
            f"Paired emotion difference mismatch: {source_key}"
        )

        maximum_error = max(maximum_error, error)

    identity = paired.loc[
        paired["condition"] == "identity"
    ]

    require(
        len(identity) == 2400
        and identity["delta_f1"].eq(0).all(),
        "Saved identity emotion differences are nonzero."
    )

    return maximum_error


# 9. Task 6.7.6 - Confusion-matrix validation

def validate_confusions(
    confusion, matrices, partition_counts
):

    keys = [
        "classifier",
        "condition",
        "true_emotion",
        "predicted_emotion",
    ]

    expected_keys = set(
        product(
            CLASSIFIERS,
            CONDITIONS,
            EMOTIONS,
            EMOTIONS,
        )
    )

    require(
        len(confusion) == 3888
        and not confusion.duplicated(keys).any()
        and set(
            confusion[keys].itertuples(
                index=False, name=None
            )
        ) == expected_keys,
        "Incorrect confusion-matrix cell coverage."
    )

    maximum_error = 0.0

    expected_total = sum(
        partition_counts.values()
    )

    for (classifier, condition), group in confusion.groupby(
        ["classifier", "condition"], sort=True
    ):

        require(
            len(group) == 36
            and group["count"].sum() == expected_total
            and group["n_partitions"].eq(100).all(),
            "Confusion-matrix count conservation failed."
        )

        original = [
            matrices[(classifier, condition, partition)]
            for partition in range(100)
        ]

        for row in group.to_dict("records"):

            i = EMOTIONS.index(row["true_emotion"])
            j = EMOTIONS.index(row["predicted_emotion"])

            count = sum(
                int(matrix[i, j])
                for matrix in original
            )

            support = sum(
                int(matrix[i].sum())
                for matrix in original
            )

            expected_pooled = count / support

            expected_mean = math.fsum(
                int(matrix[i, j]) / int(matrix[i].sum())
                for matrix in original
            ) / 100

            require(
                row["count"] == count
                and row["true_class_support"] == support,
                "Incorrect aggregated confusion counts."
            )

            for column, reference in [
                ("pooled_row_fraction", expected_pooled),
                ("mean_partition_row_fraction", expected_mean),
            ]:

                actual = float(row[column])

                error = abs(actual - reference)

                require(
                    math.isfinite(actual)
                    and 0 <= actual <= 1 + TOLERANCE
                    and error <= TOLERANCE,
                    "Incorrect confusion-matrix normalization."
                )

                maximum_error = max(
                    maximum_error, error
                )

        for _, true_class in group.groupby(
            "true_emotion"
        ):

            for column in [
                "pooled_row_fraction",
                "mean_partition_row_fraction",
            ]:

                require(
                    math.isclose(
                        float(true_class[column].sum()),
                        1.0,
                        rel_tol=0,
                        abs_tol=TOLERANCE,
                    ),
                    "Normalized confusion row does not sum to 1."
                )

    for classifier, partition in product(
        CLASSIFIERS, range(100)
    ):

        require(
            np.array_equal(
                matrices[(classifier, "clean", partition)],
                matrices[(classifier, "identity", partition)],
            ),
            "Clean-identity confusion matrices differ."
        )

    return maximum_error


# 10. Consolidated execution

def main():

    print("TASK 6.7 - EMOTION-LEVEL METRICS")
    print("=" * 65)

    source_hashes = verify_inputs()

    df = load_results()

    partition_counts = load_partition_counts()

    print("6.7.1 - Emotion mapping: PASSED")
    print("Emotion order:", ", ".join(EMOTIONS))

    (
        emotion_data,
        matrices,
        matrix_hashes,
        reconstruction_error,
    ) = extract_emotion_data(df, partition_counts)

    print("6.7.2 - Partition emotion scores: PASSED")
    print("Emotion F1 scores:", len(emotion_data))
    print("Confusion matrices loaded:", len(matrices))

    aggregated = aggregate_emotions(
        emotion_data, "f1"
    )

    require(
        len(aggregated) == 648,
        "Incorrect emotion aggregation count."
    )

    print("6.7.3 - Emotion aggregation: PASSED")
    print("Aggregated emotion groups:", len(aggregated))

    paired = calculate_paired_emotions(
        emotion_data
    )

    differences = aggregate_emotions(
        paired, "delta_f1"
    )

    require(
        len(differences) == 624,
        "Incorrect emotion difference group count."
    )

    print("6.7.4 - Paired emotion differences: PASSED")
    print("Paired emotion records:", len(paired))
    print("Aggregated difference groups:", len(differences))

    confusion = aggregate_confusions(matrices)

    print("6.7.5 - Confusion aggregation: PASSED")
    print("Aggregated confusion matrices: 108")
    print("Aggregated confusion cells:", len(confusion))

    confusion_error = validate_confusions(
        confusion, matrices, partition_counts
    )

    print("6.7.6 - Counts and normalization: PASSED")

    outputs = {
        PARTITION_FILE: emotion_data,
        AGGREGATED_FILE: aggregated,
        PAIRED_FILE: paired,
        DIFFERENCES_FILE: differences,
        CONFUSION_FILE: confusion,
    }

    temporary_files = {}

    try:

        saved = {}

        for path, frame in outputs.items():

            temporary = path.with_suffix(".csv.tmp")

            temporary_files[path] = temporary

            frame.to_csv(
                temporary,
                index=False,
                float_format="%.17g",
            )

            metadata_types = {
                column: str
                for column in METADATA
                if column in frame.columns
            }

            restored = pd.read_csv(
                temporary,
                keep_default_na=False,
                dtype=metadata_types,
                float_precision="round_trip",
            )

            pd.testing.assert_frame_equal(
                restored,
                frame,
                check_dtype=False,
                check_exact=False,
                rtol=0,
                atol=TOLERANCE,
            )

            saved[path] = restored

        # Validate saved emotion-level statistics.

        emotion_checks, emotion_error = (
            validate_emotion_aggregation(
                saved[PARTITION_FILE],
                saved[AGGREGATED_FILE],
                "f1",
                CONDITIONS,
            )
        )

        paired_error = validate_paired_emotions(
            saved[PARTITION_FILE],
            saved[PAIRED_FILE],
        )

        difference_checks, difference_error = (
            validate_emotion_aggregation(
                saved[PAIRED_FILE],
                saved[DIFFERENCES_FILE],
                "delta_f1",
                NON_CLEAN,
            )
        )

        confusion_error = validate_confusions(
            saved[CONFUSION_FILE],
            matrices,
            partition_counts,
        )

        identity_summary = saved[DIFFERENCES_FILE].loc[
            saved[DIFFERENCES_FILE]["condition"] == "identity"
        ]

        delta_columns = [
            column for column in identity_summary.columns
            if column.startswith("delta_f1_")
        ]

        require(
            len(identity_summary) == 24
            and identity_summary[delta_columns].eq(0).all().all(),
            "Aggregated identity emotion differences are nonzero."
        )

        # Verify source files were not modified.

        for path, expected_hash in source_hashes.items():

            require(
                sha256(path) == expected_hash,
                f"Source file changed: {path.name}"
            )

        current_matrix_hashes = {
            path.relative_to(ROOT).as_posix(): sha256(path)
            for path in CONFUSION_DIR.rglob("*.npy")
        }

        require(
            current_matrix_hashes == matrix_hashes,
            "Source confusion matrices changed."
        )

        for path, temporary in temporary_files.items():

            temporary.replace(path)

    finally:

        for temporary in temporary_files.values():

            temporary.unlink(missing_ok=True)

    print("6.7.7 - Emotion result exports: PASSED")
    print("6.7.8 - Task 7 input validation: PASSED")

    validation = {
        "partition_emotion_scores_checked": 64800,
        "emotion_aggregation_groups_checked": 648,
        "emotion_aggregated_statistics_checked": emotion_checks,
        "paired_emotion_differences_checked": 62400,
        "emotion_difference_groups_checked": 624,
        "difference_aggregated_statistics_checked": difference_checks,
        "confusion_matrices_checked": 10800,
        "aggregated_confusion_matrices_checked": 108,
        "aggregated_confusion_cells_checked": 3888,
        "identity_emotion_pairs_checked": 2400,
        "identity_matrix_pairs_checked": 400,
        "maximum_f1_reconstruction_error": reconstruction_error,
        "maximum_emotion_aggregation_error": emotion_error,
        "maximum_paired_difference_error": paired_error,
        "maximum_difference_aggregation_error": difference_error,
        "maximum_confusion_normalization_error": confusion_error,
        "discrepancies": 0,
    }

    report = {
        "task": "6.7",
        "status": "PASSED",
        "activities": {
            f"6.7.{i}": "PASSED"
            for i in range(1, 9)
        },
        "emotion_order": EMOTIONS,
        "primary_emotion_metric": "per_class_f1",
        "aggregation": "unweighted_partition_level",
        "standard_deviation_ddof": 1,
        "percentiles": [2.5, 97.5],
        "percentile_method": "linear",
        "interval_type": "empirical_percentile_interval",
        "difference_definition": "condition_minus_clean",
        "numerical_tolerance": TOLERANCE,
        "confusion_orientation": "rows_true_columns_predicted",
        "confusion_representations": [
            "pooled_counts",
            "pooled_row_normalized",
            "mean_partition_row_normalized",
        ],
        "confusion_count_note": (
            "Pooled counts include repeated test observations "
            "across partitions, not unique recordings."
        ),
        "source_files_unchanged": True,
        "source_confusion_matrices_unchanged": True,
        "matrix_inventory_count": len(matrix_hashes),
        "matrix_inventory_sha256": inventory_digest(
            matrix_hashes
        ),
        "matrix_inventory_digest_method": (
            "SHA256 of a sorted compact JSON mapping from "
            "project-relative POSIX paths to file SHA256 hashes."
        ),
        "input_sha256": {
            path.relative_to(ROOT).as_posix(): checksum
            for path, checksum in source_hashes.items()
        },
        "validation": validation,
        "outputs": {
            path.relative_to(ROOT).as_posix(): sha256(path)
            for path in outputs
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

    print("\nCLEAN EMOTION F1 SUMMARY")

    clean = aggregated.loc[
        aggregated["condition"] == "clean"
    ]

    preview = clean.pivot(
        index="classifier",
        columns="emotion",
        values="f1_mean",
    ).reindex(
        columns=EMOTIONS
    )

    print(
        preview.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nFIVE LARGEST MEAN EMOTION F1 LOSSES")

    codec_differences = differences.loc[
        differences["condition"] != "identity"
    ]

    print(
        codec_differences.nsmallest(
            5, "delta_f1_mean"
        )[
            [
                "classifier",
                "condition",
                "emotion",
                "delta_f1_mean",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nSource files unchanged: Yes")
    print("Source confusion matrices unchanged: Yes")
    print("Model training performed: No")

    print("\nGENERATED FILES")

    for path in list(outputs) + [REPORT_FILE]:

        print(path.relative_to(ROOT))

    print("\nTASK 6.7: PASSED")


if __name__ == "__main__":
    main()
