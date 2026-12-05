# Task 6.6 - Consolidated Statistical Significance

import json
import math

from itertools import product

import numpy as np
import pandas as pd
import scipy

from scipy.stats import wilcoxon, rankdata

from t6_01_performance_aggregation import (
    ROOT,
    SOURCE,
    RESULTS_DIR,
    VALIDATION_DIR,
    CLASSIFIERS,
    CONDITIONS,
    TOLERANCE,
    require,
    sha256,
    load_results,
)

from t6_02_baseline_differences import (
    PAIRED_FILE,
    REPORT_FILE as BASELINE_REPORT,
    read_saved_csv,
)


# 1. Configuration

OUTPUT = RESULTS_DIR / "statistical_significance.csv"

REPORT = (
    VALIDATION_DIR
    / "statistical_significance_verification.json"
)

ALPHA = 0.05
RANK_DECIMALS = 12

CODECS = [
    condition for condition in CONDITIONS
    if condition not in {"clean", "identity"}
]

METRICS = {
    "macro_f1": "test_macro_f1",
    "accuracy": "test_accuracy",
}

LIMITATION = (
    "Repeated partitions reuse speakers and recordings "
    "from the same corpus. Partition-level differences "
    "are not necessarily independent. Wilcoxon p-values "
    "must therefore be interpreted as exploratory evidence."
)


# 2. Verify previously validated inputs

def verify_inputs():

    report = json.loads(
        BASELINE_REPORT.read_text(encoding="utf-8")
    )

    require(
        report["status"] == "PASSED",
        "Task 6.5 has not passed validation."
    )

    require(
        sha256(SOURCE) == report["source_sha256"],
        "Task 5 source CSV has changed."
    )

    hashes = {
        SOURCE: sha256(SOURCE),
    }

    for relative_path, expected_hash in report["outputs"].items():

        path = ROOT / relative_path

        require(
            path.is_file()
            and sha256(path) == expected_hash,
            f"Task 6.5 output has changed: {relative_path}"
        )

        hashes[path] = expected_hash

    return hashes


# 3. Load paired observations

def load_pairs():

    paired = read_saved_csv(PAIRED_FILE)

    keys = ["classifier", "condition", "partition"]

    expected_keys = set(
        product(
            CLASSIFIERS,
            CODECS + ["identity"],
            range(100),
        )
    )

    actual_keys = set(
        paired[keys].itertuples(
            index=False, name=None
        )
    )

    require(
        len(paired) == 10400
        and not paired.duplicated(keys).any()
        and actual_keys == expected_keys,
        "Incorrect paired observation coverage."
    )

    delta_columns = [
        "delta_macro_f1",
        "delta_accuracy",
    ]

    values = paired[delta_columns].to_numpy(
        dtype=np.float64
    )

    require(
        np.isfinite(values).all()
        and ((values >= -1) & (values <= 1)).all(),
        "Invalid paired differences."
    )

    identity = paired.loc[
        paired["condition"] == "identity"
    ]

    require(
        len(identity) == 400
        and identity[delta_columns].eq(0).all().all(),
        "Identity control verification failed."
    )

    codecs = paired.loc[
        paired["condition"].isin(CODECS)
    ].copy()

    require(
        len(codecs) == 10000,
        "Incorrect codec comparison count."
    )

    return codecs


# 4. Tasks 6.6.1-6.6.3 - Wilcoxon signed-rank test

def run_wilcoxon(values):

    original = np.asarray(
        values,
        dtype=np.float64,
    )

    require(
        len(original) == 100
        and np.isfinite(original).all(),
        "Invalid Wilcoxon input."
    )

    # Remove floating-point artifacts affecting
    # zero detection and tied ranks.
    differences = np.round(
        original,
        decimals=RANK_DECIMALS,
    )

    negative = int(np.sum(differences < 0))
    positive = int(np.sum(differences > 0))
    zero = int(np.sum(differences == 0))

    nonzero = differences[differences != 0]

    absolute = np.abs(nonzero)

    tied_absolute_ranks = (
        len(absolute) - len(np.unique(absolute))
    )

    if len(nonzero) == 0:

        statistic = 0.0
        p_value = 1.0
        all_zero = True

    else:

        result = wilcoxon(
            differences,
            alternative="two-sided",
            zero_method="wilcox",
            correction=False,
            method="auto",
        )

        statistic = float(result.statistic)
        p_value = float(result.pvalue)
        all_zero = False

    require(
        math.isfinite(statistic)
        and statistic >= 0
        and math.isfinite(p_value)
        and 0 <= p_value <= 1,
        "Invalid Wilcoxon result."
    )

    return {
        "n_pairs": len(original),
        "n_nonzero": len(nonzero),
        "n_negative": negative,
        "n_positive": positive,
        "n_zero": zero,
        "tied_absolute_rank_duplicates": (
            tied_absolute_ranks
        ),
        "all_zero": all_zero,
        "delta_mean": float(np.mean(original)),
        "delta_median": float(np.median(original)),
        "wilcoxon_statistic": statistic,
        "p_raw": p_value,
    }


# 5. Task 6.6.4 - Holm multiple-comparison correction

def holm_adjust(p_values):

    p_values = np.asarray(
        p_values,
        dtype=np.float64,
    )

    n = len(p_values)

    order = np.argsort(
        p_values,
        kind="stable",
    )

    sorted_p = p_values[order]

    adjusted_sorted = np.maximum.accumulate(
        sorted_p * np.arange(n, 0, -1)
    )

    adjusted_sorted = np.clip(
        adjusted_sorted, 0, 1
    )

    adjusted = np.empty(n, dtype=np.float64)

    adjusted[order] = adjusted_sorted

    return adjusted


def apply_corrections(results):

    results = results.copy()

    results["p_holm_classifier"] = np.nan
    results["p_holm_global"] = np.nan

    # Primary correction:
    # 25 codec comparisons per classifier and metric.

    for _, group in results.groupby(
        ["metric", "classifier"],
        sort=True,
    ):

        require(
            len(group) == 25,
            "Incorrect classifier correction family."
        )

        results.loc[
            group.index,
            "p_holm_classifier",
        ] = holm_adjust(group["p_raw"])

    # Additional stricter correction:
    # 100 comparisons per metric.

    for _, group in results.groupby(
        "metric",
        sort=True,
    ):

        require(
            len(group) == 100,
            "Incorrect global correction family."
        )

        results.loc[
            group.index,
            "p_holm_global",
        ] = holm_adjust(group["p_raw"])

    results["significant_raw"] = (
        results["p_raw"] <= ALPHA
    )

    results["significant_holm_classifier"] = (
        results["p_holm_classifier"] <= ALPHA
    )

    results["significant_holm_global"] = (
        results["p_holm_global"] <= ALPHA
    )

    return results


# 6. Tasks 6.6.2 and 6.6.5 - Execute all tests

def calculate_tests(paired):

    records = []

    for (classifier, condition), group in paired.groupby(
        ["classifier", "condition"],
        sort=True,
    ):

        require(
            len(group) == 100
            and set(group["partition"]) == set(range(100)),
            "Incomplete statistical test group."
        )

        group = group.sort_values("partition")

        for metric in METRICS:

            row = {
                "classifier": classifier,
                "condition": condition,
                "metric": metric,
                "metric_role": (
                    "primary"
                    if metric == "macro_f1"
                    else "secondary"
                ),
            }

            row.update(
                run_wilcoxon(
                    group[f"delta_{metric}"]
                )
            )

            records.append(row)

    results = pd.DataFrame(records)

    require(
        len(results) == 200,
        "Incorrect statistical test count."
    )

    return apply_corrections(results)


# 7. Task 6.6.7 - Independent numerical validation

def validate_results(results):

    expected_keys = set(
        product(
            CLASSIFIERS,
            CODECS,
            METRICS,
        )
    )

    keys = [
        "classifier",
        "condition",
        "metric",
    ]

    actual_keys = set(
        results[keys].itertuples(
            index=False, name=None
        )
    )

    require(
        len(results) == 200
        and not results.duplicated(keys).any()
        and actual_keys == expected_keys,
        "Incorrect statistical result coverage."
    )

    # Independently reconstruct differences directly
    # from the original Task 5 evaluation CSV.

    source = load_results()

    pivots = {
        metric: source.pivot(
            index=["classifier", "partition"],
            columns="condition",
            values=column,
        )
        for metric, column in METRICS.items()
    }

    max_statistic_error = 0.0
    max_p_value_error = 0.0
    max_holm_error = 0.0

    for row in results.to_dict("records"):

        table = pivots[row["metric"]].loc[
            row["classifier"]
        ].sort_index()

        original = (
            table[row["condition"]].to_numpy()
            - table["clean"].to_numpy()
        )

        differences = np.round(
            original,
            RANK_DECIMALS,
        )

        nonzero = differences[
            differences != 0
        ]

        require(
            row["n_pairs"] == 100
            and row["n_nonzero"] == len(nonzero)
            and row["n_zero"] == int(
                np.sum(differences == 0)
            )
            and row["n_negative"] == int(
                np.sum(differences < 0)
            )
            and row["n_positive"] == int(
                np.sum(differences > 0)
            )
            and bool(row["all_zero"]) == (
                len(nonzero) == 0
            ),
            "Incorrect rank or direction counts."
        )

        require(
            math.isclose(
                row["delta_mean"],
                math.fsum(original.tolist()) / 100,
                rel_tol=0,
                abs_tol=TOLERANCE,
            )
            and math.isclose(
                row["delta_median"],
                float(np.median(original)),
                rel_tol=0,
                abs_tol=TOLERANCE,
            ),
            "Incorrect descriptive difference."
        )

        # Independently reconstruct the test statistic.

        if len(nonzero) == 0:

            expected_statistic = 0.0
            expected_p = 1.0

        else:

            ranks = rankdata(
                np.abs(nonzero),
                method="average",
            )

            positive_sum = ranks[
                nonzero > 0
            ].sum()

            negative_sum = ranks[
                nonzero < 0
            ].sum()

            expected_statistic = min(
                positive_sum,
                negative_sum,
            )

            expected_p = wilcoxon(
                differences,
                alternative="two-sided",
                zero_method="wilcox",
                correction=False,
                method="auto",
            ).pvalue

        statistic_error = abs(
            row["wilcoxon_statistic"]
            - expected_statistic
        )

        p_error = abs(
            row["p_raw"] - expected_p
        )

        require(
            statistic_error <= TOLERANCE
            and p_error <= TOLERANCE,
            "Wilcoxon reconstruction failed."
        )

        max_statistic_error = max(
            max_statistic_error,
            statistic_error,
        )

        max_p_value_error = max(
            max_p_value_error,
            p_error,
        )

    # Independently verify Holm using a scalar loop,
    # rather than the vectorized production calculation.

    correction_settings = [
        (
            ["metric", "classifier"],
            "p_holm_classifier",
        ),
        (
            ["metric"],
            "p_holm_global",
        ),
    ]

    correction_values_checked = 0

    for grouping, column in correction_settings:

        for _, group in results.groupby(grouping):

            ordered = group.sort_values("p_raw")

            previous = 0.0
            n = len(ordered)

            for i, row in enumerate(
                ordered.to_dict("records")
            ):

                expected = min(
                    1.0,
                    max(
                        previous,
                        (n - i) * row["p_raw"],
                    ),
                )

                difference = abs(
                    row[column] - expected
                )

                require(
                    difference <= TOLERANCE,
                    "Incorrect Holm adjustment."
                )

                require(
                    0 <= row[column] <= 1
                    and row[column] + TOLERANCE
                    >= row["p_raw"],
                    "Invalid adjusted p-value."
                )

                previous = expected

                max_holm_error = max(
                    max_holm_error,
                    difference,
                )

                correction_values_checked += 1

    for p_column, flag_column in [
        ("p_raw", "significant_raw"),
        (
            "p_holm_classifier",
            "significant_holm_classifier",
        ),
        (
            "p_holm_global",
            "significant_holm_global",
        ),
    ]:

        require(
            results[flag_column].eq(
                results[p_column] <= ALPHA
            ).all(),
            "Incorrect significance flags."
        )

    require(
        (
            results["p_holm_global"] + TOLERANCE
            >= results["p_holm_classifier"]
        ).all(),
        "Global correction is unexpectedly less strict."
    )

    return {
        "statistical_tests_checked": len(results),
        "primary_tests_checked": 100,
        "secondary_tests_checked": 100,
        "holm_adjustments_checked": (
            correction_values_checked
        ),
        "maximum_statistic_error": max_statistic_error,
        "maximum_p_value_error": max_p_value_error,
        "maximum_holm_error": max_holm_error,
        "discrepancies": 0,
    }


# 8. Consolidated execution

def main():

    print("TASK 6.6 - STATISTICAL SIGNIFICANCE")
    print("=" * 65)

    source_hashes = verify_inputs()

    paired = load_pairs()

    print("6.6.1 - Statistical hypotheses: DEFINED")
    print("Codec comparison records:", len(paired))
    print("Identity control: VERIFIED AND EXCLUDED")

    results = calculate_tests(paired)

    print("6.6.2 - Wilcoxon tests: PASSED")
    print("6.6.3 - Zero differences and ties: PASSED")
    print("6.6.4 - Holm corrections: PASSED")
    print("6.6.5 - Secondary accuracy tests: PASSED")

    temporary = OUTPUT.with_suffix(".csv.tmp")

    try:

        results.to_csv(
            temporary,
            index=False,
            float_format="%.17g",
        )

        saved = pd.read_csv(
            temporary,
            float_precision="round_trip",
        )

        validation = validate_results(saved)

        for path, expected_hash in source_hashes.items():

            require(
                sha256(path) == expected_hash,
                f"Input file changed: {path.name}"
            )

        temporary.replace(OUTPUT)

    finally:

        temporary.unlink(missing_ok=True)

    print("6.6.6 - Statistical results export: PASSED")
    print("6.6.7 - Independent validation: PASSED")

    summary = {}

    for metric, group in saved.groupby("metric"):

        summary[metric] = {
            "tests": len(group),
            "significant_raw": int(
                group["significant_raw"].sum()
            ),
            "significant_holm_classifier": int(
                group["significant_holm_classifier"].sum()
            ),
            "significant_holm_global": int(
                group["significant_holm_global"].sum()
            ),
            "all_zero_tests": int(
                group["all_zero"].sum()
            ),
        }

    report = {
        "task": "6.6",
        "status": "PASSED",
        "activities": {
            f"6.6.{i}": "PASSED"
            for i in range(1, 9)
        },
        "primary_metric": "macro_f1",
        "secondary_metric": "accuracy",
        "statistical_test": "wilcoxon_signed_rank",
        "null_hypothesis": (
            "Paired differences are symmetric about zero."
        ),
        "alternative_hypothesis": "two-sided",
        "alpha": ALPHA,
        "zero_method": "wilcox",
        "continuity_correction": False,
        "p_value_method": "auto",
        "rank_input_rounding_decimals": RANK_DECIMALS,
        "all_zero_convention": {
            "statistic": 0.0,
            "p_value": 1.0,
        },
        "multiple_comparison_method": "Holm",
        "primary_correction_family": (
            "25 codec comparisons per classifier per metric"
        ),
        "additional_correction_family": (
            "100 codec comparisons per metric"
        ),
        "identity_excluded": True,
        "clean_self_comparisons_excluded": True,
        "numerical_tolerance": TOLERANCE,
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "summary": summary,
        "validation": validation,
        "limitations": [
            LIMITATION,
            (
                "The signed-rank test assumes symmetric "
                "paired differences for its usual "
                "location-shift interpretation."
            ),
            (
                "Statistical significance does not "
                "establish practical importance."
            ),
        ],
        "source_files_unchanged": True,
        "input_sha256": {
            path.relative_to(ROOT).as_posix(): checksum
            for path, checksum in source_hashes.items()
        },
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

    print("6.6.8 - Methodological limitations: DOCUMENTED")

    print("\nFINAL VALIDATION")
    print("=" * 65)

    for key, value in validation.items():

        print(f"{key}: {value}")

    print("\nSIGNIFICANCE SUMMARY")

    for metric, counts in summary.items():

        print(f"\n{metric.upper()}")

        for key, value in counts.items():

            print(f"{key}: {value}")

    print("\nPRIMARY METRIC - PER CLASSIFIER")

    primary = saved.loc[
        saved["metric"] == "macro_f1"
    ]

    classifier_summary = primary.groupby(
        "classifier"
    ).agg(
        tests=("condition", "size"),
        significant_raw=(
            "significant_raw", "sum"
        ),
        significant_holm_classifier=(
            "significant_holm_classifier", "sum"
        ),
        significant_holm_global=(
            "significant_holm_global", "sum"
        ),
    )

    print(classifier_summary.to_string())

    print("\nSource files unchanged: Yes")
    print("Model training performed: No")

    print("\nGENERATED FILES")
    print(OUTPUT.relative_to(ROOT))
    print(REPORT.relative_to(ROOT))

    print("\nTASK 6.6: PASSED")


if __name__ == "__main__":
    main()
