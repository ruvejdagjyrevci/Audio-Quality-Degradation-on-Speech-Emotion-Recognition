# Task 7.6 - Statistical significance analysis

import itertools

import numpy as np
import pandas as pd

from t7_01_analysis_configuration import (
    ROOT,
    TASK6,
    FIGURES,
    FIGURE_DPI,
    VALIDATION,
    DOCUMENTATION,
    CLASSIFIERS,
    CLASSIFIER_COLORS,
    CLASSIFIER_MARKERS,
    CODECS,
    CODEC_GROUPS,
    CONDITION_LABELS,
    TOLERANCE,
    REPORT as PREPARATION_REPORT,
    require,
    sha256,
    read_json,
    write_json,
    relative,
)

from t7_04_performance_analysis import (
    load_inputs,
    read_csv,
    save_table,
    PAIRED_DIFFERENCES,
)

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch


# 1. Project configuration

CATEGORY = "statistical_significance"

STATISTICS = (
    TASK6 / "results/statistical_significance.csv"
)

STATISTICAL_REPORT = (
    TASK6 / "validation/statistical_significance_verification.json"
)

REPORT = VALIDATION / "statistical_analysis_verification.json"

FINDINGS = DOCUMENTATION / "statistical_analysis_findings.md"

METRICS = {
    "macro_f1": "Macro-F1",
    "accuracy": "Accuracy",
}

ALPHA = 0.05

RANK_DECIMALS = 12

KEYS = ["classifier", "condition", "metric"]

CORRECTIONS = {
    "p_raw": "Unadjusted",
    "p_holm_classifier": "Holm within classifier",
    "p_holm_global": "Holm across classifiers",
}

SIGNIFICANCE_COLUMNS = {
    "p_raw": "significant_raw",
    "p_holm_classifier": "significant_holm_classifier",
    "p_holm_global": "significant_holm_global",
}


# 2. PNG figure exports are generated and verified

def export(fig, name, caption, inventory):

    path = FIGURES / CATEGORY / f"{name}.png"

    require(
        path.parent.is_dir(),
        f"Missing figure directory: {path.parent}"
    )

    fig.savefig(
        path,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    with path.open("rb") as file:
        signature = file.read(8)

    require(
        signature == b"\x89PNG\r\n\x1a\n"
        and path.stat().st_size > 0,
        f"Invalid PNG export: {path.name}"
    )

    filename = relative(path)

    inventory.append({
        "figure": name,
        "caption": caption,
        "files": [filename],
        "sha256": {
            filename: sha256(path)
        },
    })

    plt.close(fig)

    print(f"Generated: {name} [PNG]")


# 3. Statistical inputs are loaded and verified

def normalize_boolean(value):

    normalized = str(value).strip().lower()

    require(
        normalized in ("true", "false", "1", "0"),
        f"Invalid significance indicator: {value}"
    )

    return normalized in ("true", "1")


def load_statistical_inputs():

    _, combined, hashes, verification = load_inputs()

    preparation = read_json(PREPARATION_REPORT)

    for path in [
        STATISTICS,
        STATISTICAL_REPORT,
    ]:

        checksum = sha256(path)

        require(
            checksum
            == preparation["input_sha256"][relative(path)],
            f"Source checksum mismatch: {path.name}"
        )

        hashes[relative(path)] = checksum

    statistical_report = read_json(STATISTICAL_REPORT)

    require(
        statistical_report["status"] == "PASSED",
        "Task 6 statistical verification did not pass."
    )

    require(
        statistical_report["output_sha256"]
        == hashes[relative(STATISTICS)],
        "Statistical output checksum mismatch."
    )

    data = read_csv(STATISTICS)

    paired = read_csv(PAIRED_DIFFERENCES)

    require(
        len(data) == 200
        and not data.duplicated(KEYS).any(),
        "Incorrect statistical comparison inventory."
    )

    expected_keys = set(
        itertools.product(
            CLASSIFIERS,
            CODECS,
            METRICS,
        )
    )

    actual_keys = set(
        data[KEYS].itertuples(
            index=False,
            name=None,
        )
    )

    require(
        actual_keys == expected_keys,
        "Incomplete statistical comparison coverage."
    )

    require(
        not data["condition"].isin(
            ["clean", "identity"]
        ).any(),
        "Control conditions included in significance tests."
    )

    for p_column, flag_column in SIGNIFICANCE_COLUMNS.items():

        values = data[p_column].to_numpy(dtype=float)

        require(
            np.isfinite(values).all()
            and (values >= 0).all()
            and (values <= 1).all(),
            f"Invalid p-values: {p_column}"
        )

        data[flag_column] = data[flag_column].map(
            normalize_boolean
        )

        require(
            np.array_equal(
                data[flag_column].to_numpy(),
                values <= ALPHA,
            ),
            f"Incorrect significance flags: {flag_column}"
        )

    print("Statistical comparisons: 200/200 VERIFIED")
    print("Primary macro-F1 comparisons: 100")
    print("Secondary accuracy comparisons: 100")
    print("Significance indicators: VERIFIED")

    return data, paired, combined, hashes, verification


# 4. Existing Holm corrections are independently verified

def calculate_holm(p_values):

    values = np.asarray(
        p_values,
        dtype=np.float64,
    )

    order = np.argsort(
        values,
        kind="stable",
    )

    ordered = values[order]

    multipliers = (
        len(values) - np.arange(len(values))
    )

    adjusted = np.minimum(
        np.maximum.accumulate(
            ordered * multipliers
        ),
        1.0,
    )

    result = np.empty_like(adjusted)

    result[order] = adjusted

    return result


def verify_holm(data):

    maximum_error = 0.0
    checks = 0

    families = [
        (
            ["metric", "classifier"],
            "p_holm_classifier",
            25,
        ),
        (
            ["metric"],
            "p_holm_global",
            100,
        ),
    ]

    for group_keys, column, expected_count in families:

        for key, group in data.groupby(group_keys):

            require(
                len(group) == expected_count,
                f"Incorrect correction family: {key}"
            )

            expected = calculate_holm(
                group["p_raw"]
            )

            stored = group[column].to_numpy(dtype=float)

            error = float(
                np.max(
                    np.abs(expected - stored)
                )
            )

            require(
                np.allclose(
                    expected,
                    stored,
                    atol=1e-300,
                    rtol=1e-12,
                ),
                f"Holm adjustment mismatch: {key}"
            )

            maximum_error = max(
                maximum_error,
                error,
            )

            checks += len(group)

    require(
        checks == 400,
        "Incorrect number of verified Holm adjustments."
    )

    print("Holm adjustments: 400/400 VERIFIED")
    print("Maximum Holm reconstruction error:", maximum_error)

    return maximum_error, checks


# 5. Statistical results and performance differences are combined

def build_analysis_data(data, paired, combined):

    records = []

    maximum_error = 0.0

    paired_groups = {
        key: group
        for key, group in paired.groupby(
            ["classifier", "condition"]
        )
    }

    aggregated = combined.set_index(
        ["classifier", "condition"]
    )

    for row in data.to_dict("records"):

        classifier = row["classifier"]
        condition = row["condition"]
        metric = row["metric"]

        key = (classifier, condition)

        group = paired_groups[key]

        values = group[
            f"delta_{metric}"
        ].to_numpy(dtype=np.float64)

        require(
            len(values) == 100
            and np.isfinite(values).all(),
            f"Invalid paired differences: {key}, {metric}"
        )

        mean = float(np.mean(values))
        median = float(np.median(values))

        deviation = float(
            np.std(values, ddof=1)
        )

        lower, upper = np.percentile(
            values,
            [2.5, 97.5],
            method="linear",
        )

        stored = aggregated.loc[key]

        comparisons = [
            (mean, row["delta_mean"]),
            (median, row["delta_median"]),
            (mean, stored[f"delta_{metric}_mean"]),
            (deviation, stored[f"delta_{metric}_std"]),
            (lower, stored[f"delta_{metric}_p025"]),
            (upper, stored[f"delta_{metric}_p975"]),
        ]

        for calculated, saved in comparisons:

            error = abs(
                float(calculated) - float(saved)
            )

            require(
                np.isfinite(error)
                and error <= TOLERANCE,
                f"Paired statistic mismatch: "
                f"{key}, {metric}"
            )

            maximum_error = max(
                maximum_error,
                error,
            )

        # 5.1 Rounded differences reproduce the Wilcoxon sign counts

        rounded = np.round(
            values,
            RANK_DECIMALS,
        )

        n_negative = int(
            np.sum(rounded < 0)
        )

        n_positive = int(
            np.sum(rounded > 0)
        )

        n_zero = int(
            np.sum(rounded == 0)
        )

        require(
            n_negative == int(row["n_negative"])
            and n_positive == int(row["n_positive"])
            and n_zero == int(row["n_zero"])
            and n_negative + n_positive
                == int(row["n_nonzero"]),
            f"Wilcoxon sign-count mismatch: "
            f"{key}, {metric}"
        )

        row.update({
            "n_partitions": 100,
            "delta_std": deviation,
            "delta_p025": float(lower),
            "delta_p975": float(upper),
            "mean_loss": -mean,
            "median_loss": -median,
            "absolute_mean_difference": abs(mean),
            "mean_difference_direction": (
                "deterioration"
                if mean < -TOLERANCE
                else "improvement"
                if mean > TOLERANCE
                else "unchanged"
            ),
        })

        records.append(row)

    analysis = pd.DataFrame(records)

    require(
        len(analysis) == 200,
        "Incorrect consolidated statistical coverage."
    )

    print("Paired statistical summaries: 200/200 VERIFIED")
    print("Wilcoxon sign counts: VERIFIED")
    print("Maximum paired summary error:", maximum_error)

    return analysis, maximum_error


# 6. Task 7.6.1 - Visualize paired performance differences

def visualize_paired_differences(data, inventory):

    positions = np.arange(len(CODECS))

    for metric, label in METRICS.items():

        subset = data.loc[
            data["metric"] == metric
        ]

        maximum = float(
            np.abs(
                subset[
                    [
                        "delta_mean",
                        "delta_p025",
                        "delta_p975",
                    ]
                ].to_numpy()
            ).max() * 100
        )

        limit = max(
            5,
            np.ceil(maximum / 5) * 5 + 2,
        )

        fig, axes = plt.subplots(
            2, 2,
            figsize=(14, 14),
            sharex=True,
            sharey=True,
            layout="constrained",
        )

        for ax, classifier in zip(
            axes.flat,
            CLASSIFIERS,
        ):

            group = subset.loc[
                subset["classifier"] == classifier
            ].set_index("condition").loc[CODECS]

            means = (
                group["delta_mean"].to_numpy()
                * 100
            )

            lower = (
                group["delta_p025"].to_numpy()
                * 100
            )

            upper = (
                group["delta_p975"].to_numpy()
                * 100
            )

            require(
                (lower <= upper).all(),
                f"Invalid paired intervals: {classifier}"
            )

            color = CLASSIFIER_COLORS[classifier]

            ax.hlines(
                positions,
                lower,
                upper,
                color=color,
                linewidth=1.6,
                alpha=0.8,
            )

            ax.scatter(
                means,
                positions,
                color=color,
                marker=CLASSIFIER_MARKERS[classifier],
                s=30,
                edgecolors="white",
                linewidth=0.5,
                zorder=4,
                label="Mean paired difference",
            )

            ax.axvline(
                0,
                color="#444444",
                linestyle="--",
                linewidth=1.2,
                label="No difference",
            )

            ax.set_yticks(
                positions,
                [
                    CONDITION_LABELS[condition]
                    for condition in CODECS
                ],
            )

            ax.set_ylim(
                len(CODECS) - 0.5,
                -0.5,
            )

            ax.set_xlim(-limit, limit)

            ax.set_title(classifier)
            ax.set_xlabel(
                f"Change in {label} (pp)"
            )

            ax.grid(axis="x", alpha=0.3)
            ax.legend(loc="lower left")

        fig.suptitle(
            f"Paired {label} differences relative to clean speech",
            fontsize=16,
            fontweight="bold",
        )

        fig.supxlabel(
            "Horizontal lines: empirical 2.5th-97.5th "
            "percentile intervals across 100 partitions. "
            "Negative values indicate deterioration.",
            fontsize=10,
        )

        export(
            fig,
            f"paired_{metric}_differences",
            f"Mean paired {label} differences and empirical "
            "percentile intervals across the 100 frozen "
            "partitions. Intervals describe observed "
            "variability, not confidence intervals.",
            inventory,
        )

    print("\n7.6.1 - Visualize paired performance differences: PASSED")


# 7. Task 7.6.2 - Visualize statistical significance

def format_p_value(value):

    if value == 0:
        return "0"

    if value < 0.001:
        return f"{value:.1e}"

    return f"{value:.4f}"


def visualize_significance(data, inventory):

    cmap = ListedColormap([
        "#E5E7EB",
        "#0072B2",
    ])

    norm = BoundaryNorm(
        [-0.5, 0.5, 1.5],
        cmap.N,
    )

    for metric, label in METRICS.items():

        subset = data.loc[
            data["metric"] == metric
        ]

        fig, axes = plt.subplots(
            1, 3,
            figsize=(16, 11),
            sharey=True,
            layout="constrained",
        )

        for ax, (column, title) in zip(
            axes,
            CORRECTIONS.items(),
        ):

            matrix = subset.pivot(
                index="condition",
                columns="classifier",
                values=column,
            ).loc[CODECS, CLASSIFIERS]

            values = matrix.to_numpy(dtype=float)

            flags = values <= ALPHA

            require(
                values.shape == (25, 4),
                f"Invalid significance matrix: {column}"
            )

            ax.imshow(
                flags.astype(int),
                cmap=cmap,
                norm=norm,
                aspect="auto",
                interpolation="nearest",
            )

            for i in range(len(CODECS)):

                for j in range(len(CLASSIFIERS)):

                    ax.text(
                        j,
                        i,
                        format_p_value(values[i, j]),
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color=(
                            "white"
                            if flags[i, j]
                            else "#222222"
                        ),
                    )

            ax.set_xticks(
                np.arange(len(CLASSIFIERS)),
                ["SVM", "MLP", "Random\nForest", "k-NN"],
            )

            ax.set_yticks(
                np.arange(len(CODECS)),
                [
                    CONDITION_LABELS[condition]
                    for condition in CODECS
                ],
            )

            ax.set_title(
                f"{title}\n"
                f"{int(flags.sum())}/100 significant",
                pad=12,
            )

            ax.tick_params(
                axis="both",
                length=0,
            )

            for spine in ax.spines.values():
                spine.set_visible(False)

            boundary = -0.5

            for conditions in CODEC_GROUPS.values():

                boundary += len(conditions)

                if boundary < len(CODECS) - 0.5:

                    ax.axhline(
                        boundary,
                        color="white",
                        linewidth=1,
                    )

        fig.suptitle(
            f"{label}: statistical significance of codec effects",
            fontsize=16,
            fontweight="bold",
        )

        fig.legend(
            handles=[
                Patch(
                    facecolor="#0072B2",
                    label="Significant (p <= 0.05)",
                ),
                Patch(
                    facecolor="#E5E7EB",
                    label="Not significant",
                ),
            ],
            loc="outside lower center",
            ncols=2,
        )

        export(
            fig,
            f"{metric}_statistical_significance_heatmaps",
            f"Raw and Holm-adjusted {label} p-values "
            "from paired Wilcoxon signed-rank tests. "
            "Classifier-wise correction covers 25 codec "
            "comparisons; global correction covers 100 "
            "comparisons separately for each metric.",
            inventory,
        )

    print("\n7.6.2 - Visualize statistical significance: PASSED")


# 8. Statistical significance and performance-loss magnitude are compared

def visualize_effect_magnitude(data, inventory):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 6),
        layout="constrained",
    )

    for ax, (metric, label) in zip(
        axes,
        METRICS.items(),
    ):

        subset = data.loc[
            data["metric"] == metric
        ]

        for classifier in CLASSIFIERS:

            group = subset.loc[
                subset["classifier"] == classifier
            ]

            losses = (
                group["mean_loss"].to_numpy()
                * 100
            )

            p_values = group[
                "p_holm_global"
            ].to_numpy(dtype=float)

            # 8.1 A positive plotting floor prevents log(0)

            significance = -np.log10(
                np.maximum(
                    p_values,
                    1e-300,
                )
            )

            ax.scatter(
                losses,
                significance,
                color=CLASSIFIER_COLORS[classifier],
                marker=CLASSIFIER_MARKERS[classifier],
                s=48,
                alpha=0.8,
                edgecolors="white",
                linewidth=0.5,
                label=classifier,
            )

        ax.axhline(
            -np.log10(ALPHA),
            color="#555555",
            linestyle="--",
            linewidth=1.3,
            label="Significance threshold",
        )

        ax.axvline(
            0,
            color="#888888",
            linestyle=":",
            linewidth=1,
        )

        ax.set_title(label)

        ax.set_xlabel(
            f"Mean {label} loss (pp)"
        )

        ax.set_ylabel(
            "-log10(global Holm-adjusted p-value)"
        )

        ax.grid(alpha=0.3)
        ax.legend(loc="best")

    fig.suptitle(
        "Performance-loss magnitude and statistical significance",
        fontsize=15,
        fontweight="bold",
    )

    export(
        fig,
        "performance_loss_vs_statistical_significance",
        "Mean paired performance loss compared with "
        "globally Holm-adjusted p-values. Each point "
        "represents one classifier-codec comparison. "
        "Statistical significance does not establish "
        "practical importance.",
        inventory,
    )


# 9. Statistical significance summaries are calculated

def summarize_significance(data):

    def summarize(group):

        significant = group.loc[
            group["significant_holm_global"]
        ]

        non_significant = group.loc[
            ~group["significant_holm_global"]
        ]

        return {
            "comparisons": len(group),
            "significant_raw": int(
                group["significant_raw"].sum()
            ),
            "significant_holm_classifier": int(
                group["significant_holm_classifier"].sum()
            ),
            "significant_holm_global": int(
                group["significant_holm_global"].sum()
            ),
            "not_significant_holm_global": len(
                non_significant
            ),
            "globally_significant_negative_mean": int(
                (
                    significant["mean_difference_direction"]
                    == "deterioration"
                ).sum()
            ),
            "globally_significant_positive_mean": int(
                (
                    significant["mean_difference_direction"]
                    == "improvement"
                ).sum()
            ),
            "globally_significant_unchanged_mean": int(
                (
                    significant["mean_difference_direction"]
                    == "unchanged"
                ).sum()
            ),
            "mean_loss_significant": (
                float(significant["mean_loss"].mean())
                if len(significant)
                else None
            ),
            "mean_loss_not_significant": (
                float(non_significant["mean_loss"].mean())
                if len(non_significant)
                else None
            ),
            "minimum_absolute_significant_difference": (
                float(
                    significant[
                        "absolute_mean_difference"
                    ].min()
                )
                if len(significant)
                else None
            ),
            "maximum_absolute_nonsignificant_difference": (
                float(
                    non_significant[
                        "absolute_mean_difference"
                    ].max()
                )
                if len(non_significant)
                else None
            ),
        }

    classifier_rows = []

    metric_rows = []

    for metric in METRICS:

        subset = data.loc[
            data["metric"] == metric
        ]

        metric_rows.append({
            "metric": metric,
            **summarize(subset),
        })

        for classifier in CLASSIFIERS:

            group = subset.loc[
                subset["classifier"] == classifier
            ]

            classifier_rows.append({
                "metric": metric,
                "classifier": classifier,
                **summarize(group),
            })

    classifier_summary = pd.DataFrame(
        classifier_rows
    )

    metric_summary = pd.DataFrame(
        metric_rows
    )

    require(
        len(classifier_summary) == 8
        and len(metric_summary) == 2,
        "Incorrect statistical summary coverage."
    )

    require(
        (classifier_summary["comparisons"] == 25).all()
        and (metric_summary["comparisons"] == 100).all(),
        "Incorrect statistical comparison counts."
    )

    return classifier_summary, metric_summary


# 10. Previously established significance totals are verified

def verify_summary(classifier_summary, metric_summary):

    expected = {
        "macro_f1": (93, 91, 90),
        "accuracy": (93, 93, 93),
    }

    for metric, counts in expected.items():

        row = metric_summary.loc[
            metric_summary["metric"] == metric
        ].iloc[0]

        observed = (
            int(row["significant_raw"]),
            int(row["significant_holm_classifier"]),
            int(row["significant_holm_global"]),
        )

        require(
            observed == counts,
            f"Task 6 significance totals differ: {metric}"
        )

    expected_primary = {
        "SVM": (25, 25, 25),
        "MLP": (25, 25, 25),
        "Random Forest": (25, 25, 24),
        "k-NN": (18, 16, 16),
    }

    primary = classifier_summary.loc[
        classifier_summary["metric"] == "macro_f1"
    ]

    for classifier, counts in expected_primary.items():

        row = primary.loc[
            primary["classifier"] == classifier
        ].iloc[0]

        observed = (
            int(row["significant_raw"]),
            int(row["significant_holm_classifier"]),
            int(row["significant_holm_global"]),
        )

        require(
            observed == counts,
            f"Task 6 classifier significance mismatch: "
            f"{classifier}"
        )

    print("Previously established significance totals: VERIFIED")


# 11. Task 7.6.3 - Interpret statistical findings

def document_findings(
    data,
    classifier_summary,
    metric_summary,
):

    lines = [
        "# Task 7.6 - Statistical Analysis Findings",
        "",
        "## 1. Analytical scope",
        "",
        "The existing paired Wilcoxon signed-rank test "
        "results were analyzed for four classifiers and "
        "25 codec conditions.",
        "",
        "A total of 200 statistical comparisons were "
        "examined: 100 for macro-F1 and 100 for accuracy.",
        "",
        "Each comparison was based on paired performance "
        "differences across 100 frozen partitions.",
        "",
        "The significance threshold was 0.05. "
        "Holm adjustment was performed within each "
        "classifier and additionally across all classifiers, "
        "separately for each metric.",
        "",
        "## 2. Overall statistical significance",
        "",
        "| Metric | Comparisons | Raw | "
        "Holm within classifier | Global Holm |",
        "|---|---:|---:|---:|---:|",
    ]

    for row in metric_summary.to_dict("records"):

        lines.append(
            f"| {METRICS[row['metric']]} "
            f"| {row['comparisons']} "
            f"| {row['significant_raw']} "
            f"| {row['significant_holm_classifier']} "
            f"| {row['significant_holm_global']} |"
        )

    lines.extend([
        "",
        "## 3. Classifier-specific significance",
        "",
        "| Metric | Classifier | Raw | "
        "Holm within classifier | Global Holm |",
        "|---|---|---:|---:|---:|",
    ])

    for row in classifier_summary.to_dict("records"):

        lines.append(
            f"| {METRICS[row['metric']]} "
            f"| {row['classifier']} "
            f"| {row['significant_raw']} "
            f"| {row['significant_holm_classifier']} "
            f"| {row['significant_holm_global']} |"
        )

    lines.extend([
        "",
        "## 4. Statistical significance and practical relevance",
        "",
        "Adjusted p-values were interpreted together with "
        "the magnitude and direction of the paired "
        "performance differences.",
        "",
    ])

    for metric, label in METRICS.items():

        subset = data.loc[
            data["metric"] == metric
        ]

        significant = subset.loc[
            subset["significant_holm_global"]
        ]

        non_significant = subset.loc[
            ~subset["significant_holm_global"]
        ]

        worst = subset.loc[
            subset["mean_loss"].idxmax()
        ]

        lines.extend([
            f"### {label}",
            "",
            f"- Globally significant comparisons: "
            f"{len(significant)}/100.",
            "",
            f"- Comparisons not significant after global "
            f"Holm correction: {len(non_significant)}/100.",
            "",
            f"- Largest mean loss: "
            f"{worst['mean_loss'] * 100:.4f} percentage points "
            f"for {worst['classifier']} under "
            f"{CONDITION_LABELS[worst['condition']]}.",
            "",
            f"- Corresponding globally adjusted p-value: "
            f"{worst['p_holm_global']:.6g}.",
            "",
        ])

        if len(significant):

            smallest = significant.loc[
                significant[
                    "absolute_mean_difference"
                ].idxmin()
            ]

            lines.extend([
                f"- Smallest absolute mean difference "
                f"among globally significant comparisons: "
                f"{smallest['absolute_mean_difference'] * 100:.4f} "
                f"percentage points for "
                f"{smallest['classifier']} under "
                f"{CONDITION_LABELS[smallest['condition']]}.",
                "",
                f"- Corresponding adjusted p-value: "
                f"{smallest['p_holm_global']:.6g}.",
                "",
            ])

        if len(non_significant):

            largest = non_significant.loc[
                non_significant[
                    "absolute_mean_difference"
                ].idxmax()
            ]

            lines.extend([
                f"- Largest absolute mean difference among "
                f"comparisons not significant after global "
                f"Holm correction: "
                f"{largest['absolute_mean_difference'] * 100:.4f} "
                f"percentage points for "
                f"{largest['classifier']} under "
                f"{CONDITION_LABELS[largest['condition']]}.",
                "",
                f"- Corresponding adjusted p-value: "
                f"{largest['p_holm_global']:.6g}.",
                "",
            ])

    lines.extend([
        "## 5. Direction of significant comparisons",
        "",
        "| Metric | Negative mean difference | "
        "Positive mean difference | Unchanged mean |",
        "|---|---:|---:|---:|",
    ])

    for row in metric_summary.to_dict("records"):

        lines.append(
            f"| {METRICS[row['metric']]} "
            f"| {row['globally_significant_negative_mean']} "
            f"| {row['globally_significant_positive_mean']} "
            f"| {row['globally_significant_unchanged_mean']} |"
        )

    lines.extend([
        "",
        "The direction was determined from the mean "
        "paired difference. The Wilcoxon tests were "
        "two-sided; the sign of the mean difference "
        "provides descriptive context rather than "
        "a separate directional hypothesis test.",
        "",
        "## 6. Scientific interpretation",
        "",
        "The observed differences remained statistically "
        "significant for most classifier-codec combinations "
        "after adjustment for multiple comparisons.",
        "",
        "The lower number of statistically significant "
        "comparisons observed for k-NN does not independently "
        "establish greater robustness. Robustness must be "
        "assessed from the magnitude of the observed "
        "performance losses and relative retention.",
        "",
        "A statistically significant result does not imply "
        "that the associated difference is operationally "
        "important. Conversely, a non-significant result "
        "does not establish equivalence or absence of "
        "a degradation effect.",
        "",
        "## 7. Methodological limitations",
        "",
        "- The 100 frozen partitions were generated from "
        "the same corpus and contain overlapping observations.",
        "- Partition-level differences cannot be treated "
        "as fully independent replications.",
        "- Consequently, the nominal Wilcoxon p-values "
        "must be interpreted as exploratory evidence.",
        "- Holm adjustment addresses multiple comparisons "
        "but does not resolve dependence between partition "
        "observations.",
        "- Empirical percentile intervals describe observed "
        "partition variability and are not confidence "
        "intervals for the population mean.",
        "- No universal threshold for practically important "
        "performance loss was imposed.",
        "- Statistical significance was not interpreted "
        "as a standardized effect-size measure.",
        "- No additional hypothesis tests were performed.",
        "- No classifier training or feature extraction "
        "was performed.",
    ])

    FINDINGS.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    require(
        FINDINGS.stat().st_size > 0,
        "Statistical findings documentation export failed."
    )

    print("\n7.6.3 - Interpret statistical findings: PASSED")


# 12. Final validation and execution

def main():

    print("TASK 7.6 - STATISTICAL SIGNIFICANCE ANALYSIS")
    print("=" * 70)

    data, paired, combined, hashes, verification = (
        load_statistical_inputs()
    )

    holm_error, holm_checks = verify_holm(data)

    analysis, maximum_error = build_analysis_data(
        data,
        paired,
        combined,
    )

    classifier_summary, metric_summary = (
        summarize_significance(analysis)
    )

    verify_summary(
        classifier_summary,
        metric_summary,
    )

    inventory = []

    # 12.1 Paired performance differences are visualized

    visualize_paired_differences(
        analysis,
        inventory,
    )

    # 12.2 Statistical significance is visualized

    visualize_significance(
        analysis,
        inventory,
    )

    # 12.3 Statistical and practical relevance are assessed

    visualize_effect_magnitude(
        analysis,
        inventory,
    )

    document_findings(
        analysis,
        classifier_summary,
        metric_summary,
    )

    # 12.4 Analytical tables are exported

    tables = [
        save_table(
            analysis,
            "statistical_effect_magnitude.csv",
        ),
        save_table(
            classifier_summary,
            "classifier_significance_summary.csv",
        ),
        save_table(
            metric_summary,
            "overall_significance_summary.csv",
        ),
    ]

    # 12.5 Generated outputs are verified

    figure_files = [
        filename
        for figure in inventory
        for filename in figure["files"]
    ]

    require(
        len(inventory) == 5
        and len(figure_files)
            == len(set(figure_files))
            == 5,
        "Incorrect figure inventory."
    )

    require(
        all(
            filename.endswith(".png")
            for filename in figure_files
        ),
        "Unexpected figure export format."
    )

    require(
        len(set(tables)) == 3,
        "Incorrect analytical table inventory."
    )

    for figure in inventory:

        for name, checksum in figure["sha256"].items():

            require(
                sha256(ROOT / name) == checksum,
                f"Figure export changed: {name}"
            )

    for name, checksum in hashes.items():

        require(
            sha256(ROOT / name) == checksum,
            f"Source artifact changed: {name}"
        )

    # 12.6 The verification report is generated

    report = {
        "task": "7.6",
        "status": "PASSED",
        "activities": {
            "7.6.1": "PASSED",
            "7.6.2": "PASSED",
            "7.6.3": "PASSED",
        },
        "primary_metric": "macro_f1",
        "secondary_metric": "accuracy",
        "statistical_test": "wilcoxon_signed_rank",
        "alternative_hypothesis": "two_sided",
        "significance_alpha": ALPHA,
        "statistical_comparisons_verified": len(analysis),
        "primary_comparisons": 100,
        "secondary_comparisons": 100,
        "partitions_per_comparison": 100,
        "holm_adjustments_verified": holm_checks,
        "classifier_correction_family_size": 25,
        "global_correction_family_size": 100,
        "maximum_holm_reconstruction_error": holm_error,
        "maximum_paired_summary_error": maximum_error,
        "rank_input_rounding_decimals": RANK_DECIMALS,
        "numerical_tolerance": TOLERANCE,
        "difference_definition": "condition_minus_clean",
        "loss_definition": "clean_minus_condition",
        "percentiles": [2.5, 97.5],
        "interval_type": "empirical_percentile_interval",
        "percentile_method": "linear",
        "figure_formats": ["png"],
        "figure_dpi": FIGURE_DPI,
        "figures_generated": len(inventory),
        "figure_exports": len(figure_files),
        "figure_inventory": inventory,
        "tables": {
            name: sha256(ROOT / name)
            for name in tables
        },
        "documentation": relative(FINDINGS),
        "documentation_sha256": sha256(FINDINGS),
        "input_sha256": hashes,
        "input_verification": verification,
        "source_files_unchanged": True,
        "new_hypothesis_tests_performed": False,
        "model_training_performed": False,
        "feature_extraction_performed": False,
        "discrepancies": 0,
        "limitations": [
            "Repeated partition dependence limits "
            "inferential interpretation.",
            "Holm correction does not eliminate dependence "
            "between partition observations.",
            "Empirical percentile intervals are not "
            "confidence intervals.",
            "Statistical significance does not establish "
            "practical importance.",
            "Non-significance does not establish equivalence.",
        ],
    }

    write_json(REPORT, report)

    # 12.7 Principal numerical findings are displayed

    summary_columns = [
        "metric",
        "comparisons",
        "significant_raw",
        "significant_holm_classifier",
        "significant_holm_global",
    ]

    print("\nOVERALL STATISTICAL SIGNIFICANCE")

    print(
        metric_summary[
            summary_columns
        ].to_string(index=False)
    )

    print("\nCLASSIFIER-SPECIFIC SIGNIFICANCE")

    print(
        classifier_summary[
            ["classifier"] + summary_columns
        ].to_string(index=False)
    )

    print("\nDIRECTION OF GLOBALLY SIGNIFICANT COMPARISONS")

    print(
        metric_summary[
            [
                "metric",
                "globally_significant_negative_mean",
                "globally_significant_positive_mean",
                "globally_significant_unchanged_mean",
            ]
        ].to_string(index=False)
    )

    print("\nSTATISTICAL SIGNIFICANCE AND LOSS MAGNITUDE")

    display = metric_summary[
        [
            "metric",
            "mean_loss_significant",
            "mean_loss_not_significant",
            "minimum_absolute_significant_difference",
            "maximum_absolute_nonsignificant_difference",
        ]
    ].copy()

    for column in display.columns:

        if column != "metric":
            display[column] *= 100

    print(
        display.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nAll differences above are in percentage points.")

    print("\nFINAL VALIDATION SUMMARY")
    print("=" * 70)
    print("Activities executed: 3")
    print("Statistical comparisons verified: 200")
    print("Holm adjustments verified:", holm_checks)
    print("Significance indicators verified: 600")
    print("Paired statistical summaries verified: 200")
    print("Figures generated:", len(inventory))
    print("PNG exports:", len(figure_files))
    print("PDF exports: 0")
    print("Analytical tables:", len(tables))
    print("Source files unchanged: Yes")
    print("New hypothesis tests performed: No")
    print("Model training performed: No")
    print("Feature extraction performed: No")
    print("Discrepancies: 0")

    print("\nGENERATED DOCUMENTATION")
    print(relative(FINDINGS))
    print(relative(REPORT))

    print("\nTASK 7.6: PASSED")


if __name__ == "__main__":
    main()