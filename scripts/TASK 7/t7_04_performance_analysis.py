# Task 7.4 - Overall performance and degradation analysis

import itertools

import numpy as np
import pandas as pd

from t7_01_analysis_configuration import (
    ROOT,
    SOURCE,
    TASK6,
    TABLES,
    VALIDATION,
    CONFIGURATION,
    REPORT as PREPARATION_REPORT,
    CLASSIFIERS,
    CLASSIFIER_COLORS,
    CLASSIFIER_MARKERS,
    CONDITIONS,
    CONDITION_LABELS,
    CODECS,
    CODEC_GROUPS,
    PARTITION_IDS,
    PERFORMANCE_CMAP,
    DIFFERENCE_CMAP,
    CHANCE_UNIFORM,
    CHANCE_MAJORITY,
    TOLERANCE,
    require,
    sha256,
    read_json,
    write_json,
    relative,
    save_figure,
)

import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.colors import Normalize


# 1. Project configuration

CATEGORY = "performance"

REPORT = VALIDATION / "performance_analysis_verification.json"

AGGREGATION = (
    TASK6 / "results/performance_aggregation.csv"
)

PAIRED_DIFFERENCES = (
    TASK6 / "results/paired_baseline_differences.csv"
)

AGGREGATED_DIFFERENCES = (
    TASK6 / "results/aggregated_baseline_differences.csv"
)

METRICS = {
    "macro_f1": "Macro-F1",
    "accuracy": "Accuracy",
}

GROUP_KEYS = ["classifier", "condition"]

RECORD_KEYS = [
    "classifier",
    "condition",
    "partition",
]

STATISTICS = ["mean", "std", "p025", "p975"]

BITRATE_GROUPS = [
    "G.726",
    "Opus",
    "Codec2",
    "MP3",
    "AAC",
]


# 2. Figure and table export utilities

def export(fig, name, caption, inventory):

    paths = save_figure(fig, CATEGORY, name)

    for filename in paths:

        path = ROOT / filename

        with path.open("rb") as file:
            signature = file.read(8)

        if path.suffix == ".png":

            require(
                signature == b"\x89PNG\r\n\x1a\n",
                f"Invalid PNG export: {filename}"
            )

        elif path.suffix == ".pdf":

            require(
                signature.startswith(b"%PDF-"),
                f"Invalid PDF export: {filename}"
            )

    inventory.append({
        "figure": name,
        "caption": caption,
        "files": paths,
        "sha256": {
            filename: sha256(ROOT / filename)
            for filename in paths
        },
    })

    plt.close(fig)

    print(f"Generated: {name} [PNG]")


def save_table(data, name):

    path = TABLES / name

    data.to_csv(
        path,
        index=False,
        float_format="%.17g",
    )

    recovered = pd.read_csv(
        path,
        keep_default_na=False,
        float_precision="round_trip",
    )

    require(
        len(recovered) == len(data),
        f"Table export failed: {name}"
    )

    return relative(path)


def read_csv(path):

    return pd.read_csv(
        path,
        keep_default_na=False,
        float_precision="round_trip",
    )


# 3. Analysis inputs are loaded and verified

def verify_keys(data, columns, expected, description):

    require(
        not data.duplicated(columns).any(),
        f"Duplicate keys: {description}"
    )

    actual = set(
        data[columns].itertuples(
            index=False,
            name=None,
        )
    )

    require(
        actual == expected,
        f"Incorrect key coverage: {description}"
    )


def summarize(values):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    percentiles = np.percentile(
        values,
        [2.5, 97.5],
        method="linear",
    )

    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "p025": float(percentiles[0]),
        "p975": float(percentiles[1]),
    }


def verify_aggregation(
    records,
    aggregation,
    metric_columns,
):

    lookup = aggregation.set_index(GROUP_KEYS)

    maximum_error = 0.0
    statistics_checked = 0

    for key, group in records.groupby(GROUP_KEYS):

        require(
            len(group) == 100,
            f"Incorrect partition count: {key}"
        )

        require(
            int(lookup.loc[key, "n_partitions"]) == 100,
            f"Incorrect aggregated partition count: {key}"
        )

        for prefix, column in metric_columns.items():

            expected = summarize(
                group[column].to_numpy(dtype=float)
            )

            for statistic, value in expected.items():

                stored = float(
                    lookup.loc[
                        key,
                        f"{prefix}_{statistic}",
                    ]
                )

                require(
                    np.isfinite(stored),
                    f"Non-finite aggregate: {key}"
                )

                error = abs(stored - value)

                maximum_error = max(
                    maximum_error,
                    error,
                )

                statistics_checked += 1

                require(
                    error <= TOLERANCE,
                    f"Aggregation mismatch: "
                    f"{key}, {prefix}_{statistic}"
                )

    return maximum_error, statistics_checked


def load_inputs():

    preparation = read_json(PREPARATION_REPORT)

    require(
        preparation["status"] == "PASSED",
        "Task 7.1 has not passed."
    )

    require(
        sha256(CONFIGURATION)
        == preparation["configuration_sha256"],
        "Analysis configuration has changed."
    )

    paths = [
        SOURCE,
        AGGREGATION,
        PAIRED_DIFFERENCES,
        AGGREGATED_DIFFERENCES,
    ]

    hashes = {
        relative(path): sha256(path)
        for path in paths
    }

    for name, checksum in hashes.items():

        require(
            checksum == preparation["input_sha256"][name],
            f"Source checksum mismatch: {name}"
        )

    source = read_csv(SOURCE)

    aggregation = read_csv(AGGREGATION)

    paired = read_csv(PAIRED_DIFFERENCES)

    differences = read_csv(AGGREGATED_DIFFERENCES)

    non_clean = [
        condition
        for condition in CONDITIONS
        if condition != "clean"
    ]

    require(
        len(source) == 10800
        and len(aggregation) == 108
        and len(paired) == 10400
        and len(differences) == 104,
        "Incorrect input dataset sizes."
    )

    verify_keys(
        source,
        RECORD_KEYS,
        set(itertools.product(
            CLASSIFIERS,
            CONDITIONS,
            PARTITION_IDS,
        )),
        "Original evaluation results",
    )

    verify_keys(
        aggregation,
        GROUP_KEYS,
        set(itertools.product(
            CLASSIFIERS,
            CONDITIONS,
        )),
        "Performance aggregation",
    )

    verify_keys(
        paired,
        RECORD_KEYS,
        set(itertools.product(
            CLASSIFIERS,
            non_clean,
            PARTITION_IDS,
        )),
        "Paired baseline differences",
    )

    verify_keys(
        differences,
        GROUP_KEYS,
        set(itertools.product(
            CLASSIFIERS,
            non_clean,
        )),
        "Aggregated baseline differences",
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
        "Invalid original performance values."
    )

    # 3.1 Absolute performance statistics are reconstructed

    performance_error, performance_checks = (
        verify_aggregation(
            source,
            aggregation,
            {
                "macro_f1": "test_macro_f1",
                "accuracy": "test_accuracy",
            },
        )
    )

    # 3.2 Paired differences are reconstructed

    baseline = source.loc[
        source["condition"] == "clean",
        [
            "classifier",
            "partition",
            "test_macro_f1",
            "test_accuracy",
        ],
    ].rename(columns={
        "test_macro_f1": "clean_macro_f1",
        "test_accuracy": "clean_accuracy",
    })

    reconstructed = source.loc[
        source["condition"] != "clean",
        RECORD_KEYS + [
            "test_macro_f1",
            "test_accuracy",
        ],
    ].merge(
        baseline,
        on=["classifier", "partition"],
        validate="many_to_one",
    )

    require(
        len(reconstructed) == 10400,
        "Incorrect reconstructed pairing coverage."
    )

    for metric in METRICS:

        reconstructed[f"delta_{metric}"] = (
            reconstructed[f"test_{metric}"]
            - reconstructed[f"clean_{metric}"]
        )

    comparison = paired.merge(
        reconstructed[
            RECORD_KEYS + [
                "delta_macro_f1",
                "delta_accuracy",
            ]
        ],
        on=RECORD_KEYS,
        suffixes=("_saved", "_reconstructed"),
        validate="one_to_one",
    )

    require(
        len(comparison) == 10400,
        "Incomplete paired comparison verification."
    )

    paired_error = 0.0

    for metric in METRICS:

        error = np.abs(
            comparison[f"delta_{metric}_saved"]
            - comparison[f"delta_{metric}_reconstructed"]
        )

        require(
            np.isfinite(error).all(),
            f"Invalid paired differences: {metric}"
        )

        paired_error = max(
            paired_error,
            float(error.max()),
        )

    require(
        paired_error <= TOLERANCE,
        "Paired difference reconstruction failed."
    )

    # 3.3 Aggregated differences are reconstructed

    difference_error, difference_checks = (
        verify_aggregation(
            reconstructed,
            differences,
            {
                "delta_macro_f1": "delta_macro_f1",
                "delta_accuracy": "delta_accuracy",
            },
        )
    )

    # 3.4 Identity control is verified

    identity = reconstructed.loc[
        reconstructed["condition"] == "identity"
    ]

    require(
        len(identity) == 400
        and (
            identity[
                ["delta_macro_f1", "delta_accuracy"]
            ].to_numpy() == 0
        ).all(),
        "Identity control differs from clean."
    )

    # 3.5 Absolute performance and differences are consolidated

    difference_columns = [
        f"delta_{metric}_{statistic}"
        for metric in METRICS
        for statistic in STATISTICS
    ]

    combined = aggregation.merge(
        differences[GROUP_KEYS + difference_columns],
        on=GROUP_KEYS,
        how="left",
        validate="one_to_one",
    )

    # Clean self-comparisons are zero by definition.

    combined.loc[
        combined["condition"] == "clean",
        difference_columns,
    ] = 0.0

    require(
        not combined[difference_columns].isna().any().any(),
        "Missing consolidated baseline differences."
    )

    for metric in METRICS:

        clean_lookup = combined.loc[
            combined["condition"] == "clean"
        ].set_index("classifier")[f"{metric}_mean"]

        expected = (
            combined[f"{metric}_mean"]
            - combined["classifier"].map(clean_lookup)
        )

        require(
            np.allclose(
                expected,
                combined[f"delta_{metric}_mean"],
                atol=TOLERANCE,
                rtol=0,
            ),
            f"Consolidated difference mismatch: {metric}"
        )

    verification = {
        "evaluation_records_verified": len(source),
        "performance_groups_verified": len(aggregation),
        "paired_records_verified": len(paired),
        "difference_groups_verified": len(differences),
        "performance_statistics_checked": performance_checks,
        "difference_statistics_checked": difference_checks,
        "paired_differences_checked": len(paired) * 2,
        "identity_pairs_verified": len(identity),
        "maximum_performance_reconstruction_error": (
            performance_error
        ),
        "maximum_paired_reconstruction_error": (
            paired_error
        ),
        "maximum_difference_reconstruction_error": (
            difference_error
        ),
    }

    print("Original evaluations: 10800/10800 VERIFIED")
    print("Performance groups: 108/108 VERIFIED")
    print("Paired comparisons: 10400/10400 VERIFIED")
    print("Difference groups: 104/104 VERIFIED")
    print("Identity control: 400/400 VERIFIED")
    print("Performance reconstruction error:", performance_error)
    print("Paired reconstruction error:", paired_error)
    print("Difference reconstruction error:", difference_error)

    return source, combined, hashes, verification


# 4. Task 7.4.1 - Analyze clean baseline performance

def visualize_baseline(combined, inventory):

    baseline = combined.loc[
        combined["condition"] == "clean"
    ].set_index("classifier").loc[CLASSIFIERS]

    require(
        len(baseline) == 4,
        "Incorrect clean baseline coverage."
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5.5),
        sharey=True,
        layout="constrained",
    )

    x = np.arange(len(CLASSIFIERS))

    colors = [
        CLASSIFIER_COLORS[classifier]
        for classifier in CLASSIFIERS
    ]

    for ax, (metric, label) in zip(
        axes,
        METRICS.items(),
    ):

        means = (
            baseline[f"{metric}_mean"].to_numpy()
            * 100
        )

        deviations = (
            baseline[f"{metric}_std"].to_numpy()
            * 100
        )

        ax.bar(
            x,
            means,
            yerr=deviations,
            color=colors,
            width=0.6,
            alpha=0.85,
            capsize=5,
            error_kw={
                "elinewidth": 1.3,
                "capthick": 1.3,
            },
        )

        for i, (mean, deviation) in enumerate(
            zip(means, deviations)
        ):

            ax.text(
                i,
                mean + deviation + 1.5,
                f"{mean:.2f}%",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

        if metric == "accuracy":

            ax.axhline(
                CHANCE_UNIFORM * 100,
                color="#555555",
                linestyle="--",
                linewidth=1.1,
                label="Uniform chance: 16.67%",
            )

            ax.axhline(
                CHANCE_MAJORITY * 100,
                color="#888888",
                linestyle=":",
                linewidth=1.2,
                label="Corpus majority: 17.08%",
            )

            ax.legend(loc="lower right")

        ax.set_xticks(
            x,
            ["SVM", "MLP", "Random\nForest", "k-NN"],
        )

        ax.set_title(label)
        ax.set_ylabel(f"{label} (%)")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

    fig.suptitle(
        "Clean-speech recognition performance",
        fontsize=15,
        fontweight="bold",
    )

    export(
        fig,
        "clean_baseline_performance",
        "Mean clean-test macro-F1 and accuracy across "
        "100 partitions. Error bars represent sample "
        "standard deviations. Chance references apply "
        "to accuracy only.",
        inventory,
    )

    table_columns = [
        "classifier",
        "n_partitions",
        *[
            f"{metric}_{statistic}"
            for metric in METRICS
            for statistic in STATISTICS
        ],
    ]

    table = save_table(
        baseline.reset_index()[table_columns],
        "clean_baseline_summary.csv",
    )

    print("\n7.4.1 - Analyze clean baseline performance: PASSED")

    return baseline, table


# 5. Shared heatmap visualization utility

def draw_heatmaps(
    combined,
    columns,
    titles,
    figure_title,
    colorbar_label,
    cmap,
    vmin,
    vmax,
    name,
    caption,
    inventory,
):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 12),
        sharey=True,
        layout="constrained",
    )

    normalization = Normalize(
        vmin=vmin,
        vmax=vmax,
    )

    for ax, column, title in zip(
        axes,
        columns,
        titles,
    ):

        matrix = combined.pivot(
            index="condition",
            columns="classifier",
            values=column,
        ).loc[CONDITIONS, CLASSIFIERS]

        values = matrix.to_numpy(dtype=float) * 100

        require(
            values.shape == (27, 4)
            and np.isfinite(values).all(),
            f"Invalid heatmap values: {column}"
        )

        image = ax.imshow(
            values,
            cmap=cmap,
            norm=normalization,
            aspect="auto",
            interpolation="nearest",
        )

        for row in range(values.shape[0]):

            for col in range(values.shape[1]):

                value = values[row, col]

                red, green, blue, _ = image.cmap(
                    normalization(value)
                )

                luminance = (
                    0.299 * red
                    + 0.587 * green
                    + 0.114 * blue
                )

                text_color = (
                    "black" if luminance > 0.52
                    else "white"
                )

                ax.text(
                    col,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=text_color,
                )

        ax.set_xticks(
            np.arange(len(CLASSIFIERS)),
            ["SVM", "MLP", "Random\nForest", "k-NN"],
        )

        ax.set_yticks(
            np.arange(len(CONDITIONS)),
            [
                CONDITION_LABELS[condition]
                for condition in CONDITIONS
            ],
        )

        ax.set_title(title, pad=12)

        ax.tick_params(
            axis="both",
            length=0,
        )

        for spine in ax.spines.values():
            spine.set_visible(False)

        # Control conditions are visually separated.

        ax.axhline(
            1.5,
            color="#333333",
            linewidth=1.4,
        )

        boundary = 1.5

        for conditions in CODEC_GROUPS.values():

            boundary += len(conditions)

            if boundary < len(CONDITIONS) - 0.5:

                ax.axhline(
                    boundary,
                    color="white",
                    linewidth=0.7,
                    alpha=0.85,
                )

    colorbar = fig.colorbar(
        image,
        ax=axes,
        shrink=0.85,
        pad=0.025,
    )

    colorbar.set_label(colorbar_label)

    fig.suptitle(
        figure_title,
        fontsize=16,
        fontweight="bold",
    )

    export(
        fig,
        name,
        caption,
        inventory,
    )


# 6. Task 7.4.2 - Analyze degradation performance

def visualize_degradation(combined, inventory):

    # 6.1 Absolute performance across all conditions

    draw_heatmaps(
        combined=combined,
        columns=[
            "macro_f1_mean",
            "accuracy_mean",
        ],
        titles=[
            "Mean macro-F1",
            "Mean accuracy",
        ],
        figure_title=(
            "Recognition performance across audio conditions"
        ),
        colorbar_label="Performance (%)",
        cmap=PERFORMANCE_CMAP,
        vmin=0,
        vmax=100,
        name="degradation_performance_heatmaps",
        caption=(
            "Mean macro-F1 and accuracy for four classifiers "
            "across all 27 evaluation conditions and "
            "100 frozen partitions."
        ),
        inventory=inventory,
    )

    # 6.2 Absolute differences relative to clean speech

    difference_columns = [
        "delta_macro_f1_mean",
        "delta_accuracy_mean",
    ]

    largest_difference = float(
        np.abs(
            combined[difference_columns].to_numpy()
            * 100
        ).max()
    )

    limit = max(
        10,
        np.ceil(largest_difference / 10) * 10,
    )

    draw_heatmaps(
        combined=combined,
        columns=difference_columns,
        titles=[
            "Macro-F1 difference",
            "Accuracy difference",
        ],
        figure_title=(
            "Performance differences relative to clean speech"
        ),
        colorbar_label="Condition minus clean (pp)",
        cmap=DIFFERENCE_CMAP,
        vmin=-limit,
        vmax=limit,
        name="degradation_baseline_difference_heatmaps",
        caption=(
            "Mean paired performance differences relative "
            "to clean speech in percentage points. "
            "Negative values indicate deterioration. "
            "The clean reference is zero by definition."
        ),
        inventory=inventory,
    )

    table_columns = [
        "classifier",
        "condition",
        "family",
        "severity",
        "n_partitions",
        *[
            f"{metric}_{statistic}"
            for metric in METRICS
            for statistic in STATISTICS
        ],
        *[
            f"delta_{metric}_{statistic}"
            for metric in METRICS
            for statistic in STATISTICS
        ],
    ]

    table = save_table(
        combined[table_columns],
        "condition_performance_summary.csv",
    )

    print("\n7.4.2 - Analyze degradation performance: PASSED")

    return table


# 7. Task 7.4.3 - Analyze codec bitrate relationships

def get_bitrate(condition):

    suffix = condition.rsplit("_", 1)[1]

    if condition.startswith("codec2_"):

        return float(suffix) / 1000

    return float(suffix.removesuffix("k"))


def build_bitrate_table(combined):

    records = []

    for codec in BITRATE_GROUPS:

        conditions = CODEC_GROUPS[codec]

        for condition in conditions:

            subset = combined.loc[
                combined["condition"] == condition
            ]

            require(
                len(subset) == 4,
                f"Incomplete bitrate condition: {condition}"
            )

            bitrate = get_bitrate(condition)

            recorded_rates = pd.to_numeric(
                subset["severity"],
                errors="raise",
            ).to_numpy(dtype=float)

            require(
                np.allclose(
                    recorded_rates,
                    bitrate,
                    atol=TOLERANCE,
                    rtol=0,
                ),
                f"Recorded bitrate mismatch: {condition}"
            )

            for row in subset.to_dict("records"):

                records.append({
                    "codec": codec,
                    "condition": condition,
                    "bitrate_kbps": bitrate,
                    "classifier": row["classifier"],
                    "macro_f1_mean": row["macro_f1_mean"],
                    "accuracy_mean": row["accuracy_mean"],
                    "delta_macro_f1_mean": (
                        row["delta_macro_f1_mean"]
                    ),
                    "delta_accuracy_mean": (
                        row["delta_accuracy_mean"]
                    ),
                })

    data = pd.DataFrame(records)

    require(
        len(data) == 80
        and data["condition"].nunique() == 20,
        "Incorrect multi-bitrate condition coverage."
    )

    return data


def visualize_bitrate_curves(
    combined,
    baseline,
    inventory,
):

    data = build_bitrate_table(combined)

    # 7.1 Macro-F1 and accuracy curves are generated separately

    for metric, label in METRICS.items():

        fig, axes = plt.subplots(
            3, 2,
            figsize=(13, 11),
            sharey=True,
            layout="constrained",
        )

        for ax, codec in zip(
            axes.flat,
            BITRATE_GROUPS,
        ):

            subset = data.loc[
                data["codec"] == codec
            ]

            for classifier in CLASSIFIERS:

                group = subset.loc[
                    subset["classifier"] == classifier
                ].sort_values("bitrate_kbps")

                color = CLASSIFIER_COLORS[classifier]

                ax.plot(
                    group["bitrate_kbps"],
                    group[f"{metric}_mean"] * 100,
                    color=color,
                    marker=CLASSIFIER_MARKERS[classifier],
                    markersize=6,
                    linewidth=1.9,
                )

                # The corresponding clean baseline is shown.

                ax.axhline(
                    baseline.loc[
                        classifier,
                        f"{metric}_mean",
                    ] * 100,
                    color=color,
                    linestyle="--",
                    linewidth=1,
                    alpha=0.65,
                )

            if metric == "accuracy":

                ax.axhline(
                    CHANCE_UNIFORM * 100,
                    color="#555555",
                    linestyle=":",
                    linewidth=1.1,
                )

                ax.axhline(
                    CHANCE_MAJORITY * 100,
                    color="#999999",
                    linestyle="-.",
                    linewidth=1.1,
                )

            rates = sorted(
                subset["bitrate_kbps"].unique()
            )

            ax.set_xticks(
                rates,
                [f"{rate:g}" for rate in rates],
            )

            ax.set_title(codec)
            ax.set_xlabel("Nominal bitrate (kbps)")
            ax.set_ylabel(f"{label} (%)")
            ax.set_ylim(0, 100)
            ax.grid(alpha=0.3)

        # 7.2 The common legend is placed in the sixth panel

        legend_ax = axes.flat[-1]

        legend_ax.axis("off")

        handles = [
            Line2D(
                [0], [0],
                color=CLASSIFIER_COLORS[classifier],
                marker=CLASSIFIER_MARKERS[classifier],
                linewidth=2,
                label=classifier,
            )
            for classifier in CLASSIFIERS
        ]

        handles.append(
            Line2D(
                [0], [0],
                color="#555555",
                linestyle="--",
                label="Corresponding clean baseline",
            )
        )

        if metric == "accuracy":

            handles.extend([
                Line2D(
                    [0], [0],
                    color="#555555",
                    linestyle=":",
                    label="Uniform chance: 16.67%",
                ),
                Line2D(
                    [0], [0],
                    color="#999999",
                    linestyle="-.",
                    label="Corpus majority: 17.08%",
                ),
            ])

        legend_ax.legend(
            handles=handles,
            loc="upper left",
            fontsize=11,
        )

        legend_ax.text(
            0.05, 0.08,
            "Each point represents the mean across\n"
            "100 frozen partitions.\n\n"
            "Bitrate is interpreted within each codec.\n"
            "Equal bitrates do not imply equal audio quality.",
            transform=legend_ax.transAxes,
            fontsize=10,
            va="bottom",
            linespacing=1.5,
            color="#555555",
        )

        fig.suptitle(
            f"{label} as a function of codec bitrate",
            fontsize=16,
            fontweight="bold",
        )

        export(
            fig,
            f"codec_bitrate_{metric}_curves",
            (
                f"Mean {label} across the five codecs with "
                "multiple bitrate settings. Dashed lines "
                "represent classifier-specific clean baselines. "
                "Single-setting codecs are included in the "
                "overall heatmaps and degradation rankings."
            ),
            inventory,
        )

    table = save_table(
        data,
        "codec_bitrate_performance.csv",
    )

    print("\n7.4.3 - Analyze codec bitrate relationships: PASSED")

    return table


# 8. Task 7.4.4 - Rank degradation conditions

def rank_degradation(combined, inventory):

    subset = combined.loc[
        combined["condition"].isin(CODECS)
    ].copy()

    require(
        len(subset) == 100,
        "Incorrect degradation ranking coverage."
    )

    # Positive loss values indicate deterioration.

    subset["macro_f1_loss"] = (
        -subset["delta_macro_f1_mean"]
    )

    subset["accuracy_loss"] = (
        -subset["delta_accuracy_mean"]
    )

    ranking = subset.groupby(
        "condition",
        as_index=False,
    ).agg(
        mean_macro_f1_loss=("macro_f1_loss", "mean"),
        mean_accuracy_loss=("accuracy_loss", "mean"),
        minimum_macro_f1_loss=("macro_f1_loss", "min"),
        maximum_macro_f1_loss=("macro_f1_loss", "max"),
        classifiers=("classifier", "nunique"),
    )

    require(
        len(ranking) == 25
        and (ranking["classifiers"] == 4).all(),
        "Incomplete degradation ranking."
    )

    # 8.1 Mean degradation losses are ranked

    ranking["macro_f1_rank"] = (
        ranking["mean_macro_f1_loss"]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    ranking["accuracy_rank"] = (
        ranking["mean_accuracy_loss"]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    classifier_losses = subset.pivot(
        index="condition",
        columns="classifier",
        values="macro_f1_loss",
    )

    for classifier in CLASSIFIERS:

        ranking[f"{classifier}_macro_f1_loss"] = (
            ranking["condition"].map(
                classifier_losses[classifier]
            )
        )

    ranking = ranking.sort_values(
        ["macro_f1_rank", "condition"]
    ).reset_index(drop=True)

    # 8.2 Overall ranking and classifier-specific losses

    fig, ax = plt.subplots(
        figsize=(11, 12),
        layout="constrained",
    )

    y = np.arange(len(ranking))

    ax.barh(
        y,
        ranking["mean_macro_f1_loss"] * 100,
        color="#9CA3AF",
        height=0.62,
        alpha=0.6,
        label="Mean loss across four classifiers",
    )

    offsets = np.linspace(
        -0.22,
        0.22,
        len(CLASSIFIERS),
    )

    for offset, classifier in zip(
        offsets,
        CLASSIFIERS,
    ):

        ax.scatter(
            ranking[f"{classifier}_macro_f1_loss"] * 100,
            y + offset,
            color=CLASSIFIER_COLORS[classifier],
            marker=CLASSIFIER_MARKERS[classifier],
            s=35,
            edgecolors="white",
            linewidth=0.5,
            zorder=4,
            label=classifier,
        )

    ax.set_yticks(
        y,
        [
            f"{rank:02d}. {CONDITION_LABELS[condition]}"
            for rank, condition in zip(
                ranking["macro_f1_rank"],
                ranking["condition"],
            )
        ],
    )

    ax.axvline(
        0,
        color="#444444",
        linestyle="--",
        linewidth=1,
    )

    ax.invert_yaxis()

    ax.set_xlabel("Macro-F1 loss relative to clean (pp)")

    ax.set_title(
        "Ranking of codec degradation conditions",
        pad=15,
    )

    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")

    export(
        fig,
        "codec_degradation_ranking",
        "Ranking of all 25 codec conditions by mean "
        "macro-F1 loss, with equal weighting across the "
        "four classifiers. Positive loss indicates "
        "deterioration; negative loss indicates improvement. "
        "Individual classifier losses are shown as points.",
        inventory,
    )

    table = save_table(
        ranking,
        "codec_degradation_ranking.csv",
    )

    print("\n7.4.4 - Rank degradation conditions: PASSED")

    return ranking, table


# 9. Task 7.4.5 - Analyze partition variability

def configure_condition_axis(ax):

    positions = np.arange(len(CONDITIONS))

    ax.set_yticks(
        positions,
        [
            CONDITION_LABELS[condition]
            for condition in CONDITIONS
        ],
    )

    ax.set_ylim(
        len(CONDITIONS) - 0.5,
        -0.5,
    )

    ax.set_xlim(0, 100)

    ax.axhline(
        1.5,
        color="#555555",
        linewidth=1,
    )

    ax.grid(
        axis="x",
        alpha=0.3,
    )

    ax.set_axisbelow(True)


def visualize_partition_variability(
    source,
    combined,
    inventory,
):

    positions = np.arange(len(CONDITIONS))

    # 9.1 Partition-level macro-F1 distributions

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 15),
        sharex=True,
        sharey=True,
        layout="constrained",
    )

    for ax, classifier in zip(
        axes.flat,
        CLASSIFIERS,
    ):

        subset = source.loc[
            source["classifier"] == classifier
        ]

        distributions = [
            subset.loc[
                subset["condition"] == condition,
                "test_macro_f1",
            ].to_numpy(dtype=float) * 100
            for condition in CONDITIONS
        ]

        require(
            all(
                len(values) == 100
                for values in distributions
            ),
            f"Incomplete distribution: {classifier}"
        )

        ax.boxplot(
            distributions,
            positions=positions,
            orientation="horizontal",
            manage_ticks=False,
            widths=0.65,
            patch_artist=True,
            showfliers=True,
            boxprops={
                "facecolor": CLASSIFIER_COLORS[classifier],
                "alpha": 0.45,
            },
            medianprops={
                "color": "#222222",
                "linewidth": 1.2,
            },
            flierprops={
                "marker": ".",
                "markersize": 2.5,
                "markeredgecolor": "#777777",
                "alpha": 0.6,
            },
        )

        means = [
            float(np.mean(values))
            for values in distributions
        ]

        ax.scatter(
            means,
            positions,
            marker="D",
            color="#D55E00",
            s=15,
            zorder=5,
            label="Mean",
        )

        configure_condition_axis(ax)

        ax.set_title(classifier)
        ax.set_xlabel("Macro-F1 (%)")
        ax.legend(loc="lower right")

    fig.suptitle(
        "Partition-level macro-F1 distributions",
        fontsize=16,
        fontweight="bold",
    )

    export(
        fig,
        "partition_macro_f1_distributions",
        "Macro-F1 distributions across 100 partitions "
        "for all classifiers and conditions. Boxes represent "
        "the interquartile range, central lines represent "
        "medians, whiskers follow the 1.5-IQR convention, "
        "and diamonds represent means.",
        inventory,
    )

    # 9.2 Standard deviations across evaluation conditions

    std_columns = [
        "macro_f1_std",
        "accuracy_std",
    ]

    maximum_std = float(
        combined[std_columns].to_numpy().max() * 100
    )

    std_limit = max(
        1,
        np.ceil(maximum_std),
    )

    draw_heatmaps(
        combined=combined,
        columns=std_columns,
        titles=[
            "Macro-F1 standard deviation",
            "Accuracy standard deviation",
        ],
        figure_title=(
            "Performance variability across frozen partitions"
        ),
        colorbar_label="Sample standard deviation (pp)",
        cmap="viridis",
        vmin=0,
        vmax=std_limit,
        name="partition_standard_deviation_heatmaps",
        caption=(
            "Sample standard deviations of macro-F1 and "
            "accuracy across 100 partitions, calculated "
            "using ddof=1 and expressed in percentage points."
        ),
        inventory=inventory,
    )

    # 9.3 Empirical percentile intervals

    for metric, label in METRICS.items():

        fig, axes = plt.subplots(
            2, 2,
            figsize=(15, 15),
            sharex=True,
            sharey=True,
            layout="constrained",
        )

        for ax, classifier in zip(
            axes.flat,
            CLASSIFIERS,
        ):

            group = combined.loc[
                combined["classifier"] == classifier
            ].set_index("condition").loc[CONDITIONS]

            means = (
                group[f"{metric}_mean"].to_numpy()
                * 100
            )

            lower = (
                group[f"{metric}_p025"].to_numpy()
                * 100
            )

            upper = (
                group[f"{metric}_p975"].to_numpy()
                * 100
            )

            require(
                np.isfinite(lower).all()
                and np.isfinite(upper).all()
                and (lower <= upper).all(),
                f"Invalid percentile interval: "
                f"{classifier}, {metric}"
            )

            color = CLASSIFIER_COLORS[classifier]

            ax.hlines(
                positions,
                lower,
                upper,
                color=color,
                linewidth=1.8,
                alpha=0.8,
            )

            ax.scatter(
                means,
                positions,
                color=color,
                marker=CLASSIFIER_MARKERS[classifier],
                s=24,
                edgecolors="white",
                linewidth=0.5,
                zorder=4,
            )

            ax.axvline(
                means[CONDITIONS.index("clean")],
                color="#555555",
                linestyle="--",
                linewidth=1,
                label="Clean mean",
            )

            if metric == "accuracy":

                ax.axvline(
                    CHANCE_UNIFORM * 100,
                    color="#777777",
                    linestyle=":",
                    linewidth=1,
                    label="Uniform chance",
                )

                ax.axvline(
                    CHANCE_MAJORITY * 100,
                    color="#999999",
                    linestyle="-.",
                    linewidth=1,
                    label="Corpus majority",
                )

            configure_condition_axis(ax)

            ax.set_title(classifier)
            ax.set_xlabel(f"{label} (%)")
            ax.legend(loc="lower right")

        fig.suptitle(
            f"{label}: empirical partition percentile intervals",
            fontsize=16,
            fontweight="bold",
        )

        export(
            fig,
            f"partition_{metric}_percentile_intervals",
            (
                f"Mean {label} and empirical 2.5th-97.5th "
                "percentile intervals across 100 partitions. "
                "These intervals describe the observed "
                "partition-level distribution and are not "
                "confidence intervals for the mean."
            ),
            inventory,
        )

    print("\n7.4.5 - Analyze partition variability: PASSED")


# 10. Final validation and execution

def main():

    print("TASK 7.4 - OVERALL PERFORMANCE AND DEGRADATION ANALYSIS")
    print("=" * 70)

    source, combined, hashes, verification = load_inputs()

    inventory = []
    tables = []

    baseline, table = visualize_baseline(
        combined,
        inventory,
    )

    tables.append(table)

    tables.append(
        visualize_degradation(
            combined,
            inventory,
        )
    )

    tables.append(
        visualize_bitrate_curves(
            combined,
            baseline,
            inventory,
        )
    )

    ranking, table = rank_degradation(
        combined,
        inventory,
    )

    tables.append(table)

    visualize_partition_variability(
        source,
        combined,
        inventory,
    )

    # 10.1 Generated outputs are verified

    figure_files = [
        filename
        for figure in inventory
        for filename in figure["files"]
    ]

    require(
        len(inventory) == 10,
        "Incorrect number of generated figures."
    )

    require(
        len(set(figure_files))
        == len(figure_files)
        == 10,
        "Incorrect figure export inventory."
    )

    require(
        len(set(tables)) == 4,
        "Incorrect analytical table inventory."
    )

    for figure in inventory:

        for name, checksum in figure["sha256"].items():

            require(
                sha256(ROOT / name) == checksum,
                f"Figure export changed: {name}"
            )

    # 10.2 Existing source artifacts remain unchanged

    for name, checksum in hashes.items():

        require(
            sha256(ROOT / name) == checksum,
            f"Source artifact changed: {name}"
        )

    # 10.3 The verification report is generated

    report = {
        "task": "7.4",
        "status": "PASSED",
        "activities": {
            "7.4.1": "PASSED",
            "7.4.2": "PASSED",
            "7.4.3": "PASSED",
            "7.4.4": "PASSED",
            "7.4.5": "PASSED",
        },
        "primary_metric": "macro_f1",
        "secondary_metric": "accuracy",
        "classifiers": CLASSIFIERS,
        "evaluation_conditions": len(CONDITIONS),
        "codec_conditions_ranked": len(ranking),
        "partitions_per_condition": 100,
        "bitrate_groups": BITRATE_GROUPS,
        "multi_bitrate_conditions": 20,
        "single_setting_conditions": 5,
        "ranking_definition": (
            "mean_clean_minus_degraded_macro_f1"
        ),
        "ranking_classifier_weighting": "equal",
        "difference_definition": "condition_minus_clean",
        "performance_display_unit": "percent",
        "difference_display_unit": "percentage_points",
        "standard_deviation_ddof": 1,
        "percentiles": [2.5, 97.5],
        "percentile_method": "linear",
        "interval_type": "empirical_percentile_interval",
        "chance_accuracy_uniform": CHANCE_UNIFORM,
        "chance_accuracy_majority_corpus": CHANCE_MAJORITY,
        "chance_references_apply_to": "accuracy_only",
        "numerical_tolerance": TOLERANCE,
        "verification": verification,
        "figures_generated": len(inventory),
        "figure_exports": len(figure_files),
        "figure_inventory": inventory,
        "tables": {
            name: sha256(ROOT / name)
            for name in tables
        },
        "input_sha256": hashes,
        "source_files_unchanged": True,
        "model_training_performed": False,
        "feature_extraction_performed": False,
        "discrepancies": 0,
        "limitations": [
            "Bitrate comparisons are interpreted within "
            "individual codecs rather than as a universal "
            "degradation severity scale.",
            "The overall ranking equally weights the four "
            "classifiers and may conceal classifier-specific "
            "responses.",
            "Empirical percentile intervals are not "
            "confidence intervals for the mean.",
            "Repeated partitions are not independent "
            "replications of the underlying corpus.",
            "The clean self-comparison is zero by definition.",
        ],
    }

    write_json(REPORT, report)

    # 10.4 Principal numerical findings are displayed

    print("\nCLEAN BASELINE PERFORMANCE")

    print(
        baseline[
            [
                "macro_f1_mean",
                "macro_f1_std",
                "accuracy_mean",
                "accuracy_std",
            ]
        ].to_string(
            float_format=lambda value: f"{value:.6f}"
        )
    )

    print("\nCOMPLETE CODEC DEGRADATION RANKING")

    display_ranking = ranking[
        [
            "macro_f1_rank",
            "condition",
            "mean_macro_f1_loss",
            "mean_accuracy_loss",
        ]
    ].copy()

    display_ranking["macro_f1_loss_pp"] = (
        display_ranking.pop("mean_macro_f1_loss")
        * 100
    )

    display_ranking["accuracy_loss_pp"] = (
        display_ranking.pop("mean_accuracy_loss")
        * 100
    )

    print(
        display_ranking.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nFINAL VALIDATION SUMMARY")
    print("=" * 70)
    print("Activities executed: 5")
    print("Original evaluations verified: 10800")
    print("Performance groups verified: 108")
    print("Paired comparisons verified: 10400")
    print("Difference groups verified: 104")
    print("Identity comparisons verified: 400")
    print(
        "Performance statistics checked:",
        verification["performance_statistics_checked"],
    )
    print(
        "Difference statistics checked:",
        verification["difference_statistics_checked"],
    )
    print(
        "Paired differences checked:",
        verification["paired_differences_checked"],
    )
    print("Codec conditions ranked: 25")
    print("Multi-bitrate codec groups: 5")
    print("Multi-bitrate conditions: 20")
    print("Figures generated:", len(inventory))
    print("Figure exports:", len(figure_files))
    print("Analytical tables:", len(tables))
    print("Source files unchanged: Yes")
    print("Model training performed: No")
    print("Feature extraction performed: No")
    print("Discrepancies: 0")

    print("\nVALIDATION REPORT")
    print(relative(REPORT))

    print("\nTASK 7.4: PASSED")


if __name__ == "__main__":
    main()