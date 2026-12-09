# Task 7.5 - Classifier robustness analysis

import numpy as np
import pandas as pd

from t7_01_analysis_configuration import (
    ROOT,
    TABLES,
    VALIDATION,
    DOCUMENTATION,
    CLASSIFIERS,
    CLASSIFIER_COLORS,
    CLASSIFIER_MARKERS,
    CODECS,
    CODEC_GROUPS,
    CONDITION_LABELS,
    TOLERANCE,
    require,
    sha256,
    read_json,
    write_json,
    relative,
    save_figure,
)

from t7_04_performance_analysis import (
    load_inputs,
    save_table,
    REPORT as PERFORMANCE_REPORT,
)

import matplotlib.pyplot as plt

from matplotlib.colors import BoundaryNorm, ListedColormap


# 1. Project configuration

CATEGORY = "robustness"

REPORT = VALIDATION / "classifier_robustness_verification.json"
FINDINGS = DOCUMENTATION / "classifier_robustness_findings.md"

METRICS = {
    "macro_f1": "Macro-F1",
    "accuracy": "Accuracy",
}

CODEC_LOOKUP = {
    condition: codec
    for codec, conditions in CODEC_GROUPS.items()
    for condition in conditions
}

RANK_DECIMALS = 12

RANK_CMAP = ListedColormap([
    "#009E73",
    "#B8DDB9",
    "#F0D8A8",
    "#D55E00",
])

RANK_NORM = BoundaryNorm(
    [0.5, 1.5, 2.5, 3.5, 4.5],
    RANK_CMAP.N,
)


# 2. Figure export utility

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


# 3. Previously validated performance results are loaded

def load_robustness_inputs():

    report = read_json(PERFORMANCE_REPORT)

    require(
        report["status"] == "PASSED"
        and report["discrepancies"] == 0,
        "Task 7.4 has not passed verification."
    )

    _, combined, hashes, verification = load_inputs()

    require(
        report["input_sha256"] == hashes,
        "Task 7.4 input checksums no longer match."
    )

    hashes[relative(PERFORMANCE_REPORT)] = sha256(
        PERFORMANCE_REPORT
    )

    baseline = combined.loc[
        combined["condition"] == "clean"
    ].set_index("classifier").loc[CLASSIFIERS]

    require(
        len(baseline) == 4,
        "Incorrect clean baseline coverage."
    )

    degraded = combined.loc[
        combined["condition"].isin(CODECS)
    ].copy()

    require(
        len(degraded) == 100
        and not degraded.duplicated(
            ["classifier", "condition"]
        ).any(),
        "Incorrect classifier-condition coverage."
    )

    require(
        (degraded.groupby("classifier").size() == 25).all()
        and (degraded.groupby("condition").size() == 4).all(),
        "Incomplete robustness input coverage."
    )

    degraded["codec"] = degraded["condition"].map(
        CODEC_LOOKUP
    )

    require(
        not degraded["codec"].isna().any(),
        "Unidentified codec group."
    )

    return baseline, degraded, hashes, verification


# 4. Robustness metrics and rankings are calculated

def calculate_robustness(baseline, degraded):

    data = degraded[
        [
            "classifier",
            "condition",
            "codec",
            "n_partitions",
            "macro_f1_mean",
            "accuracy_mean",
            "delta_macro_f1_mean",
            "delta_accuracy_mean",
        ]
    ].copy()

    maximum_error = 0.0

    for metric in METRICS:

        clean_column = f"clean_{metric}"
        degraded_column = f"degraded_{metric}"
        loss_column = f"{metric}_loss"
        retained_column = f"{metric}_retained"

        data[clean_column] = data["classifier"].map(
            baseline[f"{metric}_mean"]
        )

        data[degraded_column] = data[f"{metric}_mean"]

        require(
            (data[clean_column] > 0).all(),
            f"Invalid clean baseline for retention: {metric}"
        )

        # 4.1 Positive losses indicate deterioration

        data[loss_column] = (
            data[clean_column]
            - data[degraded_column]
        )

        # 4.2 Retained performance is expressed as a ratio

        data[retained_column] = (
            data[degraded_column]
            / data[clean_column]
        )

        # 4.3 Calculations are checked against paired differences

        errors = np.abs(
            data[loss_column]
            + data[f"delta_{metric}_mean"]
        )

        maximum_error = max(
            maximum_error,
            float(errors.max()),
        )

        require(
            np.isfinite(
                data[
                    [
                        loss_column,
                        retained_column,
                    ]
                ].to_numpy(dtype=float)
            ).all(),
            f"Invalid robustness values: {metric}"
        )

        require(
            (errors <= TOLERANCE).all(),
            f"Robustness loss mismatch: {metric}"
        )

        require(
            np.allclose(
                data[retained_column] * data[clean_column],
                data[degraded_column],
                atol=TOLERANCE,
                rtol=0,
            ),
            f"Retention reconstruction mismatch: {metric}"
        )

        # 4.4 Degraded performance rankings are calculated

        data[f"{metric}_performance_rank"] = (
            data[degraded_column]
            .round(RANK_DECIMALS)
            .groupby(data["condition"])
            .rank(
                method="min",
                ascending=False,
            )
            .astype(int)
        )

        # 4.5 Absolute robustness rankings are calculated

        data[f"{metric}_robustness_rank"] = (
            data[loss_column]
            .round(RANK_DECIMALS)
            .groupby(data["condition"])
            .rank(
                method="min",
                ascending=True,
            )
            .astype(int)
        )

        # 4.6 Relative robustness rankings are calculated

        data[f"{metric}_retention_rank"] = (
            data[retained_column]
            .round(RANK_DECIMALS)
            .groupby(data["condition"])
            .rank(
                method="min",
                ascending=False,
            )
            .astype(int)
        )

        for rank_type in [
            "performance",
            "robustness",
            "retention",
        ]:

            column = f"{metric}_{rank_type}_rank"

            require(
                data[column].between(1, 4).all()
                and (
                    data.groupby("condition")[column].min() == 1
                ).all(),
                f"Invalid ranking: {column}"
            )

    # 4.7 The classifier-condition output is ordered consistently

    data = data.drop(columns=[
        "macro_f1_mean",
        "accuracy_mean",
        "delta_macro_f1_mean",
        "delta_accuracy_mean",
    ])

    data["_classifier_order"] = data["classifier"].map({
        classifier: i
        for i, classifier in enumerate(CLASSIFIERS)
    })

    data["_condition_order"] = data["condition"].map({
        condition: i
        for i, condition in enumerate(CODECS)
    })

    data = data.sort_values([
        "_classifier_order",
        "_condition_order",
    ]).drop(columns=[
        "_classifier_order",
        "_condition_order",
    ]).reset_index(drop=True)

    print("Robustness comparisons: 100/100 VERIFIED")
    print("Maximum robustness reconstruction error:", maximum_error)

    return data, maximum_error


# 5. Classifier-level robustness summaries are calculated

def summarize_classifiers(data):

    rows = []

    for classifier in CLASSIFIERS:

        group = data.loc[
            data["classifier"] == classifier
        ]

        require(
            len(group) == 25,
            f"Incorrect codec coverage: {classifier}"
        )

        row = {
            "classifier": classifier,
            "codec_conditions": len(group),
        }

        for metric in METRICS:

            losses = group[f"{metric}_loss"]

            worst = group.loc[losses.idxmax()]

            best = group.loc[losses.idxmin()]

            row.update({
                f"clean_{metric}": float(
                    group[f"clean_{metric}"].iloc[0]
                ),
                f"mean_degraded_{metric}": float(
                    group[f"degraded_{metric}"].mean()
                ),
                f"mean_{metric}_loss": float(
                    losses.mean()
                ),
                f"median_{metric}_loss": float(
                    losses.median()
                ),
                f"std_{metric}_loss": float(
                    losses.std(ddof=1)
                ),
                f"maximum_{metric}_loss": float(
                    losses.max()
                ),
                f"minimum_{metric}_loss": float(
                    losses.min()
                ),
                f"mean_{metric}_retained": float(
                    group[f"{metric}_retained"].mean()
                ),
                f"worst_{metric}_condition": (
                    worst["condition"]
                ),
                f"best_{metric}_condition": (
                    best["condition"]
                ),
                f"{metric}_conditions_improved": int(
                    (losses < -TOLERANCE).sum()
                ),
                f"{metric}_conditions_deteriorated": int(
                    (losses > TOLERANCE).sum()
                ),
            })

            for rank_type in [
                "performance",
                "robustness",
                "retention",
            ]:

                ranks = group[f"{metric}_{rank_type}_rank"]

                row[f"mean_{metric}_{rank_type}_rank"] = (
                    float(ranks.mean())
                )

                row[f"{metric}_{rank_type}_first_places"] = (
                    int((ranks == 1).sum())
                )

        rows.append(row)

    summary = pd.DataFrame(rows)

    require(
        len(summary) == 4,
        "Incorrect classifier summary coverage."
    )

    for metric in METRICS:

        require(
            np.allclose(
                summary[f"clean_{metric}"]
                - summary[f"mean_degraded_{metric}"],
                summary[f"mean_{metric}_loss"],
                atol=TOLERANCE,
                rtol=0,
            ),
            f"Incorrect mean classifier losses: {metric}"
        )

        require(
            np.allclose(
                summary[f"mean_degraded_{metric}"]
                / summary[f"clean_{metric}"],
                summary[f"mean_{metric}_retained"],
                atol=TOLERANCE,
                rtol=0,
            ),
            f"Incorrect mean retained performance: {metric}"
        )

    return summary


# 6. Codec-specific robustness is summarized

def summarize_codecs(data):

    aggregations = {
        "conditions": ("condition", "nunique"),
    }

    for metric in METRICS:

        aggregations.update({
            f"mean_{metric}_loss": (
                f"{metric}_loss", "mean"
            ),
            f"maximum_{metric}_loss": (
                f"{metric}_loss", "max"
            ),
            f"mean_{metric}_retained": (
                f"{metric}_retained", "mean"
            ),
        })

    summary = data.groupby(
        ["classifier", "codec"],
        as_index=False,
    ).agg(**aggregations)

    require(
        len(summary) == 36,
        "Incorrect codec-specific robustness coverage."
    )

    for codec, conditions in CODEC_GROUPS.items():

        group = summary.loc[
            summary["codec"] == codec
        ]

        require(
            len(group) == 4
            and (group["conditions"] == len(conditions)).all(),
            f"Incorrect codec group size: {codec}"
        )

    return summary


# 7. Task 7.5.1 - Compare classifier robustness

def visualize_absolute_losses(summary, inventory):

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

    upper = float(
        summary[
            [
                "maximum_macro_f1_loss",
                "maximum_accuracy_loss",
            ]
        ].to_numpy().max() * 100
    )

    lower = float(
        summary[
            [
                "minimum_macro_f1_loss",
                "minimum_accuracy_loss",
            ]
        ].to_numpy().min() * 100
    )

    for ax, (metric, label) in zip(
        axes,
        METRICS.items(),
    ):

        means = (
            summary[f"mean_{metric}_loss"].to_numpy()
            * 100
        )

        minimum = (
            summary[f"minimum_{metric}_loss"].to_numpy()
            * 100
        )

        maximum = (
            summary[f"maximum_{metric}_loss"].to_numpy()
            * 100
        )

        bars = ax.bar(
            x,
            means,
            width=0.6,
            color=colors,
            alpha=0.85,
        )

        ax.vlines(
            x,
            minimum,
            maximum,
            color="#333333",
            linewidth=1.2,
            label="Range across codec conditions",
        )

        ax.scatter(
            x,
            maximum,
            marker="_",
            color="#333333",
            s=100,
        )

        ax.scatter(
            x,
            minimum,
            marker="_",
            color="#333333",
            s=100,
        )

        ax.bar_label(
            bars,
            labels=[f"{value:.2f}" for value in means],
            padding=4,
            fontsize=10,
            fontweight="bold",
        )

        ax.axhline(
            0,
            color="#555555",
            linestyle="--",
            linewidth=1,
        )

        ax.set_xticks(
            x,
            ["SVM", "MLP", "Random\nForest", "k-NN"],
        )

        ax.set_ylim(
            min(-3, lower - 3),
            upper + 7,
        )

        ax.set_title(label)
        ax.set_ylabel("Performance loss (pp)")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right")

    fig.suptitle(
        "Absolute degradation losses across classifiers",
        fontsize=15,
        fontweight="bold",
    )

    export(
        fig,
        "classifier_absolute_degradation_losses",
        "Mean absolute performance losses across the 25 "
        "codec conditions. Vertical lines represent the "
        "minimum-to-maximum condition-level loss range, "
        "not confidence intervals.",
        inventory,
    )


def visualize_retained_performance(data, summary, inventory):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 6),
        sharey=True,
        layout="constrained",
    )

    x = np.arange(len(CLASSIFIERS))

    maximum = float(
        data[
            [
                "macro_f1_retained",
                "accuracy_retained",
            ]
        ].to_numpy().max() * 100
    )

    for ax, (metric, label) in zip(
        axes,
        METRICS.items(),
    ):

        distributions = [
            data.loc[
                data["classifier"] == classifier,
                f"{metric}_retained",
            ].to_numpy() * 100
            for classifier in CLASSIFIERS
        ]

        boxes = ax.boxplot(
            distributions,
            positions=x,
            widths=0.5,
            patch_artist=True,
            showfliers=False,
            medianprops={
                "color": "#222222",
                "linewidth": 1.6,
            },
        )

        for box, classifier in zip(
            boxes["boxes"],
            CLASSIFIERS,
        ):

            box.set_facecolor(
                CLASSIFIER_COLORS[classifier]
            )

            box.set_alpha(0.35)

        for i, classifier in enumerate(CLASSIFIERS):

            values = distributions[i]

            offsets = 0.12 * np.sin(
                np.arange(len(values)) * 2.399963
            )

            ax.scatter(
                i + offsets,
                values,
                color=CLASSIFIER_COLORS[classifier],
                s=24,
                alpha=0.7,
                edgecolors="none",
            )

        means = (
            summary[f"mean_{metric}_retained"].to_numpy()
            * 100
        )

        ax.scatter(
            x,
            means,
            marker="D",
            color="#222222",
            s=40,
            zorder=5,
            label="Mean retained performance",
        )

        ax.axhline(
            100,
            color="#555555",
            linestyle="--",
            linewidth=1.2,
            label="Clean reference",
        )

        ax.set_xticks(
            x,
            ["SVM", "MLP", "Random\nForest", "k-NN"],
        )

        ax.set_ylim(0, max(110, maximum + 5))
        ax.set_title(label)
        ax.set_ylabel("Retained performance (%)")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right")

    fig.suptitle(
        "Performance preservation relative to clean speech",
        fontsize=15,
        fontweight="bold",
    )

    export(
        fig,
        "classifier_retained_performance",
        "Retained performance calculated as the condition "
        "mean divided by the corresponding classifier's "
        "clean mean. Each point represents one codec "
        "condition; 100% indicates unchanged performance.",
        inventory,
    )


def visualize_rankings(
    data,
    rank_type,
    title,
    name,
    caption,
    inventory,
):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 11),
        sharey=True,
        layout="constrained",
    )

    for ax, (metric, label) in zip(
        axes,
        METRICS.items(),
    ):

        column = f"{metric}_{rank_type}_rank"

        matrix = data.pivot(
            index="condition",
            columns="classifier",
            values=column,
        ).loc[CODECS, CLASSIFIERS]

        values = matrix.to_numpy(dtype=int)

        require(
            values.shape == (25, 4)
            and np.isin(values, [1, 2, 3, 4]).all(),
            f"Invalid rank matrix: {column}"
        )

        image = ax.imshow(
            values,
            cmap=RANK_CMAP,
            norm=RANK_NORM,
            aspect="auto",
            interpolation="nearest",
        )

        for i in range(len(CODECS)):

            for j in range(len(CLASSIFIERS)):

                rank = values[i, j]

                ax.text(
                    j,
                    i,
                    str(rank),
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold" if rank == 1 else "normal",
                    color="white" if rank in (1, 4) else "#222222",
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

        ax.set_title(label, pad=12)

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

    colorbar = fig.colorbar(
        image,
        ax=axes,
        ticks=[1, 2, 3, 4],
        shrink=0.7,
        pad=0.025,
    )

    colorbar.set_ticklabels([
        "1 - Best",
        "2",
        "3",
        "4 - Worst",
    ])

    colorbar.set_label("Classifier rank")

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold",
    )

    export(
        fig,
        name,
        caption,
        inventory,
    )


def visualize_codec_robustness(codec_summary, inventory):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 7),
        sharey=True,
        layout="constrained",
    )

    groups = list(CODEC_GROUPS)

    for ax, (metric, label) in zip(
        axes,
        METRICS.items(),
    ):

        matrix = codec_summary.pivot(
            index="codec",
            columns="classifier",
            values=f"mean_{metric}_loss",
        ).loc[groups, CLASSIFIERS]

        values = matrix.to_numpy(dtype=float) * 100

        require(
            values.shape == (9, 4)
            and np.isfinite(values).all(),
            "Invalid codec robustness matrix."
        )

        maximum = float(
            np.abs(
                codec_summary[
                    [
                        "mean_macro_f1_loss",
                        "mean_accuracy_loss",
                    ]
                ].to_numpy()
            ).max() * 100
        )

        limit = max(
            5,
            np.ceil(maximum / 5) * 5,
        )

        image = ax.imshow(
            values,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            aspect="auto",
            interpolation="nearest",
        )

        for i in range(len(groups)):

            for j in range(len(CLASSIFIERS)):

                value = values[i, j]

                red, green, blue, _ = image.cmap(
                    image.norm(value)
                )

                luminance = (
                    0.299 * red
                    + 0.587 * green
                    + 0.114 * blue
                )

                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color=(
                        "black" if luminance > 0.52
                        else "white"
                    ),
                )

        ax.set_xticks(
            np.arange(len(CLASSIFIERS)),
            ["SVM", "MLP", "Random\nForest", "k-NN"],
        )

        ax.set_yticks(
            np.arange(len(groups)),
            [
                f"{codec} (n={len(CODEC_GROUPS[codec])})"
                for codec in groups
            ],
        )

        ax.set_title(label)

        ax.tick_params(
            axis="both",
            length=0,
        )

    colorbar = fig.colorbar(
        image,
        ax=axes,
        shrink=0.8,
    )

    colorbar.set_label("Mean performance loss (pp)")

    fig.suptitle(
        "Classifier robustness across codec types",
        fontsize=15,
        fontweight="bold",
    )

    export(
        fig,
        "codec_specific_classifier_robustness",
        "Mean absolute performance losses within each "
        "codec type. Conditions are equally weighted within "
        "each type. The number of evaluated settings differs "
        "between codecs.",
        inventory,
    )


# 8. Task 7.5.2 - Analyze baseline-robustness relationships

def analyze_baseline_relationship(summary, inventory):

    rows = []

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 9),
        layout="constrained",
    )

    for row_index, (metric, label) in enumerate(
        METRICS.items()
    ):

        clean = (
            summary[f"clean_{metric}"].to_numpy()
            * 100
        )

        outcomes = [
            (
                f"mean_{metric}_loss",
                "Mean absolute loss (pp)",
                "Absolute loss",
            ),
            (
                f"mean_{metric}_retained",
                "Mean retained performance (%)",
                "Retained performance",
            ),
        ]

        for col_index, (
            column,
            ylabel,
            outcome_label,
        ) in enumerate(outcomes):

            ax = axes[row_index, col_index]

            values = summary[column].to_numpy() * 100

            if (
                np.ptp(clean) > TOLERANCE
                and np.ptp(values) > TOLERANCE
            ):

                correlation = float(
                    np.corrcoef(clean, values)[0, 1]
                )

            else:

                correlation = None

            rows.append({
                "metric": metric,
                "robustness_measure": column,
                "classifiers": 4,
                "pearson_r": correlation,
                "interpretation": "descriptive_only",
            })

            for i, classifier in enumerate(CLASSIFIERS):

                ax.scatter(
                    clean[i],
                    values[i],
                    color=CLASSIFIER_COLORS[classifier],
                    marker=CLASSIFIER_MARKERS[classifier],
                    s=100,
                    edgecolors="#333333",
                    linewidth=0.6,
                    label=classifier,
                )

                ax.annotate(
                    classifier,
                    (clean[i], values[i]),
                    xytext=(
                        -7 if classifier in ("SVM", "MLP")
                        else 7,
                        8 if classifier != "MLP" else -12,
                    ),
                    textcoords="offset points",
                    ha=(
                        "right" if classifier in ("SVM", "MLP")
                        else "left"
                    ),
                    fontsize=9,
                )

            if correlation is not None:

                ax.text(
                    0.04, 0.95,
                    f"Pearson r = {correlation:.3f}\n"
                    "Descriptive only (n = 4)",
                    transform=ax.transAxes,
                    va="top",
                    fontsize=9,
                    color="#555555",
                )

            ax.set_xlabel(f"Clean {label} (%)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{label}: {outcome_label}")
            ax.margins(x=0.25, y=0.35)
            ax.grid(alpha=0.3)

    fig.suptitle(
        "Relationship between clean performance and robustness",
        fontsize=15,
        fontweight="bold",
    )

    export(
        fig,
        "baseline_robustness_relationship",
        "Descriptive relationships between clean performance "
        "and mean absolute loss or retained performance. "
        "Each point represents one classifier. Correlations "
        "are descriptive and are not inferential tests.",
        inventory,
    )

    relationships = pd.DataFrame(rows)

    require(
        len(relationships) == 4,
        "Incorrect baseline relationship coverage."
    )

    print(
        "\n7.5.2 - Analyze baseline-robustness relationships: PASSED"
    )

    return relationships


# 9. Task 7.5.3 - Document classifier findings

def document_findings(summary, relationships):

    primary = summary.sort_values(
        "mean_macro_f1_loss"
    )

    best_clean = summary.loc[
        summary["clean_macro_f1"].idxmax()
    ]

    best_degraded = summary.loc[
        summary["mean_degraded_macro_f1"].idxmax()
    ]

    best_absolute = summary.loc[
        summary["mean_macro_f1_loss"].idxmin()
    ]

    best_relative = summary.loc[
        summary["mean_macro_f1_retained"].idxmax()
    ]

    lines = [
        "# Task 7.5 - Classifier Robustness Findings",
        "",
        "## 1. Analytical scope",
        "",
        "Four classifiers were compared across 25 codec "
        "conditions using the existing mismatched evaluation "
        "results. Each condition-level performance estimate "
        "was calculated across 100 frozen partitions.",
        "",
        "Clean and identity controls were excluded from the "
        "overall codec robustness averages.",
        "",
        "## 2. Macro-F1 robustness summary",
        "",
        "| Classifier | Clean macro-F1 | Mean degraded "
        "macro-F1 | Mean loss (pp) | Retained performance |",
        "|---|---:|---:|---:|---:|",
    ]

    for row in primary.to_dict("records"):

        lines.append(
            f"| {row['classifier']} "
            f"| {row['clean_macro_f1'] * 100:.2f}% "
            f"| {row['mean_degraded_macro_f1'] * 100:.2f}% "
            f"| {row['mean_macro_f1_loss'] * 100:.2f} "
            f"| {row['mean_macro_f1_retained'] * 100:.2f}% |"
        )

    lines.extend([
        "",
        "## 3. Accuracy robustness summary",
        "",
        "| Classifier | Clean accuracy | Mean degraded "
        "accuracy | Mean loss (pp) | Retained performance |",
        "|---|---:|---:|---:|---:|",
    ])

    for row in summary.to_dict("records"):

        lines.append(
            f"| {row['classifier']} "
            f"| {row['clean_accuracy'] * 100:.2f}% "
            f"| {row['mean_degraded_accuracy'] * 100:.2f}% "
            f"| {row['mean_accuracy_loss'] * 100:.2f} "
            f"| {row['mean_accuracy_retained'] * 100:.2f}% |"
        )

    lines.extend([
        "",
        "## 4. Principal classifier findings",
        "",
        f"- The highest clean macro-F1 was obtained by "
        f"{best_clean['classifier']} "
        f"({best_clean['clean_macro_f1'] * 100:.2f}%).",
        "",
        f"- The highest mean degraded macro-F1 was obtained "
        f"by {best_degraded['classifier']} "
        f"({best_degraded['mean_degraded_macro_f1'] * 100:.2f}%).",
        "",
        f"- The smallest mean absolute macro-F1 loss was "
        f"observed for {best_absolute['classifier']} "
        f"({best_absolute['mean_macro_f1_loss'] * 100:.2f} pp).",
        "",
        f"- The highest mean relative macro-F1 retention "
        f"was observed for {best_relative['classifier']} "
        f"({best_relative['mean_macro_f1_retained'] * 100:.2f}%).",
        "",
        "These measures represent different properties. "
        "High absolute recognition performance does not "
        "necessarily imply low degradation sensitivity.",
        "",
        "## 5. Condition-specific macro-F1 rankings",
        "",
        "| Classifier | Highest performance | Smallest "
        "absolute loss | Highest retention |",
        "|---|---:|---:|---:|",
    ])

    for row in summary.to_dict("records"):

        lines.append(
            f"| {row['classifier']} "
            f"| {row['macro_f1_performance_first_places']} "
            f"| {row['macro_f1_robustness_first_places']} "
            f"| {row['macro_f1_retention_first_places']} |"
        )

    lines.extend([
        "",
        "Counts represent first-place rankings across the "
        "25 codec conditions. Tied first places are counted "
        "for every tied classifier.",
        "",
        "## 6. Worst observed degradation conditions",
        "",
        "| Classifier | Condition | Maximum macro-F1 loss (pp) |",
        "|---|---|---:|",
    ])

    for row in summary.to_dict("records"):

        condition = row["worst_macro_f1_condition"]

        lines.append(
            f"| {row['classifier']} "
            f"| {CONDITION_LABELS[condition]} "
            f"| {row['maximum_macro_f1_loss'] * 100:.2f} |"
        )

    lines.extend([
        "",
        "## 7. Baseline-robustness relationships",
        "",
        "| Metric | Robustness measure | Pearson r |",
        "|---|---|---:|",
    ])

    for row in relationships.to_dict("records"):

        value = row["pearson_r"]

        correlation = (
            f"{value:.4f}"
            if value is not None and np.isfinite(value)
            else "Undefined"
        )

        lines.append(
            f"| {METRICS[row['metric']]} "
            f"| {row['robustness_measure']} "
            f"| {correlation} |"
        )

    lines.extend([
        "",
        "Only four classifier-level observations were "
        "available. The correlation coefficients were "
        "therefore treated exclusively as descriptive "
        "summaries.",
        "",
        "## 8. Methodological limitations",
        "",
        "- All 25 codec conditions were equally weighted "
        "in the overall classifier averages.",
        "- Codec types contain different numbers of tested "
        "settings, so the overall averages are not "
        "codec-type-balanced.",
        "- Retained performance was calculated using "
        "condition-level mean performance divided by the "
        "corresponding clean mean.",
        "- Absolute losses and relative retention may "
        "produce different robustness rankings.",
        "- Absolute performance loss depends partly on "
        "the starting performance level.",
        "- Rank comparisons used values rounded to "
        "12 decimal places. Ties received the same "
        "minimum rank.",
        "- Correlations based on four classifiers cannot "
        "support population-level generalizations.",
        "- Different classifier-specific PCA settings "
        "and hyperparameters prevent isolation of the "
        "classifier architecture as the sole explanatory "
        "factor.",
        "- Repeated partitions were derived from the "
        "same corpus and are not independent replications.",
        "- No classifier training or feature extraction "
        "was performed during this analysis.",
        "",
        "Broader scientific interpretation is reserved "
        "for the consolidated findings and discussion.",
    ])

    FINDINGS.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    require(
        FINDINGS.stat().st_size > 0,
        "Classifier findings documentation export failed."
    )

    print("\n7.5.3 - Document classifier findings: PASSED")


# 10. Final validation and execution

def main():

    print("TASK 7.5 - CLASSIFIER ROBUSTNESS ANALYSIS")
    print("=" * 70)

    baseline, degraded, hashes, verification = (
        load_robustness_inputs()
    )

    data, maximum_error = calculate_robustness(
        baseline,
        degraded,
    )

    summary = summarize_classifiers(data)

    codec_summary = summarize_codecs(data)

    inventory = []
    tables = []

    # 10.1 Classifier robustness figures are generated

    visualize_absolute_losses(
        summary,
        inventory,
    )

    visualize_retained_performance(
        data,
        summary,
        inventory,
    )

    visualize_rankings(
        data=data,
        rank_type="performance",
        title="Classifier performance rankings by codec condition",
        name="condition_specific_classifier_rankings",
        caption=(
            "Condition-specific rankings based on absolute "
            "degraded recognition performance. Rank 1 "
            "indicates the highest performance."
        ),
        inventory=inventory,
    )

    visualize_rankings(
        data=data,
        rank_type="robustness",
        title="Classifier robustness rankings by codec condition",
        name="condition_specific_robustness_rankings",
        caption=(
            "Condition-specific rankings based on absolute "
            "performance loss relative to each classifier's "
            "clean baseline. Rank 1 indicates the smallest loss."
        ),
        inventory=inventory,
    )

    visualize_codec_robustness(
        codec_summary,
        inventory,
    )

    tables.extend([
        save_table(
            data,
            "classifier_condition_robustness.csv",
        ),
        save_table(
            summary,
            "classifier_robustness_summary.csv",
        ),
        save_table(
            codec_summary,
            "codec_classifier_robustness_summary.csv",
        ),
    ])

    print("\n7.5.1 - Compare classifier robustness: PASSED")

    # 10.2 Baseline-robustness relationships are analyzed

    relationships = analyze_baseline_relationship(
        summary,
        inventory,
    )

    tables.append(
        save_table(
            relationships,
            "baseline_robustness_relationships.csv",
        )
    )

    # 10.3 Classifier findings are documented

    document_findings(
        summary,
        relationships,
    )

    # 10.4 Generated outputs are verified

    figure_files = [
        filename
        for figure in inventory
        for filename in figure["files"]
    ]

    require(
        len(inventory) == 6
        and len(figure_files)
            == len(set(figure_files))
            == 6,
        "Incorrect figure inventory."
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

    for name, checksum in hashes.items():

        require(
            sha256(ROOT / name) == checksum,
            f"Source artifact changed: {name}"
        )

    # 10.5 The verification report is generated

    report = {
        "task": "7.5",
        "status": "PASSED",
        "activities": {
            "7.5.1": "PASSED",
            "7.5.2": "PASSED",
            "7.5.3": "PASSED",
        },
        "classifiers": CLASSIFIERS,
        "codec_conditions": len(CODECS),
        "classifier_condition_comparisons": len(data),
        "classifier_summaries": len(summary),
        "codec_classifier_summaries": len(codec_summary),
        "baseline_relationships": len(relationships),
        "partitions_per_condition": 100,
        "primary_metric": "macro_f1",
        "secondary_metric": "accuracy",
        "absolute_loss_definition": (
            "clean_mean_minus_degraded_mean"
        ),
        "retention_definition": (
            "degraded_mean_divided_by_clean_mean"
        ),
        "condition_weighting": "equal",
        "clean_and_identity_excluded_from_codec_averages": True,
        "performance_ranking": "highest_degraded_performance",
        "absolute_robustness_ranking": "smallest_absolute_loss",
        "relative_robustness_ranking": "highest_retention",
        "rank_tie_method": "min",
        "rank_rounding_decimals": RANK_DECIMALS,
        "correlation_method": "pearson_descriptive_only",
        "correlation_sample_size": 4,
        "maximum_robustness_reconstruction_error": (
            maximum_error
        ),
        "numerical_tolerance": TOLERANCE,
        "input_verification": verification,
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
        "source_files_unchanged": True,
        "model_training_performed": False,
        "feature_extraction_performed": False,
        "discrepancies": 0,
    }

    write_json(REPORT, report)

    # 10.6 Principal scientific findings are displayed

    print("\nCLASSIFIER ROBUSTNESS - MACRO-F1")

    display = summary[
        [
            "classifier",
            "clean_macro_f1",
            "mean_degraded_macro_f1",
            "mean_macro_f1_loss",
            "mean_macro_f1_retained",
        ]
    ].copy()

    display = display.sort_values(
        "mean_macro_f1_loss"
    )

    display["clean_macro_f1_pct"] = (
        display.pop("clean_macro_f1") * 100
    )

    display["degraded_macro_f1_pct"] = (
        display.pop("mean_degraded_macro_f1") * 100
    )

    display["mean_loss_pp"] = (
        display.pop("mean_macro_f1_loss") * 100
    )

    display["retained_pct"] = (
        display.pop("mean_macro_f1_retained") * 100
    )

    print(
        display.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nCLASSIFIER ROBUSTNESS - ACCURACY")

    display = summary[
        [
            "classifier",
            "clean_accuracy",
            "mean_degraded_accuracy",
            "mean_accuracy_loss",
            "mean_accuracy_retained",
        ]
    ].copy()

    display = display.sort_values(
        "mean_accuracy_loss"
    )

    for column in display.columns:

        if column != "classifier":
            display[column] *= 100

    print(
        display.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nMACRO-F1 CONDITION-SPECIFIC FIRST PLACES")

    print(
        summary[
            [
                "classifier",
                "macro_f1_performance_first_places",
                "macro_f1_robustness_first_places",
                "macro_f1_retention_first_places",
            ]
        ].to_string(index=False)
    )

    print("\nWORST MACRO-F1 CONDITIONS")

    worst = summary[
        [
            "classifier",
            "worst_macro_f1_condition",
            "maximum_macro_f1_loss",
        ]
    ].copy()

    worst["maximum_loss_pp"] = (
        worst.pop("maximum_macro_f1_loss") * 100
    )

    print(
        worst.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nBASELINE-ROBUSTNESS RELATIONSHIPS")

    print(
        relationships.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nFINAL VALIDATION SUMMARY")
    print("=" * 70)
    print("Activities executed: 3")
    print("Classifiers compared: 4")
    print("Codec conditions analyzed: 25")
    print("Classifier-condition comparisons: 100")
    print("Classifier summaries: 4")
    print("Codec-classifier summaries: 36")
    print("Baseline-robustness relationships: 4")
    print("Figures generated:", len(inventory))
    print("Figure exports:", len(figure_files))
    print("Analytical tables:", len(tables))
    print("Source files unchanged: Yes")
    print("Model training performed: No")
    print("Feature extraction performed: No")
    print("Discrepancies: 0")

    print("\nGENERATED DOCUMENTATION")
    print(relative(FINDINGS))
    print(relative(REPORT))

    print("\nTASK 7.5: PASSED")


if __name__ == "__main__":
    main()