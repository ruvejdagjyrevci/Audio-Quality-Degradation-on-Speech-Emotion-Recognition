# Task 7.7 - Emotion-level and confusion-matrix analysis

import itertools
import json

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
    CONDITIONS,
    CODECS,
    CODEC_GROUPS,
    CONDITION_LABELS,
    PARTITION_IDS,
    EMOTIONS,
    EMOTION_LABELS,
    EMOTION_COLORS,
    PERFORMANCE_CMAP,
    CONFUSION_CMAP,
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
    verify_keys,
    summarize,
    get_bitrate,
    BITRATE_GROUPS,
)

import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.colors import Normalize


# 1. Project configuration

CATEGORY = "emotion_level"
CONFUSION_CATEGORY = "confusion_matrices"

REPORT = VALIDATION / "emotion_analysis_verification.json"
FINDINGS = DOCUMENTATION / "emotion_analysis_findings.md"

RESULTS = TASK6 / "results"

PARTITION_EMOTIONS = RESULTS / "partition_emotion_f1.csv"
AGGREGATED_EMOTIONS = RESULTS / "aggregated_emotion_f1.csv"
PAIRED_EMOTIONS = RESULTS / "paired_emotion_differences.csv"

EMOTION_DIFFERENCES = (
    RESULTS / "aggregated_emotion_differences.csv"
)

CONFUSION_MATRICES = (
    RESULTS / "aggregated_confusion_matrices.csv"
)

EMOTION_REPORT = (
    TASK6 / "validation/emotion_metrics_verification.json"
)

EMOTION_KEYS = [
    "classifier",
    "condition",
    "emotion",
]

PARTITION_KEYS = [
    "classifier",
    "condition",
    "partition",
    "emotion",
]

CONFUSION_KEYS = [
    "classifier",
    "condition",
    "true_emotion",
    "predicted_emotion",
]

NORMALIZATION = "mean_partition_row_fraction"

CLASSIFIER_FILENAMES = {
    "SVM": "svm",
    "MLP": "mlp",
    "Random Forest": "random_forest",
    "k-NN": "knn",
}

STATISTICS = ["mean", "std", "p025", "p975"]


# 2. Figure exports are generated and verified

def export(fig, category, name, caption, inventory):

    path = FIGURES / category / f"{name}.png"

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
        "category": category,
        "caption": caption,
        "files": [filename],
        "sha256": {
            filename: sha256(path)
        },
    })

    plt.close(fig)

    print(f"Generated: {name} [PNG]")


# 3. Numerical verification utilities

def check_close(calculated, stored, description):

    calculated = np.asarray(calculated, dtype=float)
    stored = np.asarray(stored, dtype=float)

    require(
        calculated.shape == stored.shape
        and np.isfinite(calculated).all()
        and np.isfinite(stored).all(),
        f"Invalid numerical values: {description}"
    )

    error = float(
        np.max(np.abs(calculated - stored))
    )

    require(
        error <= TOLERANCE,
        f"Numerical mismatch: {description}, error={error}"
    )

    return error


def verify_emotion_statistics(
    records,
    aggregated,
    value_column,
    prefix,
):

    lookup = aggregated.set_index(EMOTION_KEYS)

    maximum_error = 0.0
    checks = 0

    for key, group in records.groupby(EMOTION_KEYS):

        require(
            len(group) == 100
            and group["partition"].nunique() == 100
            and int(lookup.loc[key, "n_partitions"]) == 100,
            f"Incomplete emotion group: {key}"
        )

        expected = summarize(
            group[value_column].to_numpy(dtype=float)
        )

        for statistic, value in expected.items():

            stored = lookup.loc[
                key,
                f"{prefix}_{statistic}",
            ]

            error = check_close(
                value,
                stored,
                f"{key}, {prefix}_{statistic}",
            )

            maximum_error = max(
                maximum_error,
                error,
            )

            checks += 1

    return maximum_error, checks


# 4. Emotion-level source datasets are loaded

def load_emotion_inputs():

    source, _, hashes, verification = load_inputs()

    preparation = read_json(PREPARATION_REPORT)

    paths = [
        PARTITION_EMOTIONS,
        AGGREGATED_EMOTIONS,
        PAIRED_EMOTIONS,
        EMOTION_DIFFERENCES,
        CONFUSION_MATRICES,
        EMOTION_REPORT,
    ]

    for path in paths:

        checksum = sha256(path)

        require(
            checksum
            == preparation["input_sha256"][relative(path)],
            f"Source checksum mismatch: {path.name}"
        )

        hashes[relative(path)] = checksum

    report = read_json(EMOTION_REPORT)

    require(
        report["status"] == "PASSED",
        "Task 6.7 verification did not pass."
    )

    partition = read_csv(PARTITION_EMOTIONS)
    aggregated = read_csv(AGGREGATED_EMOTIONS)
    paired = read_csv(PAIRED_EMOTIONS)
    differences = read_csv(EMOTION_DIFFERENCES)
    confusion = read_csv(CONFUSION_MATRICES)

    require(
        len(partition) == 64800
        and len(aggregated) == 648
        and len(paired) == 62400
        and len(differences) == 624
        and len(confusion) == 3888,
        "Incorrect emotion-level dataset sizes."
    )

    non_clean = [
        condition
        for condition in CONDITIONS
        if condition != "clean"
    ]

    verify_keys(
        partition,
        PARTITION_KEYS,
        set(itertools.product(
            CLASSIFIERS,
            CONDITIONS,
            PARTITION_IDS,
            EMOTIONS,
        )),
        "Partition emotion scores",
    )

    verify_keys(
        aggregated,
        EMOTION_KEYS,
        set(itertools.product(
            CLASSIFIERS,
            CONDITIONS,
            EMOTIONS,
        )),
        "Aggregated emotion scores",
    )

    verify_keys(
        paired,
        PARTITION_KEYS,
        set(itertools.product(
            CLASSIFIERS,
            non_clean,
            PARTITION_IDS,
            EMOTIONS,
        )),
        "Paired emotion differences",
    )

    verify_keys(
        differences,
        EMOTION_KEYS,
        set(itertools.product(
            CLASSIFIERS,
            non_clean,
            EMOTIONS,
        )),
        "Aggregated emotion differences",
    )

    verify_keys(
        confusion,
        CONFUSION_KEYS,
        set(itertools.product(
            CLASSIFIERS,
            CONDITIONS,
            EMOTIONS,
            EMOTIONS,
        )),
        "Aggregated confusion matrices",
    )

    print("Partition emotion scores: 64800/64800 VERIFIED")
    print("Aggregated emotion groups: 648/648 VERIFIED")
    print("Paired emotion differences: 62400/62400 VERIFIED")
    print("Aggregated emotion differences: 624/624 VERIFIED")
    print("Aggregated confusion cells: 3888/3888 VERIFIED")

    return (
        source,
        partition,
        aggregated,
        paired,
        differences,
        confusion,
        hashes,
        verification,
    )


# 5. Emotion scores and paired differences are independently verified

def verify_emotion_data(
    source,
    partition,
    aggregated,
    paired,
    differences,
):

    scores = partition["f1"].to_numpy(dtype=float)

    require(
        np.isfinite(scores).all()
        and (scores >= 0).all()
        and (scores <= 1).all(),
        "Invalid partition-level emotion F1 scores."
    )

    support = partition["support"].to_numpy(dtype=float)

    require(
        np.isfinite(support).all()
        and (support > 0).all()
        and (support == np.floor(support)).all(),
        "Invalid emotion support counts."
    )

    # 5.1 Original per-emotion F1 scores are reconstructed

    records = []

    for row in source.to_dict("records"):

        values = json.loads(
            row["test_f1_per_class_json"]
        )

        require(
            set(values) == set(EMOTIONS),
            "Incorrect original emotion mapping."
        )

        for emotion in EMOTIONS:

            records.append({
                "classifier": row["classifier"],
                "condition": row["condition"],
                "partition": row["partition"],
                "emotion": emotion,
                "original_f1": float(values[emotion]),
            })

    original = pd.DataFrame(records)

    comparison = partition.merge(
        original,
        on=PARTITION_KEYS,
        validate="one_to_one",
    )

    require(
        len(comparison) == 64800,
        "Incomplete original emotion-score verification."
    )

    original_error = check_close(
        comparison["f1"],
        comparison["original_f1"],
        "Original emotion F1 scores",
    )

    # 5.2 Macro-F1 is reconstructed from the six emotion scores

    reconstructed_macro = partition.groupby(
        ["classifier", "condition", "partition"],
        as_index=False,
    ).agg(
        reconstructed_macro_f1=("f1", "mean")
    )

    macro_comparison = source.merge(
        reconstructed_macro,
        on=["classifier", "condition", "partition"],
        validate="one_to_one",
    )

    require(
        len(macro_comparison) == 10800,
        "Incomplete macro-F1 reconstruction."
    )

    macro_error = check_close(
        macro_comparison["test_macro_f1"],
        macro_comparison["reconstructed_macro_f1"],
        "Macro-F1 reconstruction",
    )

    # 5.3 Emotion-level aggregate statistics are verified

    aggregation_error, aggregation_checks = (
        verify_emotion_statistics(
            partition,
            aggregated,
            "f1",
            "f1",
        )
    )

    # 5.4 Emotion support remains identical across conditions

    support_groups = partition.groupby(
        ["partition", "emotion"]
    )["support"].nunique()

    require(
        (support_groups == 1).all(),
        "Test emotion support varies between evaluations."
    )

    reconstructed_support = partition.groupby(
        EMOTION_KEYS,
        as_index=False,
    ).agg(
        reconstructed_support=("support", "sum")
    )

    support_comparison = aggregated.merge(
        reconstructed_support,
        on=EMOTION_KEYS,
        validate="one_to_one",
    )

    check_close(
        support_comparison["support_total"],
        support_comparison["reconstructed_support"],
        "Aggregated emotion support",
    )

    # 5.5 Paired differences are reconstructed

    baseline = partition.loc[
        partition["condition"] == "clean",
        [
            "classifier",
            "partition",
            "emotion",
            "f1",
        ],
    ].rename(columns={
        "f1": "clean_f1"
    })

    reconstructed = partition.loc[
        partition["condition"] != "clean",
        PARTITION_KEYS + ["f1"],
    ].merge(
        baseline,
        on=["classifier", "partition", "emotion"],
        validate="many_to_one",
    )

    reconstructed["delta_f1"] = (
        reconstructed["f1"]
        - reconstructed["clean_f1"]
    )

    comparison = paired.merge(
        reconstructed[
            PARTITION_KEYS + ["delta_f1"]
        ],
        on=PARTITION_KEYS,
        suffixes=("_saved", "_reconstructed"),
        validate="one_to_one",
    )

    require(
        len(comparison) == 62400,
        "Incomplete paired emotion verification."
    )

    paired_error = check_close(
        comparison["delta_f1_saved"],
        comparison["delta_f1_reconstructed"],
        "Paired emotion differences",
    )

    difference_error, difference_checks = (
        verify_emotion_statistics(
            reconstructed,
            differences,
            "delta_f1",
            "delta_f1",
        )
    )

    # 5.6 The identity emotion control is verified

    identity = reconstructed.loc[
        reconstructed["condition"] == "identity"
    ]

    require(
        len(identity) == 2400
        and (identity["delta_f1"] == 0).all(),
        "Identity emotion scores differ from clean."
    )

    print("Original emotion scores: 64800/64800 VERIFIED")
    print("Macro-F1 reconstructions: 10800/10800 VERIFIED")
    print("Identity emotion comparisons: 2400/2400 VERIFIED")

    return {
        "original_f1_maximum_error": original_error,
        "macro_f1_maximum_error": macro_error,
        "emotion_aggregation_maximum_error": aggregation_error,
        "paired_emotion_maximum_error": paired_error,
        "difference_aggregation_maximum_error": difference_error,
        "emotion_aggregation_statistics_checked": (
            aggregation_checks
        ),
        "difference_aggregation_statistics_checked": (
            difference_checks
        ),
        "identity_emotion_pairs_verified": len(identity),
    }


# 6. Existing aggregated confusion matrices are verified

def get_matrix(confusion, classifier, condition, column):

    subset = confusion.loc[
        (confusion["classifier"] == classifier)
        & (confusion["condition"] == condition)
    ]

    matrix = subset.pivot(
        index="true_emotion",
        columns="predicted_emotion",
        values=column,
    ).loc[EMOTIONS, EMOTIONS]

    return matrix.to_numpy(dtype=float)


def verify_confusion_data(confusion, aggregated):

    maximum_error = 0.0

    support_lookup = aggregated.set_index(
        EMOTION_KEYS
    )["support_total"]

    for classifier, condition in itertools.product(
        CLASSIFIERS,
        CONDITIONS,
    ):

        group = confusion.loc[
            (confusion["classifier"] == classifier)
            & (confusion["condition"] == condition)
        ]

        require(
            len(group) == 36
            and (group["n_partitions"] == 100).all(),
            f"Incomplete confusion matrix: "
            f"{classifier}, {condition}"
        )

        counts = get_matrix(
            confusion,
            classifier,
            condition,
            "count",
        )

        require(
            np.isfinite(counts).all()
            and (counts >= 0).all()
            and (counts == np.floor(counts)).all(),
            "Invalid aggregated confusion counts."
        )

        support = counts.sum(axis=1)

        expected_support = np.asarray([
            support_lookup.loc[
                classifier,
                condition,
                emotion,
            ]
            for emotion in EMOTIONS
        ], dtype=float)

        require(
            (support > 0).all(),
            "Zero confusion-matrix row support."
        )

        check_close(
            support,
            expected_support,
            "Confusion row support",
        )

        recorded_support = get_matrix(
            confusion,
            classifier,
            condition,
            "true_class_support",
        )

        check_close(
            recorded_support,
            np.repeat(support[:, None], 6, axis=1),
            "Recorded confusion row support",
        )

        pooled = get_matrix(
            confusion,
            classifier,
            condition,
            "pooled_row_fraction",
        )

        mean_partition = get_matrix(
            confusion,
            classifier,
            condition,
            NORMALIZATION,
        )

        pooled_error = check_close(
            pooled,
            counts / support[:, None],
            "Pooled confusion normalization",
        )

        require(
            np.isfinite(mean_partition).all()
            and (mean_partition >= -TOLERANCE).all()
            and (mean_partition <= 1 + TOLERANCE).all(),
            "Invalid mean partition confusion fractions."
        )

        row_error = check_close(
            mean_partition.sum(axis=1),
            np.ones(6),
            "Mean partition normalization",
        )

        maximum_error = max(
            maximum_error,
            pooled_error,
            row_error,
        )

    # 6.1 Clean and identity confusion matrices are compared

    for classifier in CLASSIFIERS:

        for column in [
            "count",
            "pooled_row_fraction",
            NORMALIZATION,
        ]:

            check_close(
                get_matrix(
                    confusion,
                    classifier,
                    "identity",
                    column,
                ),
                get_matrix(
                    confusion,
                    classifier,
                    "clean",
                    column,
                ),
                f"Identity confusion control: {classifier}",
            )

    print("Aggregated confusion matrices: 108/108 VERIFIED")
    print("Clean-identity confusion matrix pairs: 4/4 VERIFIED")

    return maximum_error


# 7. Emotion-level performance and vulnerability are consolidated

def build_emotion_summary(aggregated, differences):

    difference_columns = [
        f"delta_f1_{statistic}"
        for statistic in STATISTICS
    ]

    combined = aggregated.merge(
        differences[
            EMOTION_KEYS + difference_columns
        ],
        on=EMOTION_KEYS,
        how="left",
        validate="one_to_one",
    )

    combined.loc[
        combined["condition"] == "clean",
        difference_columns,
    ] = 0.0

    require(
        not combined[difference_columns].isna().any().any(),
        "Missing emotion differences."
    )

    baseline = combined.loc[
        combined["condition"] == "clean",
        ["classifier", "emotion", "f1_mean"],
    ].rename(columns={
        "f1_mean": "clean_f1_mean"
    })

    combined = combined.merge(
        baseline,
        on=["classifier", "emotion"],
        validate="many_to_one",
    )

    check_close(
        combined["f1_mean"] - combined["clean_f1_mean"],
        combined["delta_f1_mean"],
        "Consolidated emotion differences",
    )

    combined["f1_loss"] = -combined["delta_f1_mean"]

    codec_lookup = {
        condition: codec
        for codec, conditions in CODEC_GROUPS.items()
        for condition in conditions
    }

    combined["codec"] = combined["condition"].map(
        codec_lookup
    ).fillna("control")

    degraded = combined.loc[
        combined["condition"].isin(CODECS)
    ].copy()

    require(
        len(combined) == 648
        and len(degraded) == 600,
        "Incorrect emotion analysis coverage."
    )

    vulnerability = degraded.groupby(
        "emotion",
        as_index=False,
    ).agg(
        comparisons=("condition", "size"),
        mean_clean_f1=("clean_f1_mean", "mean"),
        mean_degraded_f1=("f1_mean", "mean"),
        mean_f1_loss=("f1_loss", "mean"),
        median_f1_loss=("f1_loss", "median"),
        maximum_f1_loss=("f1_loss", "max"),
        minimum_f1_loss=("f1_loss", "min"),
    )

    vulnerability["vulnerability_rank"] = (
        vulnerability["mean_f1_loss"]
        .round(12)
        .rank(method="min", ascending=False)
        .astype(int)
    )

    vulnerability = vulnerability.sort_values([
        "vulnerability_rank",
        "emotion",
    ]).reset_index(drop=True)

    classifier_summary = degraded.groupby(
        ["classifier", "emotion"],
        as_index=False,
    ).agg(
        conditions=("condition", "nunique"),
        clean_f1=("clean_f1_mean", "mean"),
        mean_degraded_f1=("f1_mean", "mean"),
        mean_f1_loss=("f1_loss", "mean"),
        maximum_f1_loss=("f1_loss", "max"),
    )

    codec_summary = degraded.groupby(
        ["codec", "emotion"],
        as_index=False,
    ).agg(
        comparisons=("condition", "size"),
        mean_f1=("f1_mean", "mean"),
        mean_f1_loss=("f1_loss", "mean"),
        maximum_f1_loss=("f1_loss", "max"),
    )

    require(
        len(vulnerability) == 6
        and len(classifier_summary) == 24
        and len(codec_summary) == 54,
        "Incorrect vulnerability summary coverage."
    )

    require(
        (vulnerability["comparisons"] == 100).all()
        and (classifier_summary["conditions"] == 25).all(),
        "Incomplete vulnerability comparison coverage."
    )

    return (
        combined,
        degraded,
        vulnerability,
        classifier_summary,
        codec_summary,
    )


# 8. Shared annotated heatmap visualization utility

def draw_matrix(
    ax,
    values,
    x_labels,
    y_labels,
    cmap,
    vmin,
    vmax,
    decimals=1,
    font_size=8,
):

    require(
        np.isfinite(values).all(),
        "Non-finite heatmap values."
    )

    norm = Normalize(
        vmin=vmin,
        vmax=vmax,
    )

    image = ax.imshow(
        values,
        cmap=cmap,
        norm=norm,
        aspect="auto",
        interpolation="nearest",
    )

    for i, j in np.ndindex(values.shape):

        value = values[i, j]

        red, green, blue, _ = image.cmap(
            norm(value)
        )

        luminance = (
            0.299 * red
            + 0.587 * green
            + 0.114 * blue
        )

        ax.text(
            j,
            i,
            f"{value:.{decimals}f}",
            ha="center",
            va="center",
            fontsize=font_size,
            color=(
                "black"
                if luminance > 0.52
                else "white"
            ),
        )

    ax.set_xticks(
        np.arange(len(x_labels)),
        x_labels,
    )

    ax.set_yticks(
        np.arange(len(y_labels)),
        y_labels,
    )

    ax.tick_params(
        axis="both",
        length=0,
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    return image


# 9. Task 7.7.1 - Analyze emotion-level performance

def visualize_emotion_performance(combined, inventory):

    # 9.1 Clean emotion performance

    clean = combined.loc[
        combined["condition"] == "clean"
    ].pivot(
        index="emotion",
        columns="classifier",
        values="f1_mean",
    ).loc[EMOTIONS, CLASSIFIERS]

    fig, ax = plt.subplots(
        figsize=(9, 6),
        layout="constrained",
    )

    image = draw_matrix(
        ax,
        clean.to_numpy() * 100,
        ["SVM", "MLP", "Random\nForest", "k-NN"],
        [EMOTION_LABELS[e] for e in EMOTIONS],
        PERFORMANCE_CMAP,
        0,
        100,
        decimals=2,
        font_size=11,
    )

    ax.set_title("Clean-speech emotion recognition performance")

    ax.set_xlabel("Classifier")
    ax.set_ylabel("Emotion")

    fig.colorbar(
        image,
        ax=ax,
        label="Mean emotion F1 (%)",
    )

    export(
        fig,
        CATEGORY,
        "clean_emotion_f1_heatmap",
        "Mean per-emotion F1 across 100 clean-test partitions.",
        inventory,
    )

    # 9.2 Emotion performance across all conditions

    visualize_emotion_condition_heatmap(
        combined,
        "f1_mean",
        "Emotion recognition performance across audio conditions",
        "Mean emotion F1 (%)",
        PERFORMANCE_CMAP,
        0,
        100,
        "emotion_condition_f1_heatmaps",
        "Per-emotion F1 across all classifiers and "
        "27 evaluation conditions.",
        inventory,
    )

    print("\n7.7.1 - Analyze emotion-level performance: PASSED")


def visualize_emotion_condition_heatmap(
    data,
    column,
    title,
    colorbar_label,
    cmap,
    vmin,
    vmax,
    name,
    caption,
    inventory,
):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 16),
        sharey=True,
        layout="constrained",
    )

    for ax, classifier in zip(
        axes.flat,
        CLASSIFIERS,
    ):

        matrix = data.loc[
            data["classifier"] == classifier
        ].pivot(
            index="condition",
            columns="emotion",
            values=column,
        ).loc[CONDITIONS, EMOTIONS]

        values = matrix.to_numpy(dtype=float) * 100

        require(
            values.shape == (27, 6),
            "Incorrect emotion-condition heatmap shape."
        )

        image = draw_matrix(
            ax,
            values,
            EMOTIONS,
            [
                CONDITION_LABELS[condition]
                for condition in CONDITIONS
            ],
            cmap,
            vmin,
            vmax,
            decimals=1,
            font_size=8,
        )

        ax.set_title(classifier)
        ax.set_xlabel("Emotion")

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
                    linewidth=0.8,
                )

    fig.colorbar(
        image,
        ax=axes,
        shrink=0.75,
        label=colorbar_label,
    )

    fig.suptitle(
        title,
        fontsize=16,
        fontweight="bold",
    )

    export(
        fig,
        CATEGORY,
        name,
        caption,
        inventory,
    )


# 10. Task 7.7.2 - Analyze emotion vulnerability

def visualize_vulnerability(
    combined,
    degraded,
    vulnerability,
    classifier_summary,
    inventory,
):

    # 10.1 Emotion-specific degradation losses

    maximum = float(
        np.abs(combined["f1_loss"]).max() * 100
    )

    limit = max(
        10,
        np.ceil(maximum / 10) * 10,
    )

    visualize_emotion_condition_heatmap(
        combined,
        "f1_loss",
        "Emotion-specific degradation losses",
        "Clean minus condition F1 (pp)",
        "RdBu_r",
        -limit,
        limit,
        "emotion_degradation_loss_heatmaps",
        "Mean emotion F1 losses relative to clean speech. "
        "Positive values indicate deterioration and "
        "negative values indicate improvement.",
        inventory,
    )

    # 10.2 Overall emotion vulnerability ranking

    fig, ax = plt.subplots(
        figsize=(10, 6),
        layout="constrained",
    )

    positions = np.arange(len(vulnerability))

    ax.barh(
        positions,
        vulnerability["mean_f1_loss"] * 100,
        color=[
            EMOTION_COLORS[emotion]
            for emotion in vulnerability["emotion"]
        ],
        alpha=0.65,
        height=0.6,
        label="Mean across classifiers and codec conditions",
    )

    offsets = np.linspace(
        -0.22,
        0.22,
        len(CLASSIFIERS),
    )

    for classifier, offset in zip(
        CLASSIFIERS,
        offsets,
    ):

        group = classifier_summary.loc[
            classifier_summary["classifier"] == classifier
        ].set_index("emotion").loc[
            vulnerability["emotion"].tolist()
        ]

        ax.scatter(
            group["mean_f1_loss"] * 100,
            positions + offset,
            color=CLASSIFIER_COLORS[classifier],
            marker=CLASSIFIER_MARKERS[classifier],
            edgecolors="white",
            linewidth=0.5,
            s=45,
            zorder=4,
            label=classifier,
        )

    ax.set_yticks(
        positions,
        [
            EMOTION_LABELS[emotion]
            for emotion in vulnerability["emotion"]
        ],
    )

    ax.invert_yaxis()

    ax.axvline(
        0,
        color="#555555",
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel("Mean emotion F1 loss (pp)")
    ax.set_title("Emotion vulnerability to codec degradation")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="best")

    export(
        fig,
        CATEGORY,
        "emotion_vulnerability_ranking",
        "Emotions ranked by their mean F1 loss across "
        "four classifiers and 25 codec conditions. "
        "Individual classifier averages are shown as points.",
        inventory,
    )

    # 10.3 Emotion vulnerability as a function of bitrate

    fig, axes = plt.subplots(
        3, 2,
        figsize=(13, 11),
        sharey=True,
        layout="constrained",
    )

    condition_means = degraded.groupby(
        ["codec", "condition", "emotion"],
        as_index=False,
    ).agg(
        mean_f1_loss=("f1_loss", "mean")
    )

    for ax, codec in zip(
        axes.flat,
        BITRATE_GROUPS,
    ):

        subset = condition_means.loc[
            condition_means["codec"] == codec
        ].copy()

        subset["bitrate_kbps"] = subset["condition"].map(
            get_bitrate
        )

        for emotion in EMOTIONS:

            group = subset.loc[
                subset["emotion"] == emotion
            ].sort_values("bitrate_kbps")

            ax.plot(
                group["bitrate_kbps"],
                group["mean_f1_loss"] * 100,
                color=EMOTION_COLORS[emotion],
                marker="o",
                markersize=4,
                linewidth=1.8,
            )

        rates = sorted(
            subset["bitrate_kbps"].unique()
        )

        ax.set_xticks(
            rates,
            [f"{rate:g}" for rate in rates],
        )

        ax.axhline(
            0,
            color="#555555",
            linestyle="--",
            linewidth=1,
        )

        ax.set_title(codec)
        ax.set_xlabel("Nominal bitrate (kbps)")
        ax.set_ylabel("Mean emotion F1 loss (pp)")
        ax.grid(alpha=0.3)

    legend_ax = axes.flat[-1]
    legend_ax.axis("off")

    legend_ax.legend(
        handles=[
            Line2D(
                [0], [0],
                color=EMOTION_COLORS[emotion],
                marker="o",
                linewidth=2,
                label=EMOTION_LABELS[emotion],
            )
            for emotion in EMOTIONS
        ],
        loc="upper left",
        fontsize=11,
    )

    legend_ax.text(
        0.05,
        0.08,
        "Each curve represents one emotion.\n"
        "The four classifiers are equally weighted.\n"
        "Bitrate comparisons are codec-specific.",
        transform=legend_ax.transAxes,
        fontsize=10,
        color="#555555",
    )

    fig.suptitle(
        "Emotion vulnerability as a function of codec bitrate",
        fontsize=16,
        fontweight="bold",
    )

    export(
        fig,
        CATEGORY,
        "emotion_vulnerability_bitrate_curves",
        "Mean emotion F1 losses across the four classifiers "
        "for each multi-bitrate codec. Positive values "
        "represent deterioration relative to clean speech.",
        inventory,
    )

    print("\n7.7.2 - Analyze emotion vulnerability: PASSED")


# 11. Task 7.7.3 - Visualize confusion matrices

def visualize_confusion_matrices(confusion, inventory):

    # 11.1 Clean confusion matrices are compared

    fig, axes = plt.subplots(
        2, 2,
        figsize=(11, 10),
        layout="constrained",
    )

    for ax, classifier in zip(
        axes.flat,
        CLASSIFIERS,
    ):

        values = get_matrix(
            confusion,
            classifier,
            "clean",
            NORMALIZATION,
        ) * 100

        image = draw_matrix(
            ax,
            values,
            EMOTIONS,
            EMOTIONS,
            CONFUSION_CMAP,
            0,
            100,
            decimals=1,
            font_size=10,
        )

        ax.set_title(classifier)
        ax.set_xlabel("Predicted emotion")
        ax.set_ylabel("True emotion")

    fig.colorbar(
        image,
        ax=axes,
        shrink=0.8,
        label="Mean row-normalized prediction frequency (%)",
    )

    fig.suptitle(
        "Clean-speech normalized confusion matrices",
        fontsize=16,
        fontweight="bold",
    )

    export(
        fig,
        CATEGORY,
        "clean_confusion_matrices_overview",
        "Clean confusion matrices obtained by averaging "
        "row-normalized matrices across 100 partitions.",
        inventory,
    )

    # 11.2 All 108 classifier-condition matrices are generated

    for classifier, condition in itertools.product(
        CLASSIFIERS,
        CONDITIONS,
    ):

        values = get_matrix(
            confusion,
            classifier,
            condition,
            NORMALIZATION,
        ) * 100

        fig, ax = plt.subplots(
            figsize=(7.5, 6.5),
            layout="constrained",
        )

        image = draw_matrix(
            ax,
            values,
            [EMOTION_LABELS[e] for e in EMOTIONS],
            [EMOTION_LABELS[e] for e in EMOTIONS],
            CONFUSION_CMAP,
            0,
            100,
            decimals=2,
            font_size=10,
        )

        ax.tick_params(
            axis="x",
            labelrotation=35,
        )

        for label in ax.get_xticklabels():

            label.set_horizontalalignment("right")

        ax.set_xlabel("Predicted emotion")
        ax.set_ylabel("True emotion")

        ax.set_title(
            f"{classifier} | {CONDITION_LABELS[condition]}\n"
            "Normalized confusion matrix",
            pad=12,
        )

        fig.colorbar(
            image,
            ax=ax,
            shrink=0.85,
            label="Prediction frequency (%)",
        )

        name = (
            f"{CLASSIFIER_FILENAMES[classifier]}"
            f"_{condition}_confusion_matrix"
        )

        export(
            fig,
            CONFUSION_CATEGORY,
            name,
            f"Mean partition-row-normalized confusion "
            f"matrix for {classifier} under "
            f"{CONDITION_LABELS[condition]}, based on "
            "100 frozen partitions. Rows denote true "
            "emotions and columns denote predictions.",
            inventory,
        )

    print("\n7.7.3 - Visualize confusion matrices: PASSED")


# 12. Task 7.7.4 - Analyze classification error shifts

def analyze_error_shifts(confusion, inventory):

    # 12.1 Every degraded confusion cell is paired with clean

    baseline = confusion.loc[
        confusion["condition"] == "clean",
        [
            "classifier",
            "true_emotion",
            "predicted_emotion",
            NORMALIZATION,
        ],
    ].rename(columns={
        NORMALIZATION: "clean_fraction"
    })

    shifts = confusion.loc[
        confusion["condition"] != "clean",
        CONFUSION_KEYS + [NORMALIZATION],
    ].merge(
        baseline,
        on=[
            "classifier",
            "true_emotion",
            "predicted_emotion",
        ],
        validate="many_to_one",
    ).rename(columns={
        NORMALIZATION: "condition_fraction"
    })

    shifts["delta_fraction"] = (
        shifts["condition_fraction"]
        - shifts["clean_fraction"]
    )

    shifts["cell_type"] = np.where(
        shifts["true_emotion"]
        == shifts["predicted_emotion"],
        "correct_classification",
        "misclassification",
    )

    require(
        len(shifts) == 3744,
        "Incorrect confusion-shift coverage."
    )

    row_sums = shifts.groupby([
        "classifier",
        "condition",
        "true_emotion",
    ])["delta_fraction"].sum()

    shift_error = check_close(
        row_sums.to_numpy(),
        np.zeros(len(row_sums)),
        "Confusion-shift row conservation",
    )

    identity = shifts.loc[
        shifts["condition"] == "identity"
    ]

    require(
        len(identity) == 144
        and (
            np.abs(identity["delta_fraction"])
            <= TOLERANCE
        ).all(),
        "Identity confusion shifts are nonzero."
    )

    codec_shifts = shifts.loc[
        shifts["condition"].isin(CODECS)
    ].copy()

    require(
        len(codec_shifts) == 3600,
        "Incorrect codec confusion-shift coverage."
    )

    # 12.2 Recurring off-diagonal error shifts are summarized

    errors = codec_shifts.loc[
        codec_shifts["cell_type"] == "misclassification"
    ].copy()

    errors["increased"] = (
        errors["delta_fraction"] > TOLERANCE
    )

    errors["decreased"] = (
        errors["delta_fraction"] < -TOLERANCE
    )

    error_summary = errors.groupby(
        ["true_emotion", "predicted_emotion"],
        as_index=False,
    ).agg(
        comparisons=("delta_fraction", "size"),
        mean_clean_fraction=("clean_fraction", "mean"),
        mean_degraded_fraction=("condition_fraction", "mean"),
        mean_shift=("delta_fraction", "mean"),
        maximum_increase=("delta_fraction", "max"),
        maximum_decrease=("delta_fraction", "min"),
        increased_comparisons=("increased", "sum"),
        decreased_comparisons=("decreased", "sum"),
    )

    error_summary["unchanged_comparisons"] = (
        error_summary["comparisons"]
        - error_summary["increased_comparisons"]
        - error_summary["decreased_comparisons"]
    )

    error_summary = error_summary.sort_values(
        "mean_shift",
        ascending=False,
    ).reset_index(drop=True)

    require(
        len(errors) == 3000
        and len(error_summary) == 30
        and (error_summary["comparisons"] == 100).all(),
        "Incorrect error-pattern summary coverage."
    )

    # 12.3 Mean confusion shifts are visualized by classifier

    averaged = codec_shifts.groupby(
        [
            "classifier",
            "true_emotion",
            "predicted_emotion",
        ],
        as_index=False,
    ).agg(
        mean_shift=("delta_fraction", "mean")
    )

    limit = max(
        5,
        np.ceil(
            np.abs(averaged["mean_shift"]).max()
            * 100 / 5
        ) * 5,
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 10),
        layout="constrained",
    )

    for ax, classifier in zip(
        axes.flat,
        CLASSIFIERS,
    ):

        matrix = averaged.loc[
            averaged["classifier"] == classifier
        ].pivot(
            index="true_emotion",
            columns="predicted_emotion",
            values="mean_shift",
        ).loc[EMOTIONS, EMOTIONS]

        image = draw_matrix(
            ax,
            matrix.to_numpy() * 100,
            EMOTIONS,
            EMOTIONS,
            "RdBu_r",
            -limit,
            limit,
            decimals=2,
            font_size=10,
        )

        ax.set_title(classifier)
        ax.set_xlabel("Predicted emotion")
        ax.set_ylabel("True emotion")

    fig.colorbar(
        image,
        ax=axes,
        shrink=0.8,
        label="Condition minus clean prediction frequency (pp)",
    )

    fig.suptitle(
        "Degradation-induced classification error shifts",
        fontsize=16,
        fontweight="bold",
    )

    fig.supxlabel(
        "Positive values indicate increased prediction "
        "frequency. Diagonal changes represent changes "
        "in emotion recall.",
        fontsize=10,
    )

    export(
        fig,
        CATEGORY,
        "classification_error_shift_heatmaps",
        "Mean changes in row-normalized confusion matrices "
        "relative to clean speech, averaged across the "
        "25 codec conditions for each classifier. "
        "Off-diagonal increases indicate more frequent "
        "misclassification.",
        inventory,
    )

    print("\n7.7.4 - Analyze classification error shifts: PASSED")

    return shifts, error_summary, shift_error


# 13. Task 7.7.5 - Document emotion-level findings

def document_findings(
    degraded,
    vulnerability,
    classifier_summary,
    error_summary,
    shifts,
):

    lines = [
        "# Task 7.7 - Emotion-Level Findings",
        "",
        "## 1. Analytical scope",
        "",
        "Six emotion categories were evaluated across four "
        "classifiers, 25 codec conditions and 100 frozen "
        "partitions. Clean and identity recordings were "
        "retained as reference conditions.",
        "",
        "Vulnerability was assessed using the mean "
        "per-emotion F1 loss relative to clean speech.",
        "",
        "## 2. Overall emotion vulnerability",
        "",
        "| Rank | Emotion | Mean clean F1 | Mean degraded "
        "F1 | Mean loss (pp) | Maximum loss (pp) |",
        "|---:|---|---:|---:|---:|---:|",
    ]

    for row in vulnerability.to_dict("records"):

        lines.append(
            f"| {row['vulnerability_rank']} "
            f"| {EMOTION_LABELS[row['emotion']]} "
            f"| {row['mean_clean_f1'] * 100:.2f}% "
            f"| {row['mean_degraded_f1'] * 100:.2f}% "
            f"| {row['mean_f1_loss'] * 100:.2f} "
            f"| {row['maximum_f1_loss'] * 100:.2f} |"
        )

    most_vulnerable = vulnerability.iloc[0]
    least_vulnerable = vulnerability.iloc[-1]

    lines.extend([
        "",
        f"The highest mean F1 loss was observed for "
        f"{EMOTION_LABELS[most_vulnerable['emotion']]} "
        f"({most_vulnerable['mean_f1_loss'] * 100:.2f} pp). "
        f"The smallest mean F1 loss was observed for "
        f"{EMOTION_LABELS[least_vulnerable['emotion']]} "
        f"({least_vulnerable['mean_f1_loss'] * 100:.2f} pp).",
        "",
        "## 3. Classifier-specific emotion vulnerability",
        "",
        "| Classifier | Most vulnerable emotion | Mean loss "
        "(pp) | Least vulnerable emotion | Mean loss (pp) |",
        "|---|---|---:|---|---:|",
    ])

    for classifier in CLASSIFIERS:

        group = classifier_summary.loc[
            classifier_summary["classifier"] == classifier
        ]

        worst = group.loc[group["mean_f1_loss"].idxmax()]
        best = group.loc[group["mean_f1_loss"].idxmin()]

        lines.append(
            f"| {classifier} "
            f"| {EMOTION_LABELS[worst['emotion']]} "
            f"| {worst['mean_f1_loss'] * 100:.2f} "
            f"| {EMOTION_LABELS[best['emotion']]} "
            f"| {best['mean_f1_loss'] * 100:.2f} |"
        )

    lines.extend([
        "",
        "## 4. Largest individual emotion losses",
        "",
        "| Classifier | Condition | Emotion | Clean F1 "
        "| Degraded F1 | Loss (pp) |",
        "|---|---|---|---:|---:|---:|",
    ])

    worst_cases = degraded.nlargest(
        10,
        "f1_loss",
    )

    for row in worst_cases.to_dict("records"):

        lines.append(
            f"| {row['classifier']} "
            f"| {CONDITION_LABELS[row['condition']]} "
            f"| {EMOTION_LABELS[row['emotion']]} "
            f"| {row['clean_f1_mean'] * 100:.2f}% "
            f"| {row['f1_mean'] * 100:.2f}% "
            f"| {row['f1_loss'] * 100:.2f} |"
        )

    lines.extend([
        "",
        "## 5. Recurring increases in misclassification",
        "",
        "Confusion matrices were normalized separately "
        "within each true-emotion row and averaged across "
        "the 100 partitions.",
        "",
        "| True emotion | Predicted emotion | Mean shift "
        "(pp) | Comparisons with increased confusion |",
        "|---|---|---:|---:|",
    ])

    positive_patterns = error_summary.loc[
        error_summary["mean_shift"] > TOLERANCE
    ].head(10)

    for row in positive_patterns.to_dict("records"):

        lines.append(
            f"| {EMOTION_LABELS[row['true_emotion']]} "
            f"| {EMOTION_LABELS[row['predicted_emotion']]} "
            f"| {row['mean_shift'] * 100:.2f} "
            f"| {row['increased_comparisons']}/100 |"
        )

    lines.extend([
        "",
        "## 6. Largest condition-specific error increases",
        "",
        "| Classifier | Condition | True emotion | "
        "Predicted emotion | Increase (pp) |",
        "|---|---|---|---|---:|",
    ])

    largest_shifts = shifts.loc[
        shifts["condition"].isin(CODECS)
        & (shifts["cell_type"] == "misclassification")
        & (shifts["delta_fraction"] > TOLERANCE)
    ].nlargest(
        10,
        "delta_fraction",
    )

    for row in largest_shifts.to_dict("records"):

        lines.append(
            f"| {row['classifier']} "
            f"| {CONDITION_LABELS[row['condition']]} "
            f"| {EMOTION_LABELS[row['true_emotion']]} "
            f"| {EMOTION_LABELS[row['predicted_emotion']]} "
            f"| {row['delta_fraction'] * 100:.2f} |"
        )

    lines.extend([
        "",
        "## 7. Methodological limitations",
        "",
        "- Emotion vulnerability rankings were based on "
        "mean F1 loss, rather than degraded F1 alone.",
        "- Each codec condition and classifier received "
        "equal weight in the overall vulnerability ranking.",
        "- Codec types contain unequal numbers of "
        "evaluation settings.",
        "- Mean partition-row-normalized confusion matrices "
        "were used to preserve equal partition weighting.",
        "- Pooled confusion counts represent repeated "
        "evaluation observations, not unique recordings.",
        "- Diagonal confusion-matrix values represent "
        "emotion recall and must not be interpreted as F1.",
        "- Changes in precision also influence emotion F1.",
        "- Recurring error counts describe the evaluated "
        "classifier-condition combinations and are not "
        "independent statistical replications.",
        "- Observed error patterns do not establish which "
        "acoustic emotion cues were removed by a codec.",
        "- No new emotion-specific significance tests "
        "were performed.",
        "- No classifier training or feature extraction "
        "was performed.",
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
        "Emotion findings documentation export failed."
    )

    print("\n7.7.5 - Document emotion-level findings: PASSED")


# 14. Final validation and execution

def main():

    print("TASK 7.7 - EMOTION-LEVEL AND CONFUSION-MATRIX ANALYSIS")
    print("=" * 70)

    (
        source,
        partition,
        aggregated,
        paired,
        differences,
        confusion,
        hashes,
        input_verification,
    ) = load_emotion_inputs()

    emotion_verification = verify_emotion_data(
        source,
        partition,
        aggregated,
        paired,
        differences,
    )

    confusion_error = verify_confusion_data(
        confusion,
        aggregated,
    )

    (
        combined,
        degraded,
        vulnerability,
        classifier_summary,
        codec_summary,
    ) = build_emotion_summary(
        aggregated,
        differences,
    )

    inventory = []

    # 14.1 Emotion-level performance is visualized

    visualize_emotion_performance(
        combined,
        inventory,
    )

    # 14.2 Emotion vulnerability is analyzed

    visualize_vulnerability(
        combined,
        degraded,
        vulnerability,
        classifier_summary,
        inventory,
    )

    # 14.3 All normalized confusion matrices are generated

    visualize_confusion_matrices(
        confusion,
        inventory,
    )

    # 14.4 Classification error shifts are analyzed

    shifts, error_summary, shift_error = (
        analyze_error_shifts(
            confusion,
            inventory,
        )
    )

    # 14.5 Findings are documented

    document_findings(
        degraded,
        vulnerability,
        classifier_summary,
        error_summary,
        shifts,
    )

    # 14.6 Analytical tables are exported

    tables = [
        save_table(
            combined,
            "emotion_condition_performance_summary.csv",
        ),
        save_table(
            vulnerability,
            "emotion_vulnerability_ranking.csv",
        ),
        save_table(
            classifier_summary,
            "classifier_emotion_vulnerability.csv",
        ),
        save_table(
            codec_summary,
            "codec_emotion_vulnerability.csv",
        ),
        save_table(
            shifts,
            "confusion_matrix_differences.csv",
        ),
        save_table(
            error_summary,
            "classification_error_shift_summary.csv",
        ),
    ]

    # 14.7 Generated outputs are verified

    figure_files = [
        filename
        for figure in inventory
        for filename in figure["files"]
    ]

    main_figures = [
        figure
        for figure in inventory
        if figure["category"] == CATEGORY
    ]

    confusion_figures = [
        figure
        for figure in inventory
        if figure["category"] == CONFUSION_CATEGORY
    ]

    require(
        len(main_figures) == 7
        and len(confusion_figures) == 108
        and len(inventory) == 115
        and len(figure_files)
            == len(set(figure_files))
            == 115,
        "Incorrect figure inventory."
    )

    expected_confusion_files = {
        relative(
            FIGURES
            / CONFUSION_CATEGORY
            / (
                f"{CLASSIFIER_FILENAMES[classifier]}"
                f"_{condition}_confusion_matrix.png"
            )
        )
        for classifier, condition in itertools.product(
            CLASSIFIERS,
            CONDITIONS,
        )
    }

    actual_confusion_files = {
        filename
        for figure in confusion_figures
        for filename in figure["files"]
    }

    require(
        actual_confusion_files == expected_confusion_files,
        "Incomplete classifier-condition confusion exports."
    )

    require(
        all(
            filename.endswith(".png")
            for filename in figure_files
        ),
        "Unexpected figure export format."
    )

    require(
        len(set(tables)) == 6,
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

    # 14.8 The verification report is generated

    report = {
        "task": "7.7",
        "status": "PASSED",
        "activities": {
            "7.7.1": "PASSED",
            "7.7.2": "PASSED",
            "7.7.3": "PASSED",
            "7.7.4": "PASSED",
            "7.7.5": "PASSED",
        },
        "classifiers": CLASSIFIERS,
        "emotions": EMOTIONS,
        "evaluation_conditions": len(CONDITIONS),
        "codec_conditions": len(CODECS),
        "partitions_per_condition": 100,
        "partition_emotion_scores_verified": len(partition),
        "aggregated_emotion_groups_verified": len(aggregated),
        "paired_emotion_records_verified": len(paired),
        "aggregated_emotion_differences_verified": len(differences),
        "aggregated_confusion_matrices_verified": 108,
        "aggregated_confusion_cells_verified": len(confusion),
        "codec_emotion_comparisons": len(degraded),
        "emotion_vulnerability_rankings": len(vulnerability),
        "classifier_emotion_summaries": len(classifier_summary),
        "codec_emotion_summaries": len(codec_summary),
        "confusion_shift_records": len(shifts),
        "recurring_error_patterns": len(error_summary),
        "confusion_normalization": NORMALIZATION,
        "confusion_rows": "true_emotion",
        "confusion_columns": "predicted_emotion",
        "confusion_color_scale_percent": [0, 100],
        "emotion_loss_definition": "clean_minus_condition",
        "confusion_shift_definition": "condition_minus_clean",
        "condition_weighting": "equal",
        "classifier_weighting": "equal",
        "maximum_confusion_verification_error": confusion_error,
        "maximum_confusion_shift_error": shift_error,
        "numerical_tolerance": TOLERANCE,
        "emotion_verification": emotion_verification,
        "input_verification": input_verification,
        "figure_formats": ["png"],
        "figure_dpi": FIGURE_DPI,
        "main_figures_generated": len(main_figures),
        "confusion_matrices_generated": len(confusion_figures),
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
        "raw_confusion_matrices_reloaded": False,
        "new_hypothesis_tests_performed": False,
        "model_training_performed": False,
        "feature_extraction_performed": False,
        "discrepancies": 0,
        "limitations": [
            "Aggregated confusion matrices previously "
            "verified in Task 6.7 were reused.",
            "Mean partition-normalized confusion matrices "
            "are not equivalent to pooled F1 estimates.",
            "Emotion vulnerability rankings depend on "
            "the selected conditions and classifiers.",
            "Repeated evaluations are not independent "
            "replications of the corpus.",
            "Confusion shifts describe prediction changes "
            "rather than causal acoustic mechanisms.",
        ],
    }

    write_json(REPORT, report)

    # 14.9 Principal numerical findings are displayed

    print("\nEMOTION VULNERABILITY RANKING")

    display = vulnerability[
        [
            "vulnerability_rank",
            "emotion",
            "mean_clean_f1",
            "mean_degraded_f1",
            "mean_f1_loss",
            "maximum_f1_loss",
        ]
    ].copy()

    for column in [
        "mean_clean_f1",
        "mean_degraded_f1",
        "mean_f1_loss",
        "maximum_f1_loss",
    ]:

        display[column] *= 100

    print(
        display.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nCLASSIFIER-SPECIFIC EMOTION VULNERABILITY")

    display = classifier_summary.pivot(
        index="classifier",
        columns="emotion",
        values="mean_f1_loss",
    ).loc[CLASSIFIERS, EMOTIONS] * 100

    print(
        display.to_string(
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nTEN LARGEST MEAN EMOTION F1 LOSSES")

    worst = degraded.nlargest(
        10,
        "f1_loss",
    )[
        [
            "classifier",
            "condition",
            "emotion",
            "clean_f1_mean",
            "f1_mean",
            "f1_loss",
        ]
    ].copy()

    for column in [
        "clean_f1_mean",
        "f1_mean",
        "f1_loss",
    ]:

        worst[column] *= 100

    print(
        worst.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nMOST INCREASED RECURRING MISCLASSIFICATIONS")

    display = error_summary.loc[
        error_summary["mean_shift"] > TOLERANCE
    ].head(10)[
        [
            "true_emotion",
            "predicted_emotion",
            "mean_shift",
            "increased_comparisons",
        ]
    ].copy()

    display["mean_shift_pp"] = (
        display.pop("mean_shift") * 100
    )

    print(
        display.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nLARGEST CONDITION-SPECIFIC MISCLASSIFICATION SHIFTS")

    display = shifts.loc[
        shifts["condition"].isin(CODECS)
        & (shifts["cell_type"] == "misclassification")
        & (shifts["delta_fraction"] > TOLERANCE)
    ].nlargest(
        10,
        "delta_fraction",
    )[
        [
            "classifier",
            "condition",
            "true_emotion",
            "predicted_emotion",
            "delta_fraction",
        ]
    ].copy()

    display["increase_pp"] = (
        display.pop("delta_fraction") * 100
    )

    print(
        display.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nFINAL VALIDATION SUMMARY")
    print("=" * 70)
    print("Activities executed: 5")
    print("Emotion categories analyzed: 6")
    print("Partition emotion scores verified: 64800")
    print("Aggregated emotion groups verified: 648")
    print("Paired emotion differences verified: 62400")
    print("Aggregated emotion differences verified: 624")
    print("Aggregated confusion matrices verified: 108")
    print("Aggregated confusion cells verified: 3888")
    print("Identity emotion comparisons verified: 2400")
    print("Codec emotion comparisons: 600")
    print("Confusion shift records: 3744")
    print("Recurring error patterns: 30")
    print("Main scientific figures:", len(main_figures))
    print("Normalized confusion matrices:", len(confusion_figures))
    print("Total PNG exports:", len(figure_files))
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

    print("\nTASK 7.7: PASSED")


if __name__ == "__main__":
    main()