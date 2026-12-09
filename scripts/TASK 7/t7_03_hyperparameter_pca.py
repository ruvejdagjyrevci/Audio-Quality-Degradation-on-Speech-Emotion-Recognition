# Task 7.3 - Hyperparameter and PCA analysis

import json

import joblib
import numpy as np
import pandas as pd

from t7_01_analysis_configuration import (
    ROOT,
    SELECTION,
    MANIFEST,
    PARTITIONS,
    TABLES,
    VALIDATION,
    DOCUMENTATION,
    CONFIGURATION,
    REPORT as PREPARATION_REPORT,
    CLASSIFIERS,
    CLASSIFIER_COLORS,
    CLASSIFIER_MARKERS,
    TOLERANCE,
    require,
    sha256,
    read_json,
    write_json,
    relative,
    save_figure,
)

import matplotlib.pyplot as plt


# 1. Project configuration

CATEGORY = "hyperparameter_pca"

REPORT = VALIDATION / "hyperparameter_pca_verification.json"
FINDINGS = DOCUMENTATION / "model_selection_findings.md"

RANKING = SELECTION / "stage1_configuration_ranking.csv"
TRIALS = SELECTION / "stage1_validation_results.csv"
PLAN = SELECTION / "stage1_search_plan.csv"
SELECTED = SELECTION / "stage1_selected_configurations.json"
SELECTION_REPORT = SELECTION / "stage1_selection_report.json"

CACHE_DIR = SELECTION / "preprocessing"
CLEAN_FEATURES = ROOT / "data/features/xlsr_300m/clean.npy"

DIMENSIONS = [16, 32, 64, 128, 256, 2048]

DIMENSION_LABELS = [
    "16", "32", "64", "128", "256", "No PCA"
]

EXPECTED_CONFIGURATIONS = {
    "SVM": 96,
    "MLP": 108,
    "Random Forest": 144,
    "k-NN": 144,
}

KEYS = ["classifier", "pca_dim", "hyperparams_json"]

METRIC = "mean_val_macro_f1"


# 2. Shared export utilities

def export(fig, name, caption, inventory):

    paths = save_figure(fig, CATEGORY, name)

    for filename in paths:

        path = ROOT / filename

        with path.open("rb") as file:
            signature = file.read(8)

        if path.suffix == ".png":
            require(
                signature == b"\x89PNG\r\n\x1a\n",
                f"Invalid PNG: {filename}"
            )
        else:
            require(
                signature.startswith(b"%PDF-"),
                f"Invalid PDF: {filename}"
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

    require(
        len(pd.read_csv(path)) == len(data),
        f"Table export failed: {name}"
    )

    return relative(path)


def normalize_dimension(value):

    return 2048 if value in ("", None) else int(value)


def dimension_label(value):

    return "No PCA" if value == 2048 else str(value)


def read_search_csv(path):

    data = pd.read_csv(
        path,
        keep_default_na=False,
        dtype={"pca_dim": str},
        float_precision="round_trip",
    )

    data["pca_dim"] = data["pca_dim"].map(
        normalize_dimension
    )

    data["hyperparams_json"] = (
        data["hyperparams_json"].map(
            lambda value: json.dumps(
                json.loads(value),
                sort_keys=True,
                separators=(",", ":"),
            )
        )
    )

    return data


# 3. Stage 1 inputs are loaded and verified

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
        RANKING, TRIALS, PLAN,
        SELECTED, SELECTION_REPORT,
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

    selected = read_json(SELECTED)

    selection_report = read_json(SELECTION_REPORT)

    require(
        selected["status"] == "PASSED"
        and selection_report["status"] == "PASSED"
        and selected["test_data_used_for_selection"] is False
        and selected["selection_partitions"] == list(range(5)),
        "Invalid Stage 1 selection provenance."
    )

    ranking = read_search_csv(RANKING)
    trials = read_search_csv(TRIALS)
    plan = read_search_csv(PLAN)

    require(
        len(ranking) == 492
        and len(trials) == len(plan) == 2460,
        "Incorrect Stage 1 record counts."
    )

    trial_keys = KEYS + ["partition"]

    require(
        not trials.duplicated(trial_keys).any()
        and not plan.duplicated(trial_keys).any()
        and not ranking.duplicated(KEYS).any(),
        "Duplicate Stage 1 configurations or trials."
    )

    require(
        set(trials[trial_keys].itertuples(
            index=False, name=None
        ))
        == set(plan[trial_keys].itertuples(
            index=False, name=None
        )),
        "Trial coverage differs from the frozen search plan."
    )

    require(
        ranking["classifier"].value_counts().to_dict()
        == EXPECTED_CONFIGURATIONS,
        "Incorrect classifier configuration counts."
    )

    require(
        set(ranking["pca_dim"]) == set(DIMENSIONS)
        and set(trials["partition"]) == set(range(5)),
        "Unexpected PCA settings or partition identifiers."
    )

    scores = trials[
        ["val_macro_f1", "val_accuracy"]
    ].to_numpy(dtype=float)

    require(
        np.isfinite(scores).all()
        and (scores >= 0).all()
        and (scores <= 1).all(),
        "Invalid validation scores."
    )

    groups = trials.groupby(KEYS)

    require(
        (groups["partition"].nunique() == 5).all(),
        "Incomplete configuration partition coverage."
    )

    calculated = groups.agg(
        reconstructed_f1=("val_macro_f1", "mean"),
        reconstructed_accuracy=("val_accuracy", "mean"),
    ).reset_index()

    comparison = ranking.merge(
        calculated,
        on=KEYS,
        validate="one_to_one",
    )

    require(
        len(comparison) == 492,
        "Ranking reconstruction coverage mismatch."
    )

    maximum_error = max(
        float(np.max(np.abs(
            comparison["mean_val_macro_f1"]
            - comparison["reconstructed_f1"]
        ))),
        float(np.max(np.abs(
            comparison["mean_val_accuracy"]
            - comparison["reconstructed_accuracy"]
        ))),
    )

    require(
        maximum_error <= TOLERANCE,
        "Stage 1 ranking reconstruction failed."
    )

    print("Stage 1 trials verified: 2460/2460")
    print("Ranked configurations verified: 492/492")
    print("Maximum ranking reconstruction error:", maximum_error)

    return ranking, trials, selected, hashes, maximum_error


# 4. Task 7.3.1 - Analyze hyperparameter search results

def visualize_search(ranking, trials, selected, inventory):

    winners = []

    for classifier in CLASSIFIERS:

        group = ranking.loc[
            ranking["classifier"] == classifier
        ].sort_values("rank")

        require(
            group["rank"].tolist()
            == list(range(1, len(group) + 1)),
            f"Incorrect ranks: {classifier}"
        )

        winner = group.iloc[0]

        configuration = selected["classifiers"][classifier]

        require(
            abs(
                winner[METRIC]
                - configuration["selection_mean_val_macro_f1"]
            ) <= TOLERANCE
            and winner[METRIC]
                >= group[METRIC].max() - TOLERANCE
            and int(winner["pca_dim"])
                == normalize_dimension(configuration["pca_dim"])
            and json.loads(winner["hyperparams_json"])
                == configuration["hyperparameters"],
            f"Selected configuration mismatch: {classifier}"
        )

        subset = trials.loc[
            (trials["classifier"] == classifier)
            & (trials["pca_dim"] == winner["pca_dim"])
            & (trials["hyperparams_json"] == winner["hyperparams_json"])
        ].sort_values("partition")

        require(
            len(subset) == 5,
            f"Incomplete selected configuration: {classifier}"
        )

        winners.append({
            "classifier": classifier,
            "pca_dim": int(winner["pca_dim"]),
            "pca_setting": dimension_label(winner["pca_dim"]),
            "mean_val_macro_f1": float(winner[METRIC]),
            "mean_val_accuracy": float(winner["mean_val_accuracy"]),
            "hyperparams_json": winner["hyperparams_json"],
            "partition_scores": subset["val_macro_f1"].tolist(),
        })

    # 4.1 Complete configuration rankings

    fig, axes = plt.subplots(
        2, 2,
        figsize=(11, 8),
        sharey=True,
    )

    for ax, classifier in zip(axes.flat, CLASSIFIERS):

        group = ranking.loc[
            ranking["classifier"] == classifier
        ].sort_values("rank")

        color = CLASSIFIER_COLORS[classifier]

        ax.plot(
            group["rank"],
            group[METRIC] * 100,
            color=color,
        )

        ax.scatter(
            group["rank"],
            group[METRIC] * 100,
            color=color,
            s=12,
            alpha=0.65,
        )

        ax.scatter(
            1,
            group.iloc[0][METRIC] * 100,
            marker="*",
            color="#222222",
            s=150,
            zorder=5,
            label="Selected configuration",
        )

        ax.set_title(
            f"{classifier} | {len(group)} configurations"
        )

        ax.set_xlabel("Configuration rank")
        ax.set_ylabel("Mean validation macro-F1 (%)")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower left")

    fig.suptitle(
        "Stage 1 hyperparameter search rankings",
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout(rect=(0, 0, 1, 0.94))

    export(
        fig,
        "hyperparameter_search_rankings",
        "All 492 configurations ranked by mean clean-validation "
        "macro-F1 across five selection partitions.",
        inventory,
    )

    # 4.2 Selected configuration performance

    fig, ax = plt.subplots(figsize=(10, 5.5))

    x = np.arange(len(winners))

    bars = ax.bar(
        x,
        [row[METRIC] * 100 for row in winners],
        color=[
            CLASSIFIER_COLORS[row["classifier"]]
            for row in winners
        ],
        width=0.55,
        alpha=0.8,
    )

    for i, row in enumerate(winners):

        values = np.asarray(row["partition_scores"]) * 100

        ax.scatter(
            i + np.linspace(-0.15, 0.15, 5),
            values,
            color="#222222",
            edgecolors="white",
            linewidth=0.7,
            s=35,
            zorder=4,
        )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=6,
        fontweight="bold",
    )

    ax.set_xticks(
        x,
        [
            f"{row['classifier']}\n"
            f"{row['pca_setting']}"
            + (" components" if row["pca_dim"] != 2048 else "")
            for row in winners
        ],
    )

    ax.set_ylim(0, 100)
    ax.set_ylabel("Validation macro-F1 (%)")
    ax.set_title("Selected classifier configurations")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.text(
        0.5, 0.01,
        "Bars: mean across five selection partitions. "
        "Points: individual partition scores.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.05, 1, 1))

    export(
        fig,
        "selected_classifier_performance",
        "Selected clean-validation configurations with "
        "individual partition-level scores.",
        inventory,
    )

    winner_table = pd.DataFrame(winners).drop(
        columns="partition_scores"
    )

    table = save_table(
        winner_table,
        "selected_configuration_summary.csv",
    )

    print("\n7.3.1 - Analyze hyperparameter search results: PASSED")

    return winners, table


# 5. Task 7.3.2 - Analyze PCA dimensionality

def visualize_pca_performance(ranking, winners, inventory):

    summary = ranking.groupby(
        ["classifier", "pca_dim"],
        as_index=False,
    ).agg(
        configurations=(METRIC, "size"),
        best_macro_f1=(METRIC, "max"),
        median_macro_f1=(METRIC, "median"),
        mean_macro_f1=(METRIC, "mean"),
        minimum_macro_f1=(METRIC, "min"),
    )

    require(
        len(summary) == 24,
        "Incorrect classifier-PCA group coverage."
    )

    # 5.1 Best and median validation performance

    fig, axes = plt.subplots(
        2, 2,
        figsize=(11, 8),
        sharey=True,
    )

    x = np.arange(len(DIMENSIONS))

    for ax, classifier in zip(axes.flat, CLASSIFIERS):

        group = summary.loc[
            summary["classifier"] == classifier
        ].set_index("pca_dim").loc[DIMENSIONS]

        color = CLASSIFIER_COLORS[classifier]

        ax.plot(
            x,
            group["best_macro_f1"] * 100,
            color=color,
            marker=CLASSIFIER_MARKERS[classifier],
            label="Best configuration",
        )

        ax.plot(
            x,
            group["median_macro_f1"] * 100,
            color=color,
            marker="o",
            linestyle="--",
            alpha=0.65,
            label="Median configuration",
        )

        winner = next(
            row for row in winners
            if row["classifier"] == classifier
        )

        ax.scatter(
            DIMENSIONS.index(winner["pca_dim"]),
            winner[METRIC] * 100,
            color="#222222",
            marker="*",
            s=150,
            zorder=5,
            label="Selected setting",
        )

        ax.set_xticks(x, DIMENSION_LABELS)
        ax.set_title(classifier)
        ax.set_xlabel("PCA setting")
        ax.set_ylabel("Mean validation macro-F1 (%)")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower right")

    fig.suptitle(
        "PCA dimensionality and clean-validation performance",
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout(rect=(0, 0, 1, 0.94))

    export(
        fig,
        "pca_validation_performance",
        "Best and median configuration performance at each "
        "PCA setting; no PCA retains 2,048 features.",
        inventory,
    )

    # 5.2 Identical hyperparameters with and without PCA

    baseline = ranking.loc[
        ranking["pca_dim"] == 2048,
        ["classifier", "hyperparams_json", METRIC],
    ].rename(columns={
        METRIC: "macro_f1_without_pca"
    })

    paired = ranking.loc[
        ranking["pca_dim"] != 2048
    ].merge(
        baseline,
        on=["classifier", "hyperparams_json"],
        validate="many_to_one",
    )

    paired["delta_macro_f1"] = (
        paired[METRIC]
        - paired["macro_f1_without_pca"]
    )

    require(
        len(paired) == 410,
        "Incorrect matched PCA comparison coverage."
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(11, 8),
        sharey=True,
    )

    for ax, classifier in zip(axes.flat, CLASSIFIERS):

        values = [
            paired.loc[
                (paired["classifier"] == classifier)
                & (paired["pca_dim"] == dimension),
                "delta_macro_f1",
            ].to_numpy() * 100
            for dimension in DIMENSIONS[:-1]
        ]

        ax.boxplot(
            values,
            tick_labels=DIMENSION_LABELS[:-1],
            patch_artist=True,
            boxprops={
                "facecolor": CLASSIFIER_COLORS[classifier],
                "alpha": 0.4,
            },
            medianprops={
                "color": "#222222",
                "linewidth": 1.8,
            },
        )

        ax.axhline(
            0,
            color="#555555",
            linestyle="--",
            linewidth=1,
        )

        ax.set_title(classifier)
        ax.set_xlabel("PCA components")
        ax.set_ylabel("Change in macro-F1 (pp)")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Validation performance change relative to no PCA",
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout(rect=(0, 0, 1, 0.94))

    export(
        fig,
        "pca_vs_no_pca",
        "Performance differences between PCA and no-PCA "
        "settings with identical classifier hyperparameters.",
        inventory,
    )

    tables = [
        save_table(summary, "pca_validation_summary.csv"),
        save_table(
            paired[
                KEYS + [
                    METRIC,
                    "macro_f1_without_pca",
                    "delta_macro_f1",
                ]
            ],
            "pca_matched_configuration_differences.csv",
        ),
    ]

    return summary, tables


# 6. Existing fitted PCA models are inspected

def visualize_explained_variance(hashes, inventory):

    rows = []

    # Only trusted local preprocessing artifacts are loaded.

    clean_hash = sha256(CLEAN_FEATURES)

    hashes[relative(CLEAN_FEATURES)] = clean_hash

    for partition in range(5):

        path = CACHE_DIR / f"p{partition:03d}.joblib"

        partition_path = (
            PARTITIONS / f"p{partition:03d}.json"
        )

        hashes[relative(path)] = sha256(path)

        cache = joblib.load(path, mmap_mode="r")

        expected_hashes = {
            "manifest": sha256(MANIFEST),
            "clean_features": clean_hash,
            "search_plan": sha256(PLAN),
            "partition": sha256(partition_path),
        }

        require(
            cache["version"] == 1
            and cache["partition"] == partition
            and cache["seed"] == 1000 + partition
            and cache["source_hashes"] == expected_hashes,
            f"Invalid preprocessing provenance: p{partition:03d}"
        )

        pca = cache["pca"]

        partition_data = read_json(partition_path)

        require(
            pca.n_components_ == 256
            and pca.n_features_in_ == 2048
            and pca.n_samples_ == partition_data["n_train"],
            f"Invalid fitted PCA: p{partition:03d}"
        )

        ratios = np.asarray(
            pca.explained_variance_ratio_,
            dtype=np.float64,
        )

        require(
            ratios.shape == (256,)
            and np.isfinite(ratios).all()
            and (ratios >= 0).all()
            and ratios.sum() <= 1 + 1e-6,
            f"Invalid explained variance: p{partition:03d}"
        )

        cumulative = np.cumsum(ratios)

        for component, (ratio, total) in enumerate(
            zip(ratios, cumulative),
            start=1,
        ):
            rows.append({
                "partition": partition,
                "component": component,
                "explained_variance_ratio": float(ratio),
                "cumulative_explained_variance": float(total),
            })

        del pca, cache

        print(f"PCA cache p{partition:03d}: VERIFIED")

    variance = pd.DataFrame(rows)

    require(
        len(variance) == 1280,
        "Incomplete explained variance coverage."
    )

    matrix = variance.pivot(
        index="component",
        columns="partition",
        values="cumulative_explained_variance",
    )

    mean = matrix.mean(axis=1).to_numpy() * 100
    minimum = matrix.min(axis=1).to_numpy() * 100
    maximum = matrix.max(axis=1).to_numpy() * 100

    x = matrix.index.to_numpy()

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.fill_between(
        x,
        minimum,
        maximum,
        color="#0072B2",
        alpha=0.18,
        label="Range across five partitions",
    )

    ax.plot(
        x,
        mean,
        color="#0072B2",
        linewidth=2.2,
        label="Mean cumulative explained variance",
    )

    for dimension in DIMENSIONS[:-1]:

        value = mean[dimension - 1]

        ax.scatter(
            dimension,
            value,
            color="#D55E00",
            s=45,
            zorder=4,
        )

        ax.annotate(
            f"{value:.1f}%",
            (dimension, value),
            xytext=(-5 if dimension == 256 else 4, -15),
            textcoords="offset points",
            ha="right" if dimension == 256 else "left",
            fontsize=9,
        )

    ax.set_xticks(DIMENSIONS[:-1])
    ax.set_xlim(0, 266)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Number of PCA components")
    ax.set_ylabel("Cumulative explained variance (%)")
    ax.set_title("Variance retained by PCA")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")

    fig.tight_layout()

    export(
        fig,
        "pca_explained_variance",
        "Cumulative explained variance of the existing "
        "clean-training PCA models for p000-p004.",
        inventory,
    )

    table = save_table(
        variance,
        "pca_explained_variance.csv",
    )

    print("\n7.3.2 - Analyze PCA dimensionality: PASSED")

    return variance, table


# 7. Task 7.3.3 - Document model selection findings

def document_findings(winners, summary, variance):

    lines = [
        "# Task 7.3 - Model Selection Findings",
        "",
        "## 1. Search coverage",
        "",
        "- Validation trials: 2,460.",
        "- Ranked configurations: 492.",
        "- Selection partitions: p000-p004.",
        "- Selection metric: mean clean-validation macro-F1.",
        "- PCA settings: 16, 32, 64, 128, 256 and no PCA.",
        "",
        "## 2. Selected configurations",
        "",
        "| Classifier | PCA | Macro-F1 | Accuracy |",
        "|---|---|---:|---:|",
    ]

    for row in winners:

        lines.append(
            f"| {row['classifier']} "
            f"| {row['pca_setting']} "
            f"| {row[METRIC] * 100:.2f}% "
            f"| {row['mean_val_accuracy'] * 100:.2f}% |"
        )

    lines.extend([
        "",
        "## 3. Selected hyperparameters",
        "",
    ])

    for row in winners:

        lines.extend([
            f"### {row['classifier']}",
            "",
            "```json",
            json.dumps(
                json.loads(row["hyperparams_json"]),
                indent=2,
            ),
            "```",
            "",
        ])

    lines.extend([
        "## 4. PCA validation comparisons",
        "",
        "| Classifier | PCA setting | Best macro-F1 | "
        "Median macro-F1 |",
        "|---|---|---:|---:|",
    ])

    for row in summary.to_dict("records"):

        lines.append(
            f"| {row['classifier']} "
            f"| {dimension_label(row['pca_dim'])} "
            f"| {row['best_macro_f1'] * 100:.2f}% "
            f"| {row['median_macro_f1'] * 100:.2f}% |"
        )

    lines.extend([
        "",
        "## 5. Explained variance",
        "",
        "| Components | Mean retained variance | "
        "Minimum | Maximum |",
        "|---:|---:|---:|---:|",
    ])

    for dimension in DIMENSIONS[:-1]:

        values = variance.loc[
            variance["component"] == dimension,
            "cumulative_explained_variance",
        ] * 100

        lines.append(
            f"| {dimension} "
            f"| {values.mean():.2f}% "
            f"| {values.min():.2f}% "
            f"| {values.max():.2f}% |"
        )

    lines.extend([
        "",
        "## 6. Methodological limitations",
        "",
        "- All performance comparisons use existing clean-validation results.",
        "- The same five partitions were used for configuration selection.",
        "- Selected validation scores are not independent test estimates.",
        "- Best-per-dimension comparisons may involve different hyperparameters.",
        "- Matched configuration comparisons hold hyperparameters fixed.",
        "- No PCA retains the original 2,048 feature dimensions.",
        "- Explained variance is derived from fitted clean-training PCA models.",
        "- Retained variance does not directly measure retained emotion information.",
        "- PCA-degradation interactions cannot be established from these results.",
        "- No models or preprocessing transformations were refitted.",
        "",
        "Broader scientific interpretation is reserved for Task 7.9.",
    ])

    FINDINGS.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    require(
        FINDINGS.stat().st_size > 0,
        "Model selection documentation export failed."
    )

    print("\n7.3.3 - Document model selection findings: PASSED")


# 8. Final validation and execution

def main():

    print("TASK 7.3 - HYPERPARAMETER AND PCA ANALYSIS")
    print("=" * 70)

    ranking, trials, selected, hashes, error = load_inputs()

    inventory = []

    winners, winner_table = visualize_search(
        ranking,
        trials,
        selected,
        inventory,
    )

    summary, tables = visualize_pca_performance(
        ranking,
        winners,
        inventory,
    )

    variance, variance_table = visualize_explained_variance(
        hashes,
        inventory,
    )

    tables.extend([winner_table, variance_table])

    document_findings(winners, summary, variance)

    figure_files = [
        filename
        for figure in inventory
        for filename in figure["files"]
    ]

    require(
        len(inventory) == 5
        and len(set(figure_files)) == len(figure_files) == 5,
        "Incorrect figure inventory."
    )

    require(
        len(set(tables)) == 4,
        "Incorrect analytical table inventory."
    )

    for name, checksum in hashes.items():

        require(
            sha256(ROOT / name) == checksum,
            f"Source file changed: {name}"
        )

    report = {
        "task": "7.3",
        "status": "PASSED",
        "activities": {
            "7.3.1": "PASSED",
            "7.3.2": "PASSED",
            "7.3.3": "PASSED",
        },
        "validation_trials": len(trials),
        "ranked_configurations": len(ranking),
        "selected_configurations": len(winners),
        "pca_performance_groups": len(summary),
        "matched_pca_comparisons": 410,
        "pca_models_inspected": 5,
        "explained_variance_records": len(variance),
        "maximum_ranking_reconstruction_error": error,
        "numerical_tolerance": TOLERANCE,
        "selected_configurations_summary": winners,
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
        "preprocessing_refitting_performed": False,
        "discrepancies": 0,
    }

    write_json(REPORT, report)

    print("\nSELECTED CONFIGURATIONS")

    for row in winners:

        print(
            f"{row['classifier']}: "
            f"PCA={row['pca_setting']}, "
            f"macro-F1={row[METRIC]:.6f}"
        )

    print("\nMEAN CUMULATIVE EXPLAINED VARIANCE")

    for dimension in DIMENSIONS[:-1]:

        value = variance.loc[
            variance["component"] == dimension,
            "cumulative_explained_variance",
        ].mean()

        print(f"PCA {dimension}: {value * 100:.4f}%")

    print("\nFINAL VALIDATION SUMMARY")
    print("=" * 70)
    print("Activities executed: 3")
    print("Validation trials verified: 2460")
    print("Ranked configurations verified: 492")
    print("Selected configurations verified: 4")
    print("Classifier-PCA groups: 24")
    print("Matched PCA comparisons: 410")
    print("Existing PCA models inspected: 5")
    print("Explained variance records: 1280")
    print("Figures generated:", len(inventory))
    print("Figure exports:", len(figure_files))
    print("Analytical tables:", len(tables))
    print("Source files unchanged: Yes")
    print("Model training performed: No")
    print("Preprocessing refitting performed: No")
    print("Discrepancies: 0")

    print("\nGENERATED DOCUMENTATION")
    print(relative(FINDINGS))
    print(relative(REPORT))

    print("\nTASK 7.3: PASSED")


if __name__ == "__main__":
    main()