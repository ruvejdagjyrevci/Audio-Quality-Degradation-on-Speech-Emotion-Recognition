# Task 7.2 - Experimental design visualization

import numpy as np
import pandas as pd

from t7_01_analysis_configuration import (
    ROOT,
    MANIFEST,
    PARTITIONS,
    PARTITION_IDS,
    EMOTIONS,
    EMOTION_LABELS,
    EMOTION_COLORS,
    TABLES,
    VALIDATION,
    CONFIGURATION,
    REPORT as PREPARATION_REPORT,
    require,
    sha256,
    read_json,
    write_json,
    relative,
    save_figure,
)

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


# 1. Project configuration

CATEGORY = "experimental_design"

REPORT = VALIDATION / "experimental_design_verification.json"

SPLITS = ["train", "val", "test"]

SPLIT_LABELS = {
    "train": "Training",
    "val": "Validation",
    "test": "Testing",
}

SPLIT_COLORS = {
    "train": "#0072B2",
    "val": "#E69F00",
    "test": "#009E73",
}

EXPECTED_SPEAKERS = {
    "train": 64,
    "val": 9,
    "test": 18,
}


# 2. Analysis inputs are loaded and verified

def load_inputs():

    preparation = read_json(PREPARATION_REPORT)

    require(
        preparation["status"] == "PASSED",
        "Task 7.1 validation has not passed."
    )

    require(
        sha256(CONFIGURATION)
        == preparation["configuration_sha256"],
        "Analysis configuration has changed."
    )

    sources = [
        MANIFEST,
        *[
            PARTITIONS / f"p{i:03d}.json"
            for i in PARTITION_IDS
        ],
    ]

    hashes = {
        relative(path): sha256(path)
        for path in sources
    }

    for name, checksum in hashes.items():

        require(
            checksum == preparation["input_sha256"][name],
            f"Source checksum mismatch: {name}"
        )

    manifest = pd.read_csv(
        MANIFEST,
        dtype={"speaker_id": str},
        keep_default_na=False,
    )

    require(
        {"speaker_id", "emotion", "duration_s"}
        .issubset(manifest.columns),
        "Required manifest columns are missing."
    )

    manifest["emotion"] = (
        manifest["emotion"].astype(str).str.upper()
    )

    manifest["duration_s"] = pd.to_numeric(
        manifest["duration_s"],
        errors="raise",
    )

    require(
        len(manifest) == 7442
        and manifest["speaker_id"].nunique() == 91,
        "Incorrect dataset dimensions."
    )

    require(
        set(manifest["emotion"]) == set(EMOTIONS),
        "Incorrect emotion labels."
    )

    durations = manifest["duration_s"].to_numpy()

    require(
        np.isfinite(durations).all()
        and (durations > 0).all(),
        "Invalid recording durations."
    )

    partitions = [
        read_json(PARTITIONS / f"p{i:03d}.json")
        for i in PARTITION_IDS
    ]

    return manifest, partitions, hashes


# 3. Figure and table export utilities

def export(fig, name, caption, inventory):

    paths = save_figure(fig, CATEGORY, name)

    for name_path in paths:

        path = ROOT / name_path

        with path.open("rb") as file:
            signature = file.read(8)

        if path.suffix == ".png":

            require(
                signature == b"\x89PNG\r\n\x1a\n",
                f"Invalid PNG export: {path.name}"
            )

        elif path.suffix == ".pdf":

            require(
                signature.startswith(b"%PDF-"),
                f"Invalid PDF export: {path.name}"
            )

    inventory.append({
        "figure": name,
        "caption": caption,
        "files": paths,
        "sha256": {
            name_path: sha256(ROOT / name_path)
            for name_path in paths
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


# 4. Task 7.2.1 - Visualize dataset characteristics

def visualize_dataset(manifest, inventory):

    tables = []

    # 4.1 Emotion distribution

    counts = (
        manifest["emotion"]
        .value_counts()
        .reindex(EMOTIONS)
    )

    expected = [
        1087 if emotion == "NEU" else 1271
        for emotion in EMOTIONS
    ]

    require(
        counts.tolist() == expected,
        "Emotion counts differ from the original corpus."
    )

    percentages = counts / len(manifest) * 100

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        [EMOTION_LABELS[e] for e in EMOTIONS],
        counts.values,
        color=[EMOTION_COLORS[e] for e in EMOTIONS],
        width=0.65,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{count:,}\n({share:.2f}%)"
            for count, share in zip(counts, percentages)
        ],
        padding=5,
        fontsize=10,
    )

    ax.set_title("Emotion class distribution in CREMA-D", pad=20)
    ax.set_ylabel("Number of recordings")
    ax.set_ylim(0, 1550)
    ax.grid(axis="y", alpha=0.35)
    ax.set_axisbelow(True)

    fig.text(
        0.5, 0.01,
        "7,442 recordings | 91 speakers | 6 emotion classes",
        ha="center",
        fontsize=9,
        color="#555555",
    )

    fig.tight_layout(rect=(0, 0.05, 1, 1))

    export(
        fig,
        "emotion_class_distribution",
        "Recording counts and corpus proportions for each emotion.",
        inventory,
    )

    tables.append(save_table(
        pd.DataFrame({
            "emotion": EMOTIONS,
            "recordings": counts.values,
            "percentage": percentages.values,
        }),
        "dataset_emotion_distribution.csv",
    ))

    # 4.2 Speaker distribution

    speaker_counts = (
        manifest.groupby("speaker_id")
        .size()
        .sort_values(ascending=False)
    )

    require(
        len(speaker_counts) == 91
        and int(speaker_counts.sum()) == 7442,
        "Incorrect speaker distribution."
    )

    fig, ax = plt.subplots(figsize=(11, 5))

    x = np.arange(1, len(speaker_counts) + 1)

    ax.bar(
        x,
        speaker_counts.values,
        color="#0072B2",
        width=0.85,
        alpha=0.85,
    )

    ax.axhline(
        speaker_counts.mean(),
        color="#D55E00",
        linestyle="--",
        label=f"Mean: {speaker_counts.mean():.2f}",
    )

    ax.set_title("Recording distribution across speakers")
    ax.set_xlabel("Speaker rank by recording count")
    ax.set_ylabel("Number of recordings")
    ax.set_ylim(0, speaker_counts.max() * 1.15)
    ax.set_xlim(0, len(speaker_counts) + 1)
    ax.grid(axis="y", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")

    fig.tight_layout()

    export(
        fig,
        "speaker_recording_distribution",
        "Recording counts for all 91 speakers, ordered by count.",
        inventory,
    )

    tables.append(save_table(
        speaker_counts.rename("recordings").reset_index(),
        "dataset_speaker_distribution.csv",
    ))

    # 4.3 Recording duration distribution

    durations = manifest["duration_s"].to_numpy()

    mean = float(np.mean(durations))
    median = float(np.median(durations))

    fig, ax = plt.subplots(figsize=(9, 5))

    frequencies, edges, _ = ax.hist(
        durations,
        bins=30,
        color="#0072B2",
        alpha=0.85,
        edgecolor="white",
        linewidth=0.8,
    )

    require(
        int(frequencies.sum()) == len(manifest),
        "Duration histogram count mismatch."
    )

    ax.axvline(
        mean,
        color="#D55E00",
        linewidth=2,
        linestyle="--",
        label=f"Mean: {mean:.2f} s",
    )

    ax.axvline(
        median,
        color="#009E73",
        linewidth=2,
        linestyle=":",
        label=f"Median: {median:.2f} s",
    )

    ax.set_title("Recording duration distribution")
    ax.set_xlabel("Duration (seconds)")
    ax.set_ylabel("Number of recordings")
    ax.grid(axis="y", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend()

    fig.tight_layout()

    export(
        fig,
        "recording_duration_distribution",
        "Recording duration histogram with mean and median references.",
        inventory,
    )

    tables.append(save_table(
        pd.DataFrame({
            "bin_start_seconds": edges[:-1],
            "bin_end_seconds": edges[1:],
            "recordings": frequencies.astype(int),
        }),
        "dataset_duration_distribution.csv",
    ))

    summary = {
        "recordings": len(manifest),
        "speakers": len(speaker_counts),
        "emotion_counts": {
            emotion: int(counts[emotion])
            for emotion in EMOTIONS
        },
        "duration_mean_seconds": mean,
        "duration_median_seconds": median,
        "duration_std_seconds": float(
            np.std(durations, ddof=1)
        ),
        "duration_min_seconds": float(np.min(durations)),
        "duration_max_seconds": float(np.max(durations)),
        "total_audio_hours": float(
            durations.sum() / 3600
        ),
        "recordings_per_speaker_min": int(
            speaker_counts.min()
        ),
        "recordings_per_speaker_max": int(
            speaker_counts.max()
        ),
    }

    print("\n7.2.1 - Visualize dataset characteristics: PASSED")

    return summary, tables


# 5. Task 7.2.2 - Visualize partition design

def visualize_partitions(manifest, partitions, inventory):

    rows = []

    all_speakers = set(manifest["speaker_id"])

    assignments = set()

    for i, partition in enumerate(partitions):

        require(
            partition["partition"] == i,
            f"Incorrect partition identifier: {i}"
        )

        groups = {
            split: set(
                map(str, partition[f"{split}_speakers"])
            )
            for split in SPLITS
        }

        require(
            set.union(*groups.values()) == all_speakers,
            f"Incomplete speaker coverage: p{i:03d}"
        )

        require(
            all(
                len(groups[split])
                == EXPECTED_SPEAKERS[split]
                for split in SPLITS
            ),
            f"Incorrect speaker counts: p{i:03d}"
        )

        require(
            sum(map(len, groups.values())) == 91,
            f"Speaker overlap: p{i:03d}"
        )

        assignment = tuple(
            tuple(sorted(groups[split]))
            for split in SPLITS
        )

        require(
            assignment not in assignments,
            f"Duplicate partition: p{i:03d}"
        )

        assignments.add(assignment)

        row = {"partition": i}

        for split in SPLITS:

            count = int(
                manifest["speaker_id"]
                .isin(groups[split])
                .sum()
            )

            require(
                count == partition[f"n_{split}"],
                f"Incorrect clip count: p{i:03d}, {split}"
            )

            row[f"{split}_speakers"] = len(groups[split])
            row[f"{split}_recordings"] = count

        require(
            sum(row[f"{s}_recordings"] for s in SPLITS)
            == 7442,
            f"Incorrect total recordings: p{i:03d}"
        )

        rows.append(row)

    data = pd.DataFrame(rows)

    require(
        len(data) == 100
        and len(assignments) == 100,
        "Incomplete partition coverage."
    )

    # 5.1 Speaker-disjoint partition design

    fig, ax = plt.subplots(figsize=(11, 3.8))

    start = 0

    for split in SPLITS:

        count = EXPECTED_SPEAKERS[split]

        ax.barh(
            0,
            count,
            left=start,
            color=SPLIT_COLORS[split],
            height=0.48,
        )

        ax.text(
            start + count / 2,
            0,
            f"{SPLIT_LABELS[split]}\n"
            f"{count} speakers\n"
            f"{count / 91 * 100:.1f}%",
            ha="center",
            va="center",
            color="white" if split != "val" else "#222222",
            fontsize=9,
            fontweight="bold",
        )

        start += count

    ax.set_xlim(0, 91)
    ax.set_ylim(-0.65, 0.65)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_title(
        "Speaker-disjoint experimental partition",
        pad=15,
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.text(
        0.5, 0.17,
        "100 frozen partitions (p000-p099)",
        ha="center",
        fontsize=12,
        fontweight="bold",
    )

    fig.text(
        0.5, 0.08,
        "No speaker overlap within any partition.",
        ha="center",
        fontsize=10,
        color="#555555",
    )

    fig.subplots_adjust(bottom=0.25)

    export(
        fig,
        "speaker_disjoint_partition_design",
        "Fixed speaker allocation within each frozen partition.",
        inventory,
    )

    # 5.2 Recording-count variability

    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 4.8),
    )

    summary = {}

    for ax, split in zip(axes, SPLITS):

        values = data[f"{split}_recordings"].to_numpy()

        ax.boxplot(
            values,
            positions=[1],
            widths=0.45,
            patch_artist=True,
            showfliers=False,
            boxprops={
                "facecolor": SPLIT_COLORS[split],
                "alpha": 0.3,
            },
            medianprops={
                "color": "#222222",
                "linewidth": 2,
            },
        )

        offsets = 0.15 * np.sin(
            np.arange(len(values)) * 2.399963
        )

        ax.scatter(
            1 + offsets,
            values,
            color=SPLIT_COLORS[split],
            s=12,
            alpha=0.55,
            edgecolors="none",
        )

        ax.set_title(SPLIT_LABELS[split])
        ax.set_xlim(0.6, 1.4)
        ax.set_xticks([])
        ax.set_ylabel("Recordings per partition")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

        summary[split] = {
            "speakers": EXPECTED_SPEAKERS[split],
            "recordings_mean": float(np.mean(values)),
            "recordings_std": float(
                np.std(values, ddof=1)
            ),
            "recordings_min": int(np.min(values)),
            "recordings_max": int(np.max(values)),
        }

        ax.set_xlabel(
            f"Mean: {np.mean(values):.1f}\n"
            f"Range: {np.min(values)}-{np.max(values)}"
        )

    fig.suptitle(
        "Recording-count variability across 100 partitions",
        fontsize=14,
        fontweight="bold",
    )

    fig.text(
        0.5, 0.01,
        "Each point represents one partition. "
        "Panels use independent vertical scales.",
        ha="center",
        fontsize=9,
        color="#555555",
    )

    fig.tight_layout(rect=(0, 0.05, 1, 0.92))

    export(
        fig,
        "partition_recording_variability",
        "Recording-count distributions across the 100 frozen partitions.",
        inventory,
    )

    table = save_table(
        data,
        "partition_recording_counts.csv",
    )

    print("\n7.2.2 - Visualize partition design: PASSED")

    return summary, table


# 6. Task 7.2.3 - Visualize experimental pipeline

def visualize_pipeline(inventory):

    fig, ax = plt.subplots(figsize=(15, 7))

    ax.set_xlim(0, 15)
    ax.set_ylim(0, 7)
    ax.axis("off")

    def block(x, y, width, height, title, detail, color):

        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor=color,
            edgecolor="none",
        )

        ax.add_patch(patch)

        ax.text(
            x + width / 2,
            y + height * 0.72,
            title,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
        )

        ax.text(
            x + width / 2,
            y + height * 0.34,
            detail,
            ha="center",
            va="center",
            fontsize=9,
            linespacing=1.5,
        )

    def arrow(x1, y1, x2, y2):

        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#64748B",
                "linewidth": 1.6,
                "mutation_scale": 15,
            },
        )

    ax.set_title(
        "Experimental pipeline for mismatched SER evaluation",
        fontsize=16,
        fontweight="bold",
        pad=16,
    )

    ax.text(
        7.5, 6.6,
        "CREMA-D | XLS-R 300M | Family B codec degradation",
        ha="center",
        fontsize=11,
        color="#555555",
    )

    # 6.1 Clean training branch

    ax.text(
        0.3, 5.8,
        "CLEAN TRAINING BRANCH",
        fontsize=10,
        color="#0072B2",
        fontweight="bold",
    )

    block(
        0.3, 4.25, 3.1, 1.3,
        "Clean audio",
        "Frozen training speakers\n"
        "Clean validation for selection",
        "#E3EFF8",
    )

    block(
        4.0, 4.25, 3.1, 1.3,
        "XLS-R features",
        "Hidden-state index 12\n"
        "2,048-dimensional vectors",
        "#E3EFF8",
    )

    block(
        7.7, 4.25, 3.1, 1.3,
        "Preprocessing fit",
        "StandardScaler + optional PCA\n"
        "Training data only",
        "#E3EFF8",
    )

    block(
        11.4, 4.25, 3.1, 1.3,
        "Classifier fit",
        "SVM, MLP, RF, k-NN\n"
        "400 final model fits",
        "#E3EFF8",
    )

    # 6.2 Mismatched test branch

    ax.text(
        0.3, 3.55,
        "TEST EVALUATION BRANCH",
        fontsize=10,
        color="#009E73",
        fontweight="bold",
    )

    block(
        0.3, 2.0, 3.1, 1.3,
        "Evaluation audio",
        "Clean + identity\n"
        "25 codec conditions",
        "#E2F3EC",
    )

    block(
        4.0, 2.0, 3.1, 1.3,
        "XLS-R features",
        "Same frozen extractor\n"
        "Identical extraction settings",
        "#E2F3EC",
    )

    block(
        7.7, 2.0, 3.1, 1.3,
        "Preprocessing",
        "Reuse fitted scaler and PCA\n"
        "Transform only",
        "#E2F3EC",
    )

    block(
        11.4, 2.0, 3.1, 1.3,
        "Prediction",
        "Reuse clean-trained models\n"
        "10,800 evaluations",
        "#E2F3EC",
    )

    for y in [4.9, 2.65]:

        for x1, x2 in [
            (3.4, 4.0),
            (7.1, 7.7),
            (10.8, 11.4),
        ]:
            arrow(x1, y, x2, y)

    arrow(9.25, 4.2, 9.25, 3.35)
    arrow(12.95, 4.2, 12.95, 3.35)

    # 6.3 Statistical evaluation

    block(
        3.8, 0.15, 10.7, 1.05,
        "Statistical evaluation and analysis",
        "Macro-F1, accuracy, per-class F1, "
        "confusion matrices, paired differences and Wilcoxon tests",
        "#F0EDF7",
    )

    arrow(12.95, 1.95, 12.95, 1.25)

    fig.tight_layout()

    export(
        fig,
        "experimental_pipeline",
        "Clean-trained classifiers evaluated on clean, identity "
        "and codec-degraded test audio using frozen preprocessing.",
        inventory,
    )

    print("\n7.2.3 - Visualize experimental pipeline: PASSED")


# 7. Final validation and execution

def main():

    print("TASK 7.2 - EXPERIMENTAL DESIGN VISUALIZATION")
    print("=" * 70)

    manifest, partitions, hashes = load_inputs()

    inventory = []

    dataset_summary, tables = visualize_dataset(
        manifest,
        inventory,
    )

    partition_summary, table = visualize_partitions(
        manifest,
        partitions,
        inventory,
    )

    tables.append(table)

    visualize_pipeline(inventory)

    require(
        len(inventory) == 6,
        "Incorrect number of generated figures."
    )

    figure_files = [
        path
        for figure in inventory
        for path in figure["files"]
    ]

    require(
        len(figure_files)
        == len(set(figure_files))
        == 6,
        "Incorrect figure export inventory."
    )

    for name, checksum in hashes.items():

        require(
            sha256(ROOT / name) == checksum,
            f"Source file changed: {name}"
        )

    report = {
        "task": "7.2",
        "status": "PASSED",
        "activities": {
            "7.2.1": "PASSED",
            "7.2.2": "PASSED",
            "7.2.3": "PASSED",
        },
        "dataset_summary": dataset_summary,
        "partition_summary": partition_summary,
        "partitions_verified": len(partitions),
        "figures_generated": len(inventory),
        "figure_exports": len(figure_files),
        "figure_inventory": inventory,
        "tables": {
            name: sha256(ROOT / name)
            for name in tables
        },
        "source_files_checked": len(hashes),
        "source_files_unchanged": True,
        "model_training_performed": False,
        "feature_extraction_performed": False,
        "discrepancies": 0,
    }

    write_json(REPORT, report)

    print("\nDATASET SUMMARY")

    for name, value in dataset_summary.items():
        print(f"{name}: {value}")

    print("\nFINAL VALIDATION SUMMARY")
    print("=" * 70)
    print("Activities executed: 3")
    print("Recordings verified: 7442")
    print("Speakers verified: 91")
    print("Frozen partitions verified: 100")
    print("Figures generated:", len(inventory))
    print("Figure exports:", len(figure_files))
    print("Analytical tables:", len(tables))
    print("Source files checked:", len(hashes))
    print("Source files unchanged: Yes")
    print("Model training performed: No")
    print("Discrepancies: 0")

    print("\nVALIDATION REPORT")
    print(relative(REPORT))

    print("\nTASK 7.2: PASSED")


if __name__ == "__main__":
    main()