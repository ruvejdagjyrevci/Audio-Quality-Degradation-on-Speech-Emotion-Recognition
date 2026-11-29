# Representative pilot recordings are selected and their corresponding audio files are verified.

# 1. Required libraries are imported
import csv
from collections import Counter
from pathlib import Path


# 2. Manifest, pilot and audio paths are defined
MANIFEST_PATH = Path("outputs/TASK 1/manifest.csv")
PILOT_PATH = Path("pilot/TASK 4/output/pilot_manifest.csv")

CLEAN_ROOT = Path("data/CREMA-D/AudioWAV")
IDENTITY_ROOT = Path("data/degraded_audio/identity")
FAMILY_B_ROOT = Path("data/degraded_audio/family_b")

# 3. The emotion categories are defined
EMOTIONS = ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")


# 4. The pilot recordings are selected and validated
def main():
    """Select and validate representative pilot recordings."""

    # 1. The original manifest is loaded.
    with MANIFEST_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        rows = list(reader)

    required = {"path", "speaker_id", "emotion", "duration_s"}

    if not required.issubset(columns):
        raise ValueError("Required manifest columns are missing.")

    if len(rows) != 7442:
        raise ValueError("Unexpected manifest size.")

    # 2. The recording positions are retained.
    records = [
        {"manifest_row": index + 1, **row}
        for index, row in enumerate(rows)
    ]

    # 3. Two recordings per emotion are selected.
    selected = []
    used_speakers = set()

    for emotion in EMOTIONS:
        candidates = sorted(
            (row for row in records if row["emotion"] == emotion),
            key=lambda row: (
                float(row["duration_s"]),
                row["path"],
            ),
        )

        if len(candidates) < 2:
            raise ValueError(f"Insufficient recordings: {emotion}")

        for fraction in (0.25, 0.75):
            target = round((len(candidates) - 1) * fraction)

            ranked = sorted(
                enumerate(candidates),
                key=lambda item: (
                    abs(item[0] - target),
                    item[0],
                ),
            )

            chosen = next(
                (
                    row for _, row in ranked
                    if row["speaker_id"] not in used_speakers
                ),
                None,
            )

            if chosen is None:
                raise ValueError(
                    f"No distinct speaker available: {emotion}"
                )

            selected.append(chosen)
            used_speakers.add(chosen["speaker_id"])

    # 4. The original manifest order is restored.
    selected.sort(key=lambda row: row["manifest_row"])

    assert len(selected) == 12
    assert len(used_speakers) == 12
    assert all(
        count == 2
        for count in Counter(
            row["emotion"] for row in selected
        ).values()
    )

    # 5. All 25 Family B conditions are identified.
    conditions = sorted(
        path for path in FAMILY_B_ROOT.iterdir()
        if path.is_dir()
    )

    if len(conditions) != 25:
        raise ValueError("Expected exactly 25 Family B conditions.")

    # 6. Corresponding files are verified across conditions.
    checked_files = 0

    for row in selected:
        stem = Path(row["path"]).stem

        paths = [
            CLEAN_ROOT / f"{stem}.wav",
            IDENTITY_ROOT / f"{stem}.flac",
        ]

        paths.extend(
            condition / f"{stem}.flac"
            for condition in conditions
        )

        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)

            checked_files += 1

    # 7. The selected recordings are saved.
    PILOT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with PILOT_PATH.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["manifest_row", *columns],
        )

        writer.writeheader()
        writer.writerows(selected)

    # 8. The selection results are reported.
    print("Pilot recordings:", len(selected))
    print("Unique speakers:", len(used_speakers))
    print("Emotion distribution:", dict(sorted(
        Counter(row["emotion"] for row in selected).items()
    )))
    print("Family B conditions:", len(conditions))
    print("Corresponding audio files verified:", checked_files)

    for row in selected:
        print(
            f"{row['manifest_row']:4} | "
            f"{row['speaker_id']} | "
            f"{row['emotion']} | "
            f"{float(row['duration_s']):.3f}s | "
            f"{Path(row['path']).stem}"
        )

    print("Pilot manifest:", PILOT_PATH)
    print("Pilot recording selection: PASSED")


# 5. The pilot recording selection is executed
if __name__ == "__main__":
    main()