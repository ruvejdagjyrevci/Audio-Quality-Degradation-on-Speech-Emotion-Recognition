# The XLS-R pilot outputs are verified and a verification report is generated.

# 1. Required libraries are imported
import csv
from collections import Counter
from pathlib import Path

import numpy as np


# 2. Project, pilot and report paths are defined
PROJECT_ROOT = Path(__file__).resolve().parents[3]

PILOT_ROOT = PROJECT_ROOT / "pilot/TASK 4/output"
PILOT_MANIFEST = PILOT_ROOT / "pilot_manifest.csv"
ORIGINAL_MANIFEST = PROJECT_ROOT / "outputs/TASK 1/manifest.csv"

FAMILY_B_ROOT = (
    PROJECT_ROOT / "data/degraded_audio/family_b"
)

REPORT_PATH = PILOT_ROOT / "pilot_verification_report.txt"

# 3. The expected pilot properties are defined
EXPECTED_SHAPE = (12, 2048)
EXPECTED_EMOTIONS = {"ANG", "DIS", "FEA", "HAP", "NEU", "SAD"}


# 4. The pilot outputs are verified
def main():
    """Verify the complete XLS-R pilot outputs."""

    # 1. The original and pilot manifests are loaded.
    with ORIGINAL_MANIFEST.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        original_rows = list(csv.DictReader(file))

    with PILOT_MANIFEST.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        pilot_rows = list(csv.DictReader(file))

    if len(original_rows) != 7442:
        raise ValueError("Invalid original manifest size.")

    if len(pilot_rows) != 12:
        raise ValueError("Invalid pilot manifest size.")

    # 2. The pilot selection is validated.
    speakers = [row["speaker_id"] for row in pilot_rows]
    emotions = Counter(row["emotion"] for row in pilot_rows)
    positions = [int(row["manifest_row"]) for row in pilot_rows]

    assert len(set(speakers)) == 12
    assert set(emotions) == EXPECTED_EMOTIONS
    assert all(count == 2 for count in emotions.values())
    assert positions == sorted(positions)
    assert len(set(positions)) == 12

    # 3. The original manifest correspondence is verified.
    for row in pilot_rows:
        position = int(row["manifest_row"])

        if not 1 <= position <= len(original_rows):
            raise ValueError("Invalid manifest row position.")

        original = original_rows[position - 1]

        for column in ("path", "speaker_id", "emotion"):
            if row[column] != original[column]:
                raise ValueError(
                    f"Manifest mismatch at row {position}: {column}"
                )

    # 4. All expected feature arrays are identified.
    conditions = sorted(
        path.name
        for path in FAMILY_B_ROOT.iterdir()
        if path.is_dir()
    )

    if len(conditions) != 25:
        raise ValueError("Invalid number of codec conditions.")

    expected_paths = [
        PILOT_ROOT / "clean_features.npy",
        PILOT_ROOT / "identity_features.npy",
    ]

    expected_paths.extend(
        PILOT_ROOT / "family_b" / f"{condition}.npy"
        for condition in conditions
    )

    actual_paths = set(PILOT_ROOT.rglob("*.npy"))

    if actual_paths != set(expected_paths):
        raise ValueError(
            "Missing or unexpected pilot feature arrays."
        )

    # 5. All stored feature arrays are validated.
    for path in expected_paths:
        array = np.load(path, allow_pickle=False)

        if array.shape != EXPECTED_SHAPE:
            raise ValueError(f"Invalid shape: {path}")

        if array.dtype != np.float16:
            raise ValueError(f"Invalid dtype: {path}")

        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite features: {path}")

    # 6. Clean and identity feature agreement is verified.
    clean = np.load(expected_paths[0], allow_pickle=False)
    identity = np.load(expected_paths[1], allow_pickle=False)

    if not np.array_equal(clean, identity):
        raise ValueError("Clean and identity features differ.")

    # 7. The final verification report is prepared.
    report_lines = [
        "TASK 4.4 - PILOT VERIFICATION REPORT",
        "=" * 42,
        "Pilot recordings: 12",
        "Unique speakers: 12",
        f"Emotion distribution: {dict(sorted(emotions.items()))}",
        "Original manifest correspondence: PASSED",
        "Manifest ordering: PASSED",
        "Codec conditions: 25",
        f"Feature arrays verified: {len(expected_paths)}",
        f"Feature shape: {EXPECTED_SHAPE}",
        "Feature dtype: float16",
        "All feature values finite: YES",
        "Clean/identity exact matches: 12/12",
        "Clean/identity maximum difference: 0.0",
        "",
        "FINAL PILOT VERIFICATION: PASSED",
    ]

    # 8. The report is saved and displayed.
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    REPORT_PATH.write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(report_lines))
    print("Report:", REPORT_PATH)


# 5. The pilot verification is executed
if __name__ == "__main__":
    main()