# The Task 1 manifest is validated for Task 2 partitioning.

# 1. Required libraries are imported
from pathlib import Path
import pandas as pd


# 2. The input manifest path is defined
MANIFEST_FILE = Path("outputs/TASK 1/manifest.csv")


# 3. Expected dataset properties are defined
EXPECTED_ROWS = 7442
EXPECTED_SPEAKERS = 91

EXPECTED_CLASS_COUNTS = {
    "ANG": 1271,
    "DIS": 1271,
    "FEA": 1271,
    "HAP": 1271,
    "NEU": 1087,
    "SAD": 1271,
}

EXPECTED_EMOTIONS = set(EXPECTED_CLASS_COUNTS.keys())


# 4. The Task 1 manifest is loaded
manifest = pd.read_csv(MANIFEST_FILE)


# 5. Required manifest columns are validated
required_columns = {
    "path",
    "speaker_id",
    "emotion",
    "intensity",
    "sentence",
    "duration_s",
    "sample_rate",
}

missing_columns = required_columns - set(manifest.columns)

assert not missing_columns, (
    f"Missing required manifest columns: {sorted(missing_columns)}"
)


# 6. The total recording count is verified
assert len(manifest) == EXPECTED_ROWS, (
    f"Expected {EXPECTED_ROWS} rows, found {len(manifest)}"
)


# 7. Unique speaker identifiers are validated
speaker_ids = sorted(
    manifest["speaker_id"]
    .astype(str)
    .unique()
)

assert len(speaker_ids) == EXPECTED_SPEAKERS, (
    f"Expected {EXPECTED_SPEAKERS} speakers, found {len(speaker_ids)}"
)


# 8. Emotion labels are validated
actual_emotions = set(manifest["emotion"].unique())

assert actual_emotions == EXPECTED_EMOTIONS, (
    f"Unexpected emotion labels found: {sorted(actual_emotions)}"
)


# 9. Global emotion-class counts are calculated
global_class_counts = (
    manifest["emotion"]
    .value_counts()
    .sort_index()
)


# 10. Global emotion-class counts are validated
assert global_class_counts.to_dict() == EXPECTED_CLASS_COUNTS, (
    f"Class counts do not match: {global_class_counts.to_dict()}"
)


# 11. Global emotion-class proportions are calculated
global_class_proportions = (
    manifest["emotion"]
    .value_counts(normalize=True)
    .sort_index()
)


# 12. Recordings per speaker are calculated
clips_per_speaker = (
    manifest
    .groupby("speaker_id")
    .size()
    .sort_index()
)


# 13. Input validation results are reported
print("Task 2 input validation completed successfully.")

print()
print(f"Rows: {len(manifest)}")
print(f"Speakers: {len(speaker_ids)}")

print()
print("Emotion classes:")
print(sorted(actual_emotions))

print()
print("Global class counts:")
print(global_class_counts)

print()
print("Global class proportions (%):")
print((global_class_proportions * 100).round(4))

print()
print("Clips per speaker:")
print(f"Minimum: {clips_per_speaker.min()}")
print(f"Maximum: {clips_per_speaker.max()}")
print(f"Mean: {clips_per_speaker.mean():.2f}")