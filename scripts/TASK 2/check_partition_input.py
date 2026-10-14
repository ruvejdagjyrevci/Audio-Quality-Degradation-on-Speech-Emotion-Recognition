# 1. Import required libraries
# 1.1 pathlib is used to work with file paths
# 1.2 pandas is used to load and inspect the Task 1 manifest
from pathlib import Path
import pandas as pd

# 2. Define the input manifest path
# 2.1 The validated manifest created in Task 1 is used as the input for Task 2
MANIFEST_FILE = Path("outputs/TASK 1/manifest.csv")

# 3. Define the expected dataset properties
# 3.1 These values confirm that Task 2 starts from the correct CREMA-D dataset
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

# 4. Load the Task 1 manifest
# 4.1 Each row represents one CREMA-D audio clip
manifest = pd.read_csv(MANIFEST_FILE)


# 5. Validate the columns required for Task 2
# 5.1 speaker_id is required for speaker-disjoint partitioning
# 5.2 emotion is required for checking class proportions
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


# 6. Validate the total number of clips
# 6.1 The manifest should contain exactly 7,442 rows
assert len(manifest) == EXPECTED_ROWS, (
    f"Expected {EXPECTED_ROWS} rows, found {len(manifest)}"
)

# 7. Extract and validate the unique speakers
# 7.1 Task 2 will partition these speakers into train, validation, and test sets
speaker_ids = sorted(
    manifest["speaker_id"]
    .astype(str)
    .unique()
)

assert len(speaker_ids) == EXPECTED_SPEAKERS, (
    f"Expected {EXPECTED_SPEAKERS} speakers, found {len(speaker_ids)}"
)

# 8. Validate the emotion labels
# 8.1 CREMA-D should contain exactly the six expected emotion classes

actual_emotions = set(manifest["emotion"].unique())
assert actual_emotions == EXPECTED_EMOTIONS, (
    f"Unexpected emotion labels found: {sorted(actual_emotions)}"
)


# 9. Calculate the global emotion-class counts
# 9.1 These counts represent the class distribution of the full dataset
global_class_counts = (
    manifest["emotion"]
    .value_counts()
    .sort_index()
)

# 10. Validate the global emotion-class counts
# 10.1 The counts must match the validated CREMA-D distribution from Task 1
assert global_class_counts.to_dict() == EXPECTED_CLASS_COUNTS, (
    f"Class counts do not match: {global_class_counts.to_dict()}"
)


# 11. Calculate the global emotion-class proportions
# 11.1 These proportions will later be used to evaluate the class balance
#      of the train, validation, and test splits
global_class_proportions = (
    manifest["emotion"]
    .value_counts(normalize=True)
    .sort_index()
)

# 12. Calculate the number of clips belonging to each speaker
# 12.1 These counts are inspected because entire speakers will be assigned
#      to train, validation, or test
# 12.2 No fixed clip-count range is enforced because the official dataset
#      does not contain exactly the same number of clips for every speaker
clips_per_speaker = (
    manifest
    .groupby("speaker_id")
    .size()
    .sort_index()
)


# 13. Print a summary of the Task 2 input validation
# 13.1 These outputs confirm that the manifest is ready for partition generation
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