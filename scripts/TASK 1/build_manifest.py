# 1. Import required libraries
# 1.1 pathlib is used to work with file and folder paths
# 1.2 pandas is used to create and export the manifest table
# 1.3 soundfile is used to read audio metadata such as duration and sample rate

from pathlib import Path

import pandas as pd
import soundfile as sf


# 2. Define the main input and output paths
# 2.1 AUDIO_DIR points to the clean CREMA-D WAV files
# 2.2 OUTPUT_FILE is the CSV file that will be created

AUDIO_DIR = Path("data/CREMA-D/AudioWAV")
OUTPUT_FILE = Path("outputs/TASK 1/manifest.csv")


# 3. Define the expected dataset properties
# 3.1 These values come from the official CREMA-D dataset description
# 3.2 They are used later to verify that the downloaded dataset is complete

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


# 4. Prepare a list for storing metadata
# 4.1 Each element in this list will represent one audio clip
# 4.2 Later, this list will be converted into a pandas DataFrame

rows = []


# 5. Find all WAV files in the CREMA-D AudioWAV folder
# 5.1 The files are sorted to keep the output deterministic and easy to inspect

wav_files = sorted(AUDIO_DIR.glob("*.wav"))


# 6. Process every WAV file one by one

for wav_path in wav_files:

    # 6.1 Split the filename into its four metadata components
    # Example:
    # 1005_IWW_DIS_XX.wav
    # -> speaker_id = 1005
    # -> sentence   = IWW
    # -> emotion    = DIS
    # -> intensity  = XX

    parts = wav_path.stem.split("_")


    # 6.2 Validate the expected filename structure
    # Every CREMA-D filename should contain exactly four underscore-separated parts

    if len(parts) != 4:
        raise ValueError(f"Unexpected filename format: {wav_path.name}")


    # 6.3 Assign the extracted filename values to meaningful variables

    speaker_id, sentence, emotion, intensity = parts


    # 6.4 Read the audio-file metadata
    # This gives access to properties such as duration and sample rate

    info = sf.info(wav_path)


    # 6.4.1 Validate that the audio file is mono

    if info.channels != 1:
        raise ValueError(
            f"Expected mono audio, but {wav_path.name} has {info.channels} channels."
        )


    # 6.5 Add one row of metadata for the current audio clip
    # This will later become one row in manifest.csv

    rows.append(
        {
            "path": wav_path.as_posix(),
            "speaker_id": speaker_id,
            "emotion": emotion,
            "intensity": intensity,
            "sentence": sentence,
            "duration_s": info.duration,
            "sample_rate": info.samplerate,
        }
    )


# 7. Convert all collected rows into a pandas DataFrame
# 7.1 This creates the tabular structure that will become manifest.csv

manifest = pd.DataFrame(rows)


# 8. Validate the total number of clips
# 8.1 CREMA-D should contain exactly 7,442 WAV files

assert len(manifest) == EXPECTED_ROWS, (
    f"Expected {EXPECTED_ROWS} rows, found {len(manifest)}"
)


# 9. Validate the number of unique speakers
# 9.1 CREMA-D should contain exactly 91 actors

assert manifest["speaker_id"].nunique() == EXPECTED_SPEAKERS, (
    f"Expected {EXPECTED_SPEAKERS} speakers, "
    f"found {manifest['speaker_id'].nunique()}"
)


# 9.2 Validate the number of unique sentences
# CREMA-D should contain exactly 12 sentences

assert manifest["sentence"].nunique() == 12, (
    f"Expected 12 sentences, found {manifest['sentence'].nunique()}"
)


# 10. Calculate the actual emotion-class counts
# 10.1 value_counts() counts the number of clips for each emotion
# 10.2 sort_index() keeps the emotion labels in a stable order
# 10.3 to_dict() converts the result into a dictionary for comparison

actual_class_counts = (
    manifest["emotion"]
    .value_counts()
    .sort_index()
    .to_dict()
)


# 11. Validate the emotion-class distribution
# 11.1 The actual counts must exactly match the official CREMA-D counts

assert actual_class_counts == EXPECTED_CLASS_COUNTS, (
    f"Class counts do not match: {actual_class_counts}"
)


# 12. Validate the audio sample rate
# 12.1 Every clean CREMA-D WAV file is expected to use a 16 kHz sample rate
# 12.2 No resampling should therefore be necessary at this stage

assert (manifest["sample_rate"] == 16000).all(), (
    "At least one file does not have a 16 kHz sample rate."
)


# 13. Save the completed manifest
# 13.1 index=False prevents pandas from adding an unnecessary row-number column

manifest.to_csv(OUTPUT_FILE, index=False)


# 14. Print a summary of the completed Task 1 checks
# 14.1 These outputs provide a quick visual confirmation that the manifest is correct

print("Task 1 manifest created successfully.")

print(f"Rows: {len(manifest)}")
print(f"Speakers: {manifest['speaker_id'].nunique()}")

print()
print("Class counts:")
print(manifest["emotion"].value_counts().sort_index())

print()
print("Intensity counts:")
print(manifest["intensity"].value_counts().sort_index())

print()
print("Sample rates:")
print(manifest["sample_rate"].value_counts().sort_index())

print()
print(f"Saved to: {OUTPUT_FILE.resolve()}")