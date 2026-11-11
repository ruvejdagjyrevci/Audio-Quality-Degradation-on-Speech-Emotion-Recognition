# Audio input and output paths are defined and validated.

# 1. Required libraries and configurations are imported
import csv
from pathlib import Path
from codec_config import CODEC_CONDITIONS, IDENTITY_CONDITION


# 2. Input and output directories are defined
CLEAN_AUDIO_DIR = Path("data/CREMA-D/AudioWAV")
DEGRADED_AUDIO_DIR = Path("data/degraded_audio")
MANIFEST_FILE = Path("outputs/TASK 1/manifest.csv")


# 3. Expected dataset and condition counts are defined
EXPECTED_RECORDINGS = 7442
EXPECTED_CODEC_CONDITIONS = 25
EXPECTED_TOTAL_CONDITIONS = 26


# 4. Output paths are constructed
def get_output_path(source_path, condition_id):

    source_path = Path(source_path)

    # 4.1 The output directory is selected
    if condition_id == IDENTITY_CONDITION:
        output_dir = DEGRADED_AUDIO_DIR / "identity"

    elif condition_id in CODEC_CONDITIONS:
        output_dir = (
            DEGRADED_AUDIO_DIR / "family_b" / condition_id
        )

    else:
        raise ValueError(
            f"Unknown audio condition: {condition_id}"
        )

    # 4.2 The original filename stem is preserved
    return output_dir / f"{source_path.stem}.flac"


# 5. Input files and directories are verified
if __name__ == "__main__":

    assert CLEAN_AUDIO_DIR.is_dir(), (
        f"Clean audio directory not found: {CLEAN_AUDIO_DIR}"
    )

    assert MANIFEST_FILE.is_file(), (
        f"Manifest file not found: {MANIFEST_FILE}"
    )


    # 6. Output naming conventions are verified
    # 6.1 A test recording is selected
    source_file = (
        CLEAN_AUDIO_DIR / "1001_DFA_ANG_XX.wav"
    )

    assert source_file.is_file(), (
        f"Original recording not found: {source_file}"
    )

    # 6.2 Test conditions are defined
    test_conditions = [
        IDENTITY_CONDITION,
        "g711_ulaw",
        "aac_128k",
    ]

    print("Task 3 audio path verification:")

    print()
    print(f"Original: {source_file}")

    # 6.3 Output filenames and extensions are verified
    for condition_id in test_conditions:

        output_path = get_output_path(
            source_file,
            condition_id,
        )

        assert output_path.stem == source_file.stem
        assert output_path.suffix == ".flac"
        assert output_path != source_file

        print(f"{condition_id}: {output_path}")


    # 7. Output paths for all conditions are validated
    # 7.1 Codec and condition counts are verified
    assert len(CODEC_CONDITIONS) == EXPECTED_CODEC_CONDITIONS, (
        f"Expected {EXPECTED_CODEC_CONDITIONS} codecs, "
        f"found {len(CODEC_CONDITIONS)}"
    )

    all_conditions = [
        IDENTITY_CONDITION,
        *CODEC_CONDITIONS,
    ]

    assert len(all_conditions) == EXPECTED_TOTAL_CONDITIONS, (
        f"Expected {EXPECTED_TOTAL_CONDITIONS} conditions, "
        f"found {len(all_conditions)}"
    )

    # 7.2 Condition identifiers are verified as unique
    assert len(set(all_conditions)) == EXPECTED_TOTAL_CONDITIONS, (
        "Duplicate condition identifiers were detected."
    )

    # 7.3 Output paths are verified as unique
    all_output_paths = [
        get_output_path(source_file, condition_id)
        for condition_id in all_conditions
    ]

    assert len(all_output_paths) == EXPECTED_TOTAL_CONDITIONS

    assert len(set(all_output_paths)) == EXPECTED_TOTAL_CONDITIONS, (
        "Duplicate output paths were detected."
    )

    for output_path in all_output_paths:

        assert output_path.stem == source_file.stem
        assert output_path.suffix == ".flac"
        assert output_path != source_file

    print()
    print(
        f"Unique output paths verified: "
        f"{len(all_output_paths)}"
    )


    # 8. Original recordings are validated
    # 8.1 All WAV recordings are retrieved
    source_files = sorted(
        CLEAN_AUDIO_DIR.glob("*.wav")
    )

    # 8.2 The expected recording count is verified
    assert len(source_files) == EXPECTED_RECORDINGS, (
        f"Expected {EXPECTED_RECORDINGS} recordings, "
        f"found {len(source_files)}"
    )

    # 8.3 Original filenames are verified as unique
    source_names = {
        source_path.name.casefold()
        for source_path in source_files
    }

    assert len(source_names) == EXPECTED_RECORDINGS, (
        "Duplicate original recording filenames were detected."
    )


    # 9. The Task 1 manifest is validated
    # 9.1 Manifest records are loaded
    with MANIFEST_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        manifest_rows = list(
            csv.DictReader(file)
        )

    # 9.2 The expected manifest count is verified
    assert len(manifest_rows) == EXPECTED_RECORDINGS, (
        f"Expected {EXPECTED_RECORDINGS} manifest rows, "
        f"found {len(manifest_rows)}"
    )

    # 9.3 Manifest filenames are retrieved
    manifest_names = [
        Path(row["path"]).name.casefold()
        for row in manifest_rows
    ]

    # 9.4 Manifest filenames are verified
    assert len(set(manifest_names)) == EXPECTED_RECORDINGS, (
        "Duplicate recording filenames were found in the manifest."
    )

    assert set(manifest_names) == source_names, (
        "Original WAV filenames do not match the Task 1 manifest."
    )


    # 10. The complete input-to-output mapping is validated
    unique_output_paths = set()

    for source_path in source_files:

        for condition_id in all_conditions:

            output_path = get_output_path(
                source_path,
                condition_id,
            )

            # 10.1 The filename and format are verified
            assert output_path.stem == source_path.stem
            assert output_path.suffix == ".flac"

            # 10.2 The original recording is protected
            assert output_path != source_path

            # 10.3 Output paths are normalized for comparison
            path_key = str(output_path).casefold()

            # 10.4 Duplicate output paths are rejected
            assert path_key not in unique_output_paths, (
                f"Duplicate output path detected: {output_path}"
            )

            unique_output_paths.add(path_key)


    # 11. The total output path count is verified
    expected_output_count = (
        EXPECTED_RECORDINGS * EXPECTED_TOTAL_CONDITIONS
    )

    assert len(unique_output_paths) == expected_output_count, (
        f"Expected {expected_output_count} output paths, "
        f"found {len(unique_output_paths)}"
    )


    # 12. Final verification results are reported
    print()
    print("Complete dataset mapping verification:")

    print(f"Original recordings: {len(source_files)}")
    print("Manifest filenames: matched")
    print(f"Codec conditions: {len(CODEC_CONDITIONS)}")
    print(f"Identity control: {IDENTITY_CONDITION}")
    print(f"Conditions per recording: {len(all_conditions)}")
    print(f"Unique output paths: {len(unique_output_paths)}")

    print()
    print("Audio output paths validated successfully.")