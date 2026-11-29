# Identity recordings are generated and validated in batches.

# 1. Required libraries and functions are imported
import argparse
import csv
from pathlib import Path
from audio_paths import CLEAN_AUDIO_DIR, MANIFEST_FILE
from generate_identity import generate_identity


# 2. The expected recording count is defined
EXPECTED_RECORDINGS = 7442


# 3. Source recordings are loaded and validated
def load_source_files():

    # 3.1. Manifest records are loaded
    with MANIFEST_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        rows = list(csv.DictReader(file))

    # 3.2. The manifest count is verified
    assert len(rows) == EXPECTED_RECORDINGS, (
        f"Expected {EXPECTED_RECORDINGS} manifest rows, "
        f"found {len(rows)}"
    )

    # 3.3. Source filenames are retrieved
    source_names = [
        Path(row["path"]).name
        for row in rows
    ]

    # 3.4. Filenames are verified as unique
    assert len({
        name.casefold() for name in source_names
    }) == EXPECTED_RECORDINGS, (
        "Duplicate filenames found in the manifest."
    )

    # 3.5. Source paths are constructed
    source_files = sorted(
        CLEAN_AUDIO_DIR / name
        for name in source_names
    )

    # 3.6. Source recordings are verified
    for source_path in source_files:

        assert source_path.is_file(), (
            f"Missing source recording: {source_path}"
        )

    return source_files


# 4. Batch execution is configured
def main():

    # 4.1. Command-line arguments are defined
    parser = argparse.ArgumentParser(
        description="Generate and verify identity recordings."
    )

    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument(
        "--limit",
        type=int,
        help="Process only the first N recordings.",
    )

    mode.add_argument(
        "--all",
        action="store_true",
        help="Process all 7,442 recordings.",
    )

    args = parser.parse_args()

    # 4.2. Source recordings are loaded
    source_files = load_source_files()

    # 4.3. The selected recordings are determined
    if args.limit is not None:

        if not 1 <= args.limit <= len(source_files):
            parser.error("--limit must be between 1 and 7442.")

        selected_files = source_files[:args.limit]

    else:

        selected_files = source_files

    print("Task 3.3 — Batch identity generation")
    print(f"Available recordings: {len(source_files)}")
    print(f"Selected recordings: {len(selected_files)}")

    # 4.4. Selected recordings are generated and validated
    for index, source_path in enumerate(
        selected_files,
        start=1,
    ):

        print()
        print(
            f"Processing {index}/{len(selected_files)}: "
            f"{source_path.name}"
        )

        generate_identity(source_path)

    # 4.5. Completion results are reported
    print()
    print("Batch identity generation completed successfully.")
    print(f"Recordings validated: {len(selected_files)}")


# 5. The batch process is executed
if __name__ == "__main__":

    main()