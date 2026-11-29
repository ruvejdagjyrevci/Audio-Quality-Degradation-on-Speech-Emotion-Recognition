import sys
from pathlib import Path

from t4_06_feature_storage import (
    EXPECTED_RECORDINGS,
    feature_paths,
)
from t4_07_reproducible_processing import ordered_audio_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK_3_SCRIPTS = PROJECT_ROOT / "scripts/TASK 3"

sys.path.insert(0, str(TASK_3_SCRIPTS))

from codec_config import CODEC_CONDITIONS


BATCH_SIZE = 1
DEVICE = "cpu"
EXPECTED_CONDITIONS = 25


def get_condition_ids():
    """Return Family B conditions in their configured order."""

    # 1. The original Task 3 codec identifiers are loaded.
    conditions = tuple(CODEC_CONDITIONS)

    if len(conditions) != EXPECTED_CONDITIONS:
        raise ValueError("Expected exactly 25 codec conditions.")

    return conditions


def iter_condition_batches(condition_id, start=0):
    """Yield manifest-ordered audio batches for one condition."""

    # 1. The requested codec condition is validated.
    if condition_id not in CODEC_CONDITIONS:
        raise ValueError(f"Unknown codec condition: {condition_id}")

    # 2. The audio paths are loaded in manifest order.
    paths = ordered_audio_paths("family_b", condition_id)

    if len(paths) != EXPECTED_RECORDINGS:
        raise ValueError("Unexpected recording count.")

    if not 0 <= start <= len(paths):
        raise ValueError("Invalid starting position.")

    # 3. Recordings are divided into ordered CPU-safe batches.
    for index in range(start, len(paths), BATCH_SIZE):
        yield index, paths[index:index + BATCH_SIZE]


def main():
    """Verify the Family B batch-processing configuration."""

    # 1. The project working directory is verified.
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise RuntimeError(
            "Run this script from the project root."
        )

    conditions = get_condition_ids()
    total_recordings = 0

    print("Device:", DEVICE)
    print("Batch size:", BATCH_SIZE)
    print("Codec conditions:", len(conditions))
    print()

    # 2. Every condition's recording inputs are verified.
    for condition_id in conditions:
        paths = ordered_audio_paths("family_b", condition_id)

        if len(paths) != EXPECTED_RECORDINGS:
            raise ValueError(
                f"Invalid recording count: {condition_id}"
            )

        if len(set(paths)) != len(paths):
            raise ValueError(
                f"Duplicate input paths: {condition_id}"
            )

        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)

        # 3. The existing output mappings are verified.
        feature_path, metadata_path = feature_paths(
            "family_b",
            condition_id,
        )

        if feature_path.suffix != ".npy":
            raise ValueError("Invalid feature output path.")

        if metadata_path.suffix != ".json":
            raise ValueError("Invalid metadata output path.")

        total_recordings += len(paths)

        print(
            f"{condition_id}: "
            f"{len(paths)} recordings verified"
        )

    # 4. The complete processing workload is confirmed.
    expected_total = (
        EXPECTED_CONDITIONS * EXPECTED_RECORDINGS
    )

    if total_recordings != expected_total:
        raise ValueError("Unexpected processing workload.")

    print()
    print("Total recordings:", total_recordings)
    print("Processing order: One condition at a time")
    print("Recording order: Task 1 manifest order")
    print("Family B batch configuration: PASSED")


if __name__ == "__main__":
    main()
