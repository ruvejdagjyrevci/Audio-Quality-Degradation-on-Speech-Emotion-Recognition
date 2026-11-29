
from pathlib import Path

import numpy as np

from t4_07_reproducible_processing import ordered_audio_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURE_PATH = (
    PROJECT_ROOT / "data/features/xlsr_300m/identity.npy"
)

EXPECTED_SHAPE = (7442, 2048)


def main():
    """Validate the complete identity XLS-R feature array."""

    # 1. The final identity feature file is verified.
    if not FEATURE_PATH.is_file():
        raise FileNotFoundError(FEATURE_PATH)

    # 2. The saved array is loaded without modification.
    features = np.load(
        FEATURE_PATH,
        mmap_mode="r",
        allow_pickle=False,
    )

    # 3. The expected dimensions and data type are verified.
    if features.shape != EXPECTED_SHAPE:
        raise ValueError(f"Invalid feature shape: {features.shape}")

    if features.dtype != np.float16:
        raise ValueError(f"Invalid data type: {features.dtype}")

    # 4. All feature values are checked in manageable chunks.
    for start in range(0, features.shape[0], 256):
        end = min(start + 256, features.shape[0])

        if not np.isfinite(features[start:end]).all():
            raise ValueError(f"Non-finite values in rows {start}:{end}")

    # 5. Manifest-ordered identity inputs are verified.
    paths = ordered_audio_paths("identity")

    if len(paths) != features.shape[0]:
        raise ValueError("Identity recording count mismatch.")

    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate identity recording paths.")

    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("Missing identity recording.")

    # 6. The validation results are reported.
    print("Feature file:", FEATURE_PATH)
    print("Feature shape:", features.shape)
    print("Feature dtype:", features.dtype)
    print("Recordings validated:", features.shape[0])
    print("All feature values finite: YES")
    print("Manifest-ordered inputs verified: YES")
    print("Identity feature validation: PASSED")


if __name__ == "__main__":
    main()
