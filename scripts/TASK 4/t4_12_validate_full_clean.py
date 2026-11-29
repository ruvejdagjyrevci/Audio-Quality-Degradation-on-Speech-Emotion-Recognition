from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    PROJECT_ROOT / "data/features/xlsr_300m/clean.npy"
)

EXPECTED_SHAPE = (7442, 2048)
EXPECTED_DTYPE = np.float16


def main():
    """Validate the complete clean XLS-R feature array."""

    # 1. The final clean feature file is verified.
    if not FEATURE_PATH.is_file():
        raise FileNotFoundError(FEATURE_PATH)

    # 2. The saved array is loaded without modifying it.
    features = np.load(
        FEATURE_PATH,
        mmap_mode="r",
        allow_pickle=False,
    )

    # 3. The expected dimensions are verified.
    if features.shape != EXPECTED_SHAPE:
        raise ValueError(
            f"Unexpected feature shape: {features.shape}"
        )

    # 4. The expected storage type is verified.
    if features.dtype != EXPECTED_DTYPE:
        raise ValueError(
            f"Unexpected data type: {features.dtype}"
        )

    # 5. All feature values are checked in manageable chunks.
    checked = 0

    for start in range(0, features.shape[0], 256):
        end = min(start + 256, features.shape[0])

        if not np.isfinite(features[start:end]).all():
            raise ValueError(
                f"Non-finite feature values in rows {start}:{end}"
            )

        checked += end - start

    # 6. The final validation results are reported.
    print("Feature file:", FEATURE_PATH)
    print("Feature shape:", features.shape)
    print("Feature dtype:", features.dtype)
    print("Recordings validated:", checked)
    print("All feature values finite: YES")
    print("Clean feature validation: PASSED")


if __name__ == "__main__":
    main()
