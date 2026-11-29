
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURE_ROOT = PROJECT_ROOT / "data/features/xlsr_300m"

CLEAN_PATH = FEATURE_ROOT / "clean.npy"
IDENTITY_PATH = FEATURE_ROOT / "identity.npy"

EXPECTED_SHAPE = (7442, 2048)


def main():
    """Verify full clean and identity feature consistency."""

    # 1. Both feature arrays are loaded without modification.
    clean = np.load(
        CLEAN_PATH,
        mmap_mode="r",
        allow_pickle=False,
    )
    identity = np.load(
        IDENTITY_PATH,
        mmap_mode="r",
        allow_pickle=False,
    )

    # 2. The expected dimensions and storage types are verified.
    for name, array in [
        ("Clean", clean),
        ("Identity", identity),
    ]:
        if array.shape != EXPECTED_SHAPE:
            raise ValueError(f"Invalid {name} shape: {array.shape}")

        if array.dtype != np.float16:
            raise ValueError(f"Invalid {name} data type: {array.dtype}")

    # 3. All corresponding feature vectors are compared.
    matching_rows = 0
    differing_values = 0
    max_difference = 0.0

    for start in range(0, EXPECTED_SHAPE[0], 256):
        end = min(start + 256, EXPECTED_SHAPE[0])

        clean_batch = clean[start:end]
        identity_batch = identity[start:end]

        if not (
            np.isfinite(clean_batch).all()
            and np.isfinite(identity_batch).all()
        ):
            raise ValueError("Non-finite feature values detected.")

        equal = clean_batch == identity_batch

        matching_rows += int(np.all(equal, axis=1).sum())
        differing_values += int((~equal).sum())

        difference = np.abs(
            clean_batch.astype(np.float32)
            - identity_batch.astype(np.float32)
        )

        max_difference = max(
            max_difference,
            float(difference.max()),
        )

    # 4. The comparison results are reported.
    print("Clean shape:", clean.shape)
    print("Identity shape:", identity.shape)
    print("Matching recordings:", matching_rows, "/ 7442")
    print("Recordings with differences:", 7442 - matching_rows)
    print("Differing feature values:", differing_values)
    print("Maximum absolute difference:", max_difference)

    # 5. Unexpected differences are flagged for investigation.
    if differing_values != 0:
        raise ValueError(
            "Clean and identity features differ. "
            "Further investigation is required."
        )

    print("Full clean-identity consistency: PASSED")


if __name__ == "__main__":
    main()
