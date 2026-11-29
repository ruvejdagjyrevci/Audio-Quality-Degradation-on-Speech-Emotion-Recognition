# The saved XLS-R pilot feature arrays are validated for completeness, shape, data type and finite values.

# 1. Required libraries are imported
from pathlib import Path

import numpy as np


# 2. Project, pilot output and degraded audio paths are defined
PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_ROOT = PROJECT_ROOT / "pilot/TASK 4/output"

FAMILY_B_ROOT = (
    PROJECT_ROOT / "data/degraded_audio/family_b"
)

# 3. The expected feature array properties are defined
EXPECTED_SHAPE = (12, 2048)
EXPECTED_DTYPE = np.float16


# 4. The pilot feature arrays are validated
def main():
    """Validate the saved XLS-R pilot feature arrays."""

    # 1. The expected Family B conditions are identified.
    conditions = sorted(
        path.name
        for path in FAMILY_B_ROOT.iterdir()
        if path.is_dir()
    )

    if len(conditions) != 25:
        raise ValueError("Expected exactly 25 codec conditions.")

    # 2. The 27 expected feature paths are constructed.
    expected = {
        OUTPUT_ROOT / "clean_features.npy",
        OUTPUT_ROOT / "identity_features.npy",
    }

    expected.update(
        OUTPUT_ROOT / "family_b" / f"{condition}.npy"
        for condition in conditions
    )

    # 3. The saved files are compared with the expected files.
    actual = set(OUTPUT_ROOT.rglob("*.npy"))

    missing = expected - actual
    unexpected = actual - expected

    if missing:
        raise ValueError(f"Missing feature files: {missing}")

    if unexpected:
        raise ValueError(f"Unexpected feature files: {unexpected}")

    # 4. Every saved feature array is independently loaded.
    for index, path in enumerate(sorted(expected), start=1):
        array = np.load(path, allow_pickle=False)

        # 5. Dimensions, dtype, and numerical values are validated.
        if array.shape != EXPECTED_SHAPE:
            raise ValueError(
                f"Invalid shape in {path.name}: {array.shape}"
            )

        if array.dtype != EXPECTED_DTYPE:
            raise ValueError(
                f"Invalid dtype in {path.name}: {array.dtype}"
            )

        if not np.isfinite(array).all():
            raise ValueError(
                f"Non-finite values in {path.name}"
            )

        print(
            f"[{index:02d}/27] {path.name}: "
            f"shape={array.shape} | "
            f"dtype={array.dtype} | PASSED",
            flush=True,
        )

    # 6. The final verification results are reported.
    print("Feature arrays verified:", len(expected))
    print("Expected shape:", EXPECTED_SHAPE)
    print("Expected dtype:", np.dtype(EXPECTED_DTYPE).name)
    print("Missing arrays:", len(missing))
    print("Unexpected arrays:", len(unexpected))
    print("All feature values finite: YES")
    print("Pilot feature validation: PASSED")


# 5. The pilot feature validation is executed
if __name__ == "__main__":
    main()