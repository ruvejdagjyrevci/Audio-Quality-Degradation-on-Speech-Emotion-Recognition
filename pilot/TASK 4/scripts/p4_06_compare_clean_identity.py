# XLS-R features of the clean and identity pilot recordings are compared.

# 1. Required libraries are imported
import csv
from pathlib import Path

import numpy as np


# 2. Project, pilot output, manifest and feature paths are defined
PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = PROJECT_ROOT / "pilot/TASK 4/output"

MANIFEST_PATH = OUTPUT_ROOT / "pilot_manifest.csv"
CLEAN_PATH = OUTPUT_ROOT / "clean_features.npy"
IDENTITY_PATH = OUTPUT_ROOT / "identity_features.npy"


# 3. The clean and identity pilot features are compared
def main():
    """Compare clean and identity XLS-R pilot features."""

    # 1. The pilot manifest is loaded.
    with MANIFEST_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 12:
        raise ValueError("Expected 12 pilot recordings.")

    # 2. Both feature arrays are loaded.
    clean = np.load(CLEAN_PATH, allow_pickle=False)
    identity = np.load(IDENTITY_PATH, allow_pickle=False)

    # 3. The dimensions and data types are validated.
    if clean.shape != (12, 2048):
        raise ValueError("Invalid clean feature shape.")

    if identity.shape != (12, 2048):
        raise ValueError("Invalid identity feature shape.")

    if clean.dtype != np.float16 or identity.dtype != np.float16:
        raise ValueError("Expected float16 feature arrays.")

    if not np.isfinite(clean).all():
        raise ValueError("Non-finite clean features detected.")

    if not np.isfinite(identity).all():
        raise ValueError("Non-finite identity features detected.")

    # 4. Absolute feature differences are calculated.
    differences = np.abs(
        clean.astype(np.float32)
        - identity.astype(np.float32)
    )

    # 5. Every corresponding recording is compared.
    exact_matches = 0

    for index, row in enumerate(rows):
        identifier = Path(row["path"]).stem
        maximum_difference = float(differences[index].max())
        identical = np.array_equal(clean[index], identity[index])

        if identical:
            exact_matches += 1

        print(
            f"[{index + 1:02d}/12] {identifier} | "
            f"Max difference: {maximum_difference:.8f} | "
            f"Exact match: {identical}"
        )

    # 6. The overall comparison results are reported.
    print("Recordings compared:", len(rows))
    print("Exact feature matches:", exact_matches)
    print("Maximum absolute difference:", float(differences.max()))
    print("Mean absolute difference:", float(differences.mean()))

    if exact_matches != 12:
        raise ValueError(
            "Clean and identity features differ. "
            "Further investigation is required."
        )

    print("Clean/identity feature comparison: PASSED")


# 4. The clean/identity comparison is executed
if __name__ == "__main__":
    main()