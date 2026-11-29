# XLS-R features are extracted from the selected identity pilot recordings.

# 1. Required libraries are imported
import csv
import sys
from pathlib import Path

import numpy as np


# 2. The project root is defined
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# 3. The Task 4 scripts directory is added to the import path
sys.path.insert(
    0,
    str(PROJECT_ROOT / "scripts" / "TASK 4"),
)

# 4. The Task 4 extraction functions are imported
from t4_07_reproducible_processing import (
    configure_reproducibility,
    extract_batch,
)
from t4_03_xlsr_inference import load_xlsr


# 5. Pilot manifest, identity audio and output paths are defined
PILOT_MANIFEST = (
    PROJECT_ROOT / "pilot/TASK 4/output/pilot_manifest.csv"
)

IDENTITY_ROOT = (
    PROJECT_ROOT / "data/degraded_audio/identity"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "pilot/TASK 4/output/identity_features.npy"
)


# 6. The identity pilot features are extracted
def main():
    """Extract XLS-R features from selected identity recordings."""

    # 1. Reproducible processing is configured.
    configure_reproducibility()

    # 2. The pilot manifest is loaded.
    with PILOT_MANIFEST.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 12:
        raise ValueError("Expected exactly 12 pilot recordings.")

    # 3. The identity recording paths are prepared.
    paths = [
        IDENTITY_ROOT / f"{Path(row['path']).stem}.flac"
        for row in rows
    ]

    if len(set(paths)) != 12:
        raise ValueError("Duplicate pilot recordings detected.")

    if not all(path.is_file() for path in paths):
        raise FileNotFoundError(
            "One or more identity recordings are missing."
        )

    # 4. The pretrained XLS-R model is loaded once.
    print("Loading XLS-R model...", flush=True)
    extractor, model = load_xlsr()

    # 5. The identity recordings are processed in pilot order.
    vectors = []

    for index, path in enumerate(paths, start=1):
        features = extract_batch(
            [path],
            extractor,
            model,
        )

        if features.shape != (1, 2048):
            raise ValueError("Unexpected feature dimensions.")

        vectors.append(features[0])

        print(
            f"[{index:02d}/12] {path.name}: PASSED",
            flush=True,
        )

    # 6. The feature vectors are combined and converted.
    array = np.stack(vectors).astype(np.float16)

    if array.shape != (12, 2048):
        raise ValueError("Invalid pilot feature array shape.")

    if not np.isfinite(array).all():
        raise ValueError("Non-finite features detected.")

    # 7. The identity feature array is saved.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_PATH, array)

    # 8. The extraction results are reported.
    print("Pilot recordings processed:", len(paths))
    print("Feature array shape:", array.shape)
    print("Feature dtype:", array.dtype)
    print("Output:", OUTPUT_PATH)
    print("Identity pilot extraction: PASSED")


# 7. The identity pilot extraction is executed
if __name__ == "__main__":
    main()