# XLS-R features are extracted from the selected pilot recordings for all 25 Family B codec conditions.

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


# 5. Pilot manifest, degraded audio and output paths are defined
PILOT_MANIFEST = (
    PROJECT_ROOT / "pilot/TASK 4/output/pilot_manifest.csv"
)

FAMILY_B_ROOT = (
    PROJECT_ROOT / "data/degraded_audio/family_b"
)

OUTPUT_ROOT = (
    PROJECT_ROOT / "pilot/TASK 4/output/family_b"
)


# 6. The Family B pilot features are extracted
def main():
    """Extract pilot XLS-R features for all Family B conditions."""

    # 1. Reproducible processing is configured.
    configure_reproducibility()

    # 2. The selected pilot recordings are loaded.
    with PILOT_MANIFEST.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 12:
        raise ValueError("Expected exactly 12 pilot recordings.")

    identifiers = [
        Path(row["path"]).stem
        for row in rows
    ]

    if len(set(identifiers)) != 12:
        raise ValueError("Duplicate pilot recordings detected.")

    # 3. The Family B conditions are identified.
    conditions = sorted(
        path for path in FAMILY_B_ROOT.iterdir()
        if path.is_dir()
    )

    if len(conditions) != 25:
        raise ValueError("Expected exactly 25 Family B conditions.")

    # 4. All required degraded recordings are verified.
    for condition in conditions:
        for identifier in identifiers:
            audio_path = condition / f"{identifier}.flac"

            if not audio_path.is_file():
                raise FileNotFoundError(audio_path)

    # 5. The pretrained XLS-R model is loaded once.
    print("Loading XLS-R model...", flush=True)
    extractor, model = load_xlsr()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    # 6. Each codec condition is processed in pilot order.
    for condition_index, condition in enumerate(
        conditions, start=1
    ):
        vectors = []

        for identifier in identifiers:
            audio_path = condition / f"{identifier}.flac"

            features = extract_batch(
                [audio_path],
                extractor,
                model,
            )

            if features.shape != (1, 2048):
                raise ValueError(
                    f"Invalid feature shape: {audio_path}"
                )

            vectors.append(features[0])

        # 7. The condition features are validated and saved.
        array = np.stack(vectors).astype(np.float16)

        if array.shape != (12, 2048):
            raise ValueError(
                f"Invalid array shape: {condition.name}"
            )

        if not np.isfinite(array).all():
            raise ValueError(
                f"Non-finite features: {condition.name}"
            )

        output_path = OUTPUT_ROOT / f"{condition.name}.npy"
        temporary_path = OUTPUT_ROOT / f"{condition.name}.tmp.npy"

        np.save(temporary_path, array)
        temporary_path.replace(output_path)

        print(
            f"[{condition_index:02d}/25] "
            f"{condition.name}: "
            f"12 recordings | "
            f"shape={array.shape} | "
            f"dtype={array.dtype} | PASSED",
            flush=True,
        )

    # 8. The completed pilot extraction is reported.
    saved_files = list(OUTPUT_ROOT.glob("*.npy"))

    if len(saved_files) != 25:
        raise ValueError("Expected exactly 25 output arrays.")

    print("Family B conditions processed:", len(conditions))
    print("Total recordings processed:", len(conditions) * 12)
    print("Feature arrays saved:", len(saved_files))
    print("Output directory:", OUTPUT_ROOT)
    print("Degraded pilot extraction: PASSED")


# 7. The Family B pilot extraction is executed
if __name__ == "__main__":
    main()