import hashlib
import json
from pathlib import Path

import numpy as np

from t4_07_reproducible_processing import (
    configure_reproducibility,
    extract_batch,
    ordered_audio_paths,
)
from t4_03_xlsr_inference import (
    MODEL_ID,
    MODEL_REVISION,
    load_xlsr,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_ROOT = PROJECT_ROOT / "data/features/xlsr_300m"
PARTIAL_PATH = FEATURE_ROOT / "clean.partial.npy"
PROGRESS_PATH = FEATURE_ROOT / "clean.progress.json"
MANIFEST_PATH = PROJECT_ROOT / "outputs/TASK 1/manifest.csv"

EXPECTED_SHAPE = (7442, 2048)


def main():
    """Verify the integrity of saved clean extraction checkpoints."""

    # 1. Reproducible processing is configured.
    configure_reproducibility()

    # 2. The saved checkpoint is loaded.
    state = json.loads(
        PROGRESS_PATH.read_text(encoding="utf-8")
    )

    completed = state["completed"]

    if completed != 24:
        raise ValueError(
            f"Expected 24 completed recordings, found {completed}."
        )

    # 3. The original manifest fingerprint is validated.
    fingerprint = hashlib.sha256(
        MANIFEST_PATH.read_bytes()
    ).hexdigest()

    if state.get("manifest_sha256") != fingerprint:
        raise ValueError("Manifest fingerprint mismatch.")

    if (
        state.get("model_id") != MODEL_ID
        or state.get("model_revision") != MODEL_REVISION
    ):
        raise ValueError("Model configuration mismatch.")

    # 4. The checkpointed feature array is loaded without changes.
    array = np.load(
        PARTIAL_PATH,
        mmap_mode="r",
        allow_pickle=False,
    )

    if array.shape != EXPECTED_SHAPE:
        raise ValueError("Invalid checkpoint array shape.")

    if array.dtype != np.float16:
        raise ValueError("Invalid checkpoint data type.")

    saved = array[:completed]

    if not np.isfinite(saved).all():
        raise ValueError("Non-finite checkpoint values detected.")

    if np.any(np.all(saved == 0, axis=1)):
        raise ValueError("An extracted feature vector is all zeros.")

    print("Checkpoint metadata: PASSED")
    print("Checkpoint dimensions: PASSED")
    print("Checkpoint numerical values: PASSED")

    # 5. Selected saved recordings are independently extracted.
    paths = ordered_audio_paths("clean")

    print("Loading XLS-R model...", flush=True)
    extractor, model = load_xlsr()

    test_indices = (0, 11, 12, 23)

    for index in test_indices:
        recalculated = extract_batch(
            [paths[index]],
            extractor,
            model,
        )[0].astype(np.float16)

        original = np.asarray(array[index])

        if not np.array_equal(original, recalculated):
            maximum_difference = float(
                np.max(
                    np.abs(
                        original.astype(np.float32)
                        - recalculated.astype(np.float32)
                    )
                )
            )
            raise ValueError(
                f"Feature mismatch at recording {index + 1}: "
                f"maximum difference={maximum_difference}"
            )

        print(
            f"Recording {index + 1:02d}: "
            "Saved and recalculated features match | PASSED",
            flush=True,
        )

    # 6. The checkpoint verification results are reported.
    print("Checkpoint recordings verified:", completed)
    print("Feature array shape:", array.shape)
    print("Feature dtype:", array.dtype)
    print("Recalculated recordings matched:", len(test_indices))
    print("Clean checkpoint integrity: PASSED")


if __name__ == "__main__":
    main()
