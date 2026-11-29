import argparse
import hashlib
import json
import os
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
MANIFEST_PATH = PROJECT_ROOT / "outputs/TASK 1/manifest.csv"

OUTPUT_ROOT = PROJECT_ROOT / "data/features/xlsr_300m"
FEATURE_PATH = OUTPUT_ROOT / "identity.npy"
PARTIAL_PATH = OUTPUT_ROOT / "identity.partial.npy"
PROGRESS_PATH = OUTPUT_ROOT / "identity.progress.json"

EXPECTED_SHAPE = (7442, 2048)


def manifest_hash():
    """Calculate the original manifest fingerprint."""
    return hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()


def save_progress(completed, fingerprint):
    """Save the completed recording count atomically."""

    # 1. The extraction checkpoint is prepared.
    state = {
        "completed": completed,
        "manifest_sha256": fingerprint,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
    }

    # 2. The checkpoint is written without replacing valid state early.
    temporary = PROGRESS_PATH.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(state, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, PROGRESS_PATH)


def main():
    """Extract identity XLS-R features with resumable checkpoints."""

    # 1. The number of new recordings is received.
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-new",
        type=int,
        required=True,
    )
    args = parser.parse_args()

    if args.max_new < 1:
        raise ValueError("--max-new must be positive.")

    # 2. Deterministic processing and manifest order are configured.
    configure_reproducibility()
    paths = ordered_audio_paths("identity")

    if len(paths) != EXPECTED_SHAPE[0]:
        raise ValueError("Unexpected identity recording count.")

    fingerprint = manifest_hash()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    # 3. Existing completed extraction is protected.
    if FEATURE_PATH.exists():
        raise FileExistsError(
            f"Final identity feature file already exists: {FEATURE_PATH}"
        )

    # 4. An existing checkpoint is resumed when available.
    if PARTIAL_PATH.exists() != PROGRESS_PATH.exists():
        raise RuntimeError("Incomplete checkpoint file pair.")

    if PROGRESS_PATH.exists():
        state = json.loads(
            PROGRESS_PATH.read_text(encoding="utf-8")
        )

        if (
            state.get("manifest_sha256") != fingerprint
            or state.get("model_id") != MODEL_ID
            or state.get("model_revision") != MODEL_REVISION
        ):
            raise ValueError("Checkpoint configuration mismatch.")

        completed = state["completed"]

        array = np.load(
            PARTIAL_PATH,
            mmap_mode="r+",
            allow_pickle=False,
        )

        if (
            array.shape != EXPECTED_SHAPE
            or array.dtype != np.float16
            or not isinstance(completed, int)
            or not 0 <= completed < EXPECTED_SHAPE[0]
        ):
            raise ValueError("Invalid extraction checkpoint.")

        print("Resuming from recording:", completed, flush=True)

    else:
        # 5. A new disk-backed feature array is initialized.
        completed = 0
        array = np.lib.format.open_memmap(
            PARTIAL_PATH,
            mode="w+",
            dtype=np.float16,
            shape=EXPECTED_SHAPE,
        )
        array.flush()
        save_progress(completed, fingerprint)

    stop = min(len(paths), completed + args.max_new)

    # 6. The XLS-R model is loaded once per execution.
    print("Loading XLS-R model...", flush=True)
    extractor, model = load_xlsr()

    # 7. The requested identity recordings are processed.
    for index in range(completed, stop):
        features = extract_batch(
            [paths[index]],
            extractor,
            model,
        )

        if features.shape != (1, 2048):
            raise ValueError(f"Invalid feature shape at {index}.")

        vector = features[0].astype(np.float16)

        if not np.isfinite(vector).all():
            raise ValueError(f"Non-finite features at {index}.")

        array[index] = vector

        # 8. Completed rows are checkpointed periodically.
        processed = index + 1

        if processed % 10 == 0 or processed == stop:
            array.flush()
            save_progress(processed, fingerprint)
            print(
                f"Identity recordings checkpointed: "
                f"{processed}/{len(paths)}",
                flush=True,
            )

    # 9. The final file is published only after full completion.
    if stop == len(paths):
        if not np.isfinite(array).all():
            raise ValueError("Invalid full identity feature array.")

        array.flush()
        del array

        os.replace(PARTIAL_PATH, FEATURE_PATH)
        PROGRESS_PATH.unlink()

        print("Final shape:", EXPECTED_SHAPE)
        print("Output:", FEATURE_PATH)
        print("Full identity extraction: PASSED")

    else:
        print("Checkpoint saved:", PROGRESS_PATH)
        print("Partial features:", PARTIAL_PATH)
        print(f"Progress: {stop}/{len(paths)}")
        print("Checkpoint test: PASSED")


if __name__ == "__main__":
    main()
