import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from t4_09_family_b_processing import (
    DEVICE,
    BATCH_SIZE,
    get_condition_ids,
    iter_condition_batches,
)
from t4_06_feature_storage import (
    EXPECTED_FEATURES,
    EXPECTED_RECORDINGS,
    feature_paths,
)
from t4_07_reproducible_processing import (
    MANIFEST_PATH,
    configure_reproducibility,
    extract_batch,
)
from t4_03_xlsr_inference import (
    MODEL_ID,
    MODEL_REVISION,
    load_xlsr,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SHAPE = (EXPECTED_RECORDINGS, EXPECTED_FEATURES)


def manifest_hash():
    """Calculate the original manifest fingerprint."""
    return hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()


def save_progress(path, completed, fingerprint, condition_id):
    """Save the condition checkpoint atomically."""

    # 1. The extraction checkpoint is prepared.
    state = {
        "condition_id": condition_id,
        "completed": completed,
        "manifest_sha256": fingerprint,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "batch_size": BATCH_SIZE,
    }

    # 2. The checkpoint is written atomically.
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(state, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main():
    """Extract resumable XLS-R features for one Family B condition."""

    # 1. The requested codec and recording limit are received.
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--condition",
        required=True,
        choices=get_condition_ids(),
    )
    parser.add_argument(
        "--max-new",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    if args.max_new < 1:
        raise ValueError("--max-new must be positive.")

    if Path.cwd().resolve() != PROJECT_ROOT:
        raise RuntimeError("Run from the project root.")

    # 2. Deterministic processing is configured.
    configure_reproducibility()

    feature_path, _ = feature_paths(
        "family_b",
        args.condition,
    )

    partial_path = feature_path.with_name(
        feature_path.stem + ".partial.npy"
    )
    progress_path = feature_path.with_suffix(".progress.json")

    feature_path.parent.mkdir(parents=True, exist_ok=True)

    fingerprint = manifest_hash()

    # 3. Existing completed features are protected.
    if feature_path.exists():
        raise FileExistsError(
            f"Completed feature file already exists: {feature_path}"
        )

    if partial_path.exists() != progress_path.exists():
        raise RuntimeError("Incomplete checkpoint file pair.")

    # 4. Existing checkpoints are validated and resumed.
    if progress_path.exists():
        state = json.loads(
            progress_path.read_text(encoding="utf-8")
        )

        if (
            state.get("condition_id") != args.condition
            or state.get("manifest_sha256") != fingerprint
            or state.get("model_id") != MODEL_ID
            or state.get("model_revision") != MODEL_REVISION
            or state.get("batch_size") != BATCH_SIZE
        ):
            raise ValueError("Checkpoint configuration mismatch.")

        completed = state.get("completed")

        array = np.load(
            partial_path,
            mmap_mode="r+",
            allow_pickle=False,
        )

        if (
            array.shape != EXPECTED_SHAPE
            or array.dtype != np.float16
            or type(completed) is not int
            or not 0 <= completed <= EXPECTED_RECORDINGS
        ):
            raise ValueError("Invalid extraction checkpoint.")

        print("Resuming from recording:", completed, flush=True)

    else:
        # 5. A new disk-backed feature array is initialized.
        completed = 0

        array = np.lib.format.open_memmap(
            partial_path,
            mode="w+",
            dtype=np.float16,
            shape=EXPECTED_SHAPE,
        )

        array.flush()

        save_progress(
            progress_path,
            completed,
            fingerprint,
            args.condition,
        )

    stop = min(EXPECTED_RECORDINGS, completed + args.max_new)

    # 6. The XLS-R model is loaded only when inference is required.
    if completed < stop:
        print("Loading XLS-R model...", flush=True)
        extractor, model = load_xlsr()

        # 7. Audio batches are extracted in manifest order.
        for index, audio_paths in iter_condition_batches(
            args.condition,
            start=completed,
        ):
            if index >= stop:
                break

            features = extract_batch(
                audio_paths,
                extractor,
                model,
            )

            expected_batch_shape = (
                len(audio_paths),
                EXPECTED_FEATURES,
            )

            if features.shape != expected_batch_shape:
                raise ValueError(
                    f"Invalid feature shape at recording {index}."
                )

            vectors = features.astype(np.float16)

            if not np.isfinite(vectors).all():
                raise ValueError(
                    f"Non-finite features at recording {index}."
                )

            processed = index + len(audio_paths)

            array[index:processed] = vectors

            # 8. Completed recordings are checkpointed.
            if processed % 10 == 0 or processed == stop:
                array.flush()

                save_progress(
                    progress_path,
                    processed,
                    fingerprint,
                    args.condition,
                )

                print(
                    f"{args.condition} checkpointed: "
                    f"{processed}/{EXPECTED_RECORDINGS}",
                    flush=True,
                )

    # 9. The final array is saved after full completion.
    if stop == EXPECTED_RECORDINGS:
        if not np.isfinite(array).all():
            raise ValueError("Invalid full feature array.")

        array.flush()
        del array

        os.replace(partial_path, feature_path)
        progress_path.unlink()

        print("Condition:", args.condition)
        print("Final shape:", EXPECTED_SHAPE)
        print("Output:", feature_path)
        print("Family B condition extraction: PASSED")

    else:
        print("Condition:", args.condition)
        print("Checkpoint saved:", progress_path)
        print("Partial features:", partial_path)
        print(f"Progress: {stop}/{EXPECTED_RECORDINGS}")
        print("Checkpoint test: PASSED")


if __name__ == "__main__":
    main()
