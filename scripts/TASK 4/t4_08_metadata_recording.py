import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

from t4_06_feature_storage import (
    EXPECTED_FEATURES,
    EXPECTED_RECORDINGS,
    FEATURE_DTYPE,
    feature_paths,
)
from t4_04_layer_selection import EXPECTED_HIDDEN_SIZE, SELECTED_LAYER
from t4_07_reproducible_processing import MANIFEST_PATH, SAMPLE_RATE, SEED
from t4_03_xlsr_inference import MODEL_ID, MODEL_REVISION


def calculate_sha256(path):
    """Calculate the SHA-256 checksum of a file."""

    # 1. The file content is hashed in chunks.
    checksum = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(chunk)

    return checksum.hexdigest()


def write_metadata(
    kind,
    condition_id=None,
    *,
    device="cpu",
    batch_size=1,
    feature_path=None,
    metadata_path=None,
):
    """Validate a saved feature array and record its extraction metadata."""

    # 1. The condition and output paths are established.
    default_feature, default_metadata = feature_paths(
        kind, condition_id
    )

    feature_file = Path(
        feature_path if feature_path is not None else default_feature
    )
    metadata_file = Path(
        metadata_path if metadata_path is not None else default_metadata
    )

    if batch_size < 1:
        raise ValueError("Batch size must be positive.")

    # 2. The saved feature array is inspected.
    if not feature_file.is_file():
        raise FileNotFoundError(feature_file)

    array = np.load(
        feature_file,
        mmap_mode="r",
        allow_pickle=False,
    )

    try:
        shape = list(array.shape)
        dtype = array.dtype.name
    finally:
        del array

    if shape != [EXPECTED_RECORDINGS, EXPECTED_FEATURES]:
        raise ValueError(f"Unexpected feature shape: {shape}")

    if dtype != np.dtype(FEATURE_DTYPE).name:
        raise ValueError(f"Unexpected feature dtype: {dtype}")

    # 3. The source manifest is identified and hashed.
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(MANIFEST_PATH)

    manifest_checksum = calculate_sha256(MANIFEST_PATH)

    # 4. The extraction configuration is recorded.
    metadata = {
        "condition_type": kind,
        "condition_id": (
            condition_id if kind == "family_b" else kind
        ),
        "feature_file": feature_file.as_posix(),
        "feature_shape": shape,
        "feature_dtype": dtype,
        "manifest_file": MANIFEST_PATH.as_posix(),
        "manifest_sha256": manifest_checksum,
        "row_order": "Task 1 manifest order",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "selected_hidden_state": SELECTED_LAYER,
        "hidden_size": EXPECTED_HIDDEN_SIZE,
        "pooling": "temporal_mean_and_population_std",
        "pooling_excludes_padding": True,
        "sample_rate_hz": SAMPLE_RATE,
        "configured_batch_size": batch_size,
        "device": device,
        "seed": SEED,
        "python_version": platform.python_version(),
        "numpy_version": version("numpy"),
        "torch_version": version("torch"),
        "transformers_version": version("transformers"),
        "extraction_completed_at_utc": datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds"),
    }

    # 5. The metadata JSON is written to disk.
    metadata_file.parent.mkdir(parents=True, exist_ok=True)

    temporary_file = metadata_file.with_name(
        metadata_file.name + ".tmp"
    )

    try:
        with temporary_file.open("w", encoding="utf-8") as file:
            json.dump(
                metadata,
                file,
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            )

        temporary_file.replace(metadata_file)
    finally:
        temporary_file.unlink(missing_ok=True)

    # 6. The recorded metadata is returned.
    return metadata