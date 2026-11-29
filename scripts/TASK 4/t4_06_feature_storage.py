from pathlib import Path

import numpy as np


FEATURE_ROOT = Path("data/features/xlsr_300m")
METADATA_ROOT = Path("outputs/TASK 4/metadata/xlsr_300m")

EXPECTED_RECORDINGS = 7442
EXPECTED_FEATURES = 2048
FEATURE_DTYPE = np.float16


def feature_paths(kind: str, condition_id: str | None = None):
    """Return the feature and metadata paths for one condition."""

    # 1. The requested condition type is validated.
    if kind in {"clean", "identity"}:
        if condition_id is not None:
            raise ValueError("Control conditions cannot have an ID.")

        relative_path = Path(kind)

    elif kind == "family_b":
        if not condition_id:
            raise ValueError("A Family B condition ID is required.")

        if (
            condition_id in {".", ".."}
            or "/" in condition_id
            or "\\" in condition_id
        ):
            raise ValueError("Invalid Family B condition ID.")

        relative_path = Path("family_b") / condition_id

    else:
        raise ValueError(f"Unknown condition type: {kind}")

    # 2. The corresponding output paths are constructed.
    feature_path = (
        FEATURE_ROOT / relative_path
    ).with_suffix(".npy")

    metadata_path = (
        METADATA_ROOT / relative_path
    ).with_suffix(".json")

    # 3. Both paths are returned without creating files.
    return feature_path, metadata_path