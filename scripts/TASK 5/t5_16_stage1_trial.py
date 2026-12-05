
# One frozen Stage 1 trial is executed in an isolated process.

# 1. Required libraries are imported
import argparse
import json

from pathlib import Path

import joblib
import numpy as np

from threadpoolctl import threadpool_limits

from t5_08_result_recorder import EMOTIONS

from t5_11_stage1_recorder import load_search_plan

from t5_12_stage1_preprocessing import CACHE_DIR

from t5_13_stage1_training_worker import fit_stage1_trial


# 2. Frozen feature settings are defined
FEATURE_DIMENSIONS = 2048
PCA_DIMENSIONS = 256


# 3. Command-line arguments are defined
def get_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trial-index",
        type=int,
        required=True,
    )

    return parser.parse_args()


# 4. A function for loading frozen partition features is defined
def load_trial_features(partition_id):

    cache_file = (
        CACHE_DIR / f"p{partition_id:03d}.joblib"
    )

    cache = joblib.load(
        cache_file,
        mmap_mode="r",
    )

    n_train = len(cache["y_train"])
    n_val = len(cache["y_val"])

    valid = (
        cache["version"] == 1
        and cache["partition"] == partition_id
        and cache["seed"] == 1000 + partition_id
        and cache["X_train_scaled"].shape
        == (n_train, FEATURE_DIMENSIONS)
        and cache["X_val_scaled"].shape
        == (n_val, FEATURE_DIMENSIONS)
        and cache["X_train_pca256"].shape
        == (n_train, PCA_DIMENSIONS)
        and cache["X_val_pca256"].shape
        == (n_val, PCA_DIMENSIONS)
        and set(cache["y_train"].tolist()) == set(EMOTIONS)
        and set(cache["y_val"].tolist()) == set(EMOTIONS)
    )

    if not valid:
        raise RuntimeError(
            f"Invalid frozen preprocessing cache: p{partition_id:03d}"
        )

    return {
        "X_train_scaled": cache["X_train_scaled"],
        "X_val_scaled": cache["X_val_scaled"],
        "X_train_pca256": cache["X_train_pca256"],
        "X_val_pca256": cache["X_val_pca256"],
        "y_train": cache["y_train"],
        "y_val": cache["y_val"],
    }


# 5. A single planned trial is trained and evaluated
def run_trial():

    arguments = get_arguments()

    plan_rows, _ = load_search_plan()

    index = arguments.trial_index

    if not 0 <= index < len(plan_rows):
        raise ValueError(
            "Trial index is outside the frozen search plan."
        )

    planned_row = plan_rows[index]

    partition_id = int(
        planned_row["partition"]
    )

    data = load_trial_features(
        partition_id
    )

    # 6. The existing verified classifier worker is reused
    with threadpool_limits(limits=1):

        result = fit_stage1_trial(
            planned_row,
            data,
        )

    # 7. The result is returned without writing experiment files
    payload = {
        "trial_index": index,
        "row": result,
    }

    print(
        "STAGE1_RESULT:"
        + json.dumps(
            payload,
            allow_nan=False,
            separators=(",", ":"),
        ),
        flush=True,
    )


# 8. The isolated trial worker is executed
if __name__ == "__main__":
    run_trial()
