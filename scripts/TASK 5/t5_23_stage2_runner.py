# The complete Stage 2 mismatched evaluation is executed with isolated workers.

# 1. Required libraries are imported
import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time

from collections import deque
from concurrent.futures import (
    FIRST_COMPLETED,
    ThreadPoolExecutor,
    wait,
)
from datetime import datetime
from pathlib import Path

import numpy as np

from threadpoolctl import threadpool_limits

from t5_01_partition_loader import load_manifest

from t5_05_pca import select_pca_configuration

from t5_08_result_recorder import (
    ResultRecorder,
    evaluate_classifier,
)

from t5_20_stage2_schedule import (
    EVALUATION_SCHEDULE_FILE,
    MODEL_SCHEDULE_FILE,
    REPORT_FILE as SCHEDULE_REPORT_FILE,
    file_sha256,
    load_selected_configurations,
)

from t5_21_stage2_preprocessing import (
    STAGE2_CACHE_DIR,
    prepare_stage2_partition,
    transform_test_condition,
)

from t5_22_stage2_training import fit_stage2_clean_model


# 2. Project paths are defined
ROOT = Path(__file__).resolve().parents[2]

SCRIPT_FILE = Path(__file__).resolve()

STAGE2_DIR = ROOT / "outputs/TASK 5/results/stage2"

LOG_FILE = STAGE2_DIR / "stage2_supervisor.log"

LOCK_FILE = STAGE2_DIR / "stage2_supervisor.lock"

STAGE1_LOCK = (
    ROOT / "outputs/TASK 5/selection/stage1_supervisor.lock"
)


# 3. Frozen Stage 2 settings are defined
EXPECTED_MODELS = 400
EXPECTED_EVALUATIONS = 10800
CONDITIONS_PER_MODEL = 27

MODEL_PREFIX = "STAGE2_RESULT:"
PREPARE_PREFIX = "STAGE2_PREPARED:"

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

ACTIVE_PROCESSES = {}
PROCESS_LOCK = threading.Lock()


# 4. Command-line options are defined
def get_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--action",
        choices=("run", "worker-prepare", "worker-model"),
        default="run",
    )

    parser.add_argument("--partition", type=int)

    parser.add_argument("--model-id", type=str)

    parser.add_argument(
        "--workers",
        type=int,
        choices=range(1, 9),
        default=4,
    )

    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=7200,
    )

    parser.add_argument(
        "--max-new-models",
        type=int,
        default=None,
    )

    return parser.parse_args()


# 5. Progress is reported and logged
def report(message):

    line = (
        f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    )

    print(line, flush=True)

    STAGE2_DIR.mkdir(parents=True, exist_ok=True)

    with LOG_FILE.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


# 6. The frozen Stage 2 schedules are loaded and verified
def load_schedules():

    with SCHEDULE_REPORT_FILE.open("r", encoding="utf-8") as file:
        schedule_report = json.load(file)

    # 6.1 The schedules must match their recorded checksums
    if (
        schedule_report.get("status") != "PASSED"
        or schedule_report["model_schedule_sha256"]
        != file_sha256(MODEL_SCHEDULE_FILE)
        or schedule_report["evaluation_schedule_sha256"]
        != file_sha256(EVALUATION_SCHEDULE_FILE)
    ):
        raise RuntimeError(
            "Stage 2 schedules do not match the schedule report."
        )

    with MODEL_SCHEDULE_FILE.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        model_rows = list(csv.DictReader(file))

    with EVALUATION_SCHEDULE_FILE.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        evaluation_rows = list(csv.DictReader(file))

    models = {
        row["model_id"]: row
        for row in model_rows
    }

    evaluations = {}

    for row in evaluation_rows:
        evaluations.setdefault(row["model_id"], []).append(row)

    # 6.2 Schedule completeness is verified
    if (
        len(models) != EXPECTED_MODELS
        or len(evaluation_rows) != EXPECTED_EVALUATIONS
        or set(evaluations) != set(models)
        or any(
            len(rows) != CONDITIONS_PER_MODEL
            for rows in evaluations.values()
        )
    ):
        raise RuntimeError("Stage 2 schedules are incomplete.")

    return models, evaluations


# 7. One partition is prepared in an isolated worker
def run_prepare_worker(partition_id):

    prepare_stage2_partition(partition_id)

    print(
        PREPARE_PREFIX + json.dumps({"partition": partition_id}),
        flush=True,
    )


# 8. One model is fitted and evaluated in an isolated worker

# 8.1 Stored predictions are replayed to avoid repeated predictions
class PredictionReplay:

    def __init__(self, X_val, val_predictions, X_test, test_predictions):

        self.X_val = X_val
        self.val_predictions = val_predictions
        self.X_test = X_test
        self.test_predictions = test_predictions

    def predict(self, X):

        if X is self.X_val:
            return self.val_predictions

        if X is self.X_test:
            return self.test_predictions

        raise RuntimeError("Unexpected input for stored predictions.")


def run_model_worker(model_id):

    models, evaluations = load_schedules()

    model_row = models[model_id]

    classifier = model_row["classifier"]

    partition_id = int(model_row["partition"])

    configuration = load_selected_configurations()[classifier]

    pca_dim = configuration["pca_dim"]

    # 8.2 The schedule must match the selected configuration
    expected_pca = "" if pca_dim is None else str(pca_dim)

    if (
        model_row["pca_dim"] != expected_pca
        or json.loads(model_row["hyperparams_json"])
        != configuration["hyperparameters"]
    ):
        raise RuntimeError(
            f"Schedule and selected configuration differ: {model_id}"
        )

    # 8.3 Clean preprocessing and test labels are prepared
    prepared = prepare_stage2_partition(partition_id)

    _, labels = load_manifest()

    y_test = labels[prepared.test_idx]

    X_val = select_pca_configuration(
        prepared.X_val_scaled,
        prepared.X_val_pca256,
        pca_dim,
    )

    # 8.4 The selected classifier is fitted on clean training data
    fitted = fit_stage2_clean_model(
        prepared,
        classifier,
        configuration,
    )

    # 8.5 Clean validation predictions are computed once per model
    with threadpool_limits(limits=1):
        val_predictions = fitted.model.predict(X_val)

    rows = []
    matrices = []
    clean_predictions = None

    # 8.6 Each condition is predicted exactly once
    for evaluation in evaluations[model_id]:

        condition = evaluation["condition"]

        X_test_scaled, X_test_pca256 = transform_test_condition(
            prepared,
            condition,
        )

        X_test = select_pca_configuration(
            X_test_scaled,
            X_test_pca256,
            pca_dim,
        )

        with threadpool_limits(limits=1):
            predictions = fitted.model.predict(X_test)

        # 8.7 Identity predictions must equal clean predictions exactly
        if condition == "clean":
            clean_predictions = predictions.copy()

        elif condition == "identity":

            if (
                clean_predictions is None
                or not np.array_equal(predictions, clean_predictions)
            ):
                raise RuntimeError(
                    f"Identity predictions differ from clean: {model_id}"
                )

        # 8.8 Metrics are calculated from the stored predictions
        row, matrix = evaluate_classifier(
            model=PredictionReplay(
                X_val,
                val_predictions,
                X_test,
                predictions,
            ),
            X_val=X_val,
            y_val=prepared.y_val,
            X_test=X_test,
            y_test=y_test,
            classifier=classifier,
            partition=partition_id,
            condition=condition,
            family=evaluation["family"],
            severity=evaluation["severity"],
            pca_dim=pca_dim,
            hyperparams=configuration["hyperparameters"],
            fit_seconds=fitted.fit_seconds,
        )

        rows.append(row)
        matrices.append(matrix.tolist())

    # 8.9 Results are returned to the main process without writing files
    payload = {
        "model_id": model_id,
        "best_epoch": fitted.best_epoch,
        "epochs_trained": fitted.epochs_trained,
        "rows": rows,
        "matrices": matrices,
    }

    print(
        MODEL_PREFIX + json.dumps(payload, allow_nan=False),
        flush=True,
    )


# 9. A worker process tree is terminated
def terminate_process(process):

    if process.poll() is not None:
        return

    if os.name == "nt":

        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

    if process.poll() is None:
        process.kill()


# 10. All active workers are terminated
def terminate_all_workers():

    with PROCESS_LOCK:
        processes = list(ACTIVE_PROCESSES.values())

    for process in processes:
        terminate_process(process)


# 11. One worker is executed with timeout protection
def execute_worker(arguments, timeout_seconds, prefix):

    command = [sys.executable, "-u", str(SCRIPT_FILE), *arguments]

    environment = os.environ.copy()

    # 11.1 Numerical libraries are restricted to one thread
    for variable in THREAD_VARIABLES:
        environment[variable] = "1"

    start = time.monotonic()
    process = None

    try:

        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=(
                subprocess.CREATE_NEW_PROCESS_GROUP
                if os.name == "nt"
                else 0
            ),
            env=environment,
        )

        with PROCESS_LOCK:
            ACTIVE_PROCESSES[process.pid] = process

        try:
            output, _ = process.communicate(timeout=timeout_seconds)

        except subprocess.TimeoutExpired:

            terminate_process(process)

            return {
                "status": "TIMEOUT",
                "elapsed": time.monotonic() - start,
                "error": f"Exceeded {timeout_seconds} seconds.",
            }

        if process.returncode != 0:

            return {
                "status": "ERROR",
                "elapsed": time.monotonic() - start,
                "error": output[-2000:],
            }

        # 11.2 Exactly one result line is required
        results = [
            line[len(prefix):]
            for line in output.splitlines()
            if line.startswith(prefix)
        ]

        if len(results) != 1:

            return {
                "status": "ERROR",
                "elapsed": time.monotonic() - start,
                "error": "Worker did not return exactly one result.",
            }

        return {
            "status": "SUCCESS",
            "elapsed": time.monotonic() - start,
            "payload": json.loads(results[0]),
        }

    except Exception as error:

        if process is not None:
            terminate_process(process)

        return {
            "status": "ERROR",
            "elapsed": time.monotonic() - start,
            "error": repr(error),
        }

    finally:

        if process is not None:

            with PROCESS_LOCK:
                ACTIVE_PROCESSES.pop(process.pid, None)


# 12. Tasks are executed with bounded parallelism
def run_parallel(tasks, workers, timeout_seconds, prefix, on_success):

    queue = deque(tasks)
    running = {}
    failures = []
    last_heartbeat = time.monotonic()

    with ThreadPoolExecutor(max_workers=workers) as executor:

        try:

            while queue or running:

                # 12.1 Free worker slots are filled
                while queue and len(running) < workers:

                    label, arguments = queue.popleft()

                    report(f"START {label}")

                    future = executor.submit(
                        execute_worker,
                        arguments,
                        timeout_seconds,
                        prefix,
                    )

                    running[future] = label

                completed, _ = wait(
                    running,
                    timeout=20,
                    return_when=FIRST_COMPLETED,
                )

                # 12.2 Long computations are reported periodically
                if not completed:

                    if time.monotonic() - last_heartbeat >= 60:

                        report(
                            f"HEARTBEAT: {len(running)} active, "
                            f"{len(queue)} queued."
                        )

                        last_heartbeat = time.monotonic()

                    continue

                # 12.3 Completed workers are processed by the main process
                for future in completed:

                    label = running.pop(future)

                    outcome = future.result()

                    if outcome["status"] != "SUCCESS":

                        failures.append(label)

                        report(
                            f"{outcome['status']} {label} "
                            f"| {outcome['elapsed']:.1f}s "
                            f"| {outcome['error']}"
                        )

                        continue

                    on_success(label, outcome)

        except BaseException:

            terminate_all_workers()
            raise

    return failures


# 13. Models with missing evaluations are identified
def get_pending_models(models, evaluations, recorder):

    pending = []

    for model_id, model_row in models.items():

        keys = {
            (
                model_row["classifier"],
                int(model_row["partition"]),
                row["condition"],
            )
            for row in evaluations[model_id]
        }

        if not keys.issubset(recorder.recorded_keys):
            pending.append(model_id)

    return pending


# 14. The complete Stage 2 evaluation is supervised
def run_supervisor(arguments):

    if STAGE1_LOCK.exists():
        raise RuntimeError(
            "The Stage 1 supervisor is still active."
        )

    STAGE2_DIR.mkdir(parents=True, exist_ok=True)

    # 14.1 A single-supervisor lock is acquired
    try:
        descriptor = os.open(
            LOCK_FILE,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
        )

    except FileExistsError:
        raise RuntimeError(
            "Another Stage 2 supervisor lock exists."
        )

    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        file.write(str(os.getpid()))

    try:

        models, evaluations = load_schedules()

        recorder = ResultRecorder(STAGE2_DIR)

        report("STAGE 2 EXECUTION STARTED")

        report(
            f"Workers={arguments.workers}, "
            f"timeout={arguments.timeout_seconds}s"
        )

        report(
            f"Existing evaluations: "
            f"{len(recorder.recorded_keys)}/{EXPECTED_EVALUATIONS}"
        )

        pending = get_pending_models(models, evaluations, recorder)

        if arguments.max_new_models is not None:
            pending = pending[:arguments.max_new_models]

        report(f"Models selected: {len(pending)}")

        # 14.2 Phase A: missing partition preprocessing is prepared
        partitions = sorted({
            int(models[model_id]["partition"])
            for model_id in pending
            if not (
                STAGE2_CACHE_DIR
                / f"p{int(models[model_id]['partition']):03d}.joblib"
            ).is_file()
        })

        report(f"Partitions to prepare: {len(partitions)}")

        def on_prepared(label, outcome):
            report(f"PREPARED {label} | {outcome['elapsed']:.1f}s")

        prepare_failures = run_parallel(
            [
                (
                    f"p{partition_id:03d}",
                    [
                        "--action", "worker-prepare",
                        "--partition", str(partition_id),
                    ],
                )
                for partition_id in partitions
            ],
            arguments.workers,
            arguments.timeout_seconds,
            PREPARE_PREFIX,
            on_prepared,
        )

        if prepare_failures:
            raise RuntimeError(
                f"Preprocessing failed: {prepare_failures}"
            )

        # 14.3 Phase B: models are fitted and evaluated
        def on_model(label, outcome):

            payload = outcome["payload"]

            rows = payload["rows"]
            matrices = payload["matrices"]

            expected_conditions = [
                row["condition"]
                for row in evaluations[label]
            ]

            if (
                payload["model_id"] != label
                or [row["condition"] for row in rows]
                != expected_conditions
                or len(matrices) != len(rows)
            ):
                raise RuntimeError(
                    f"Incomplete worker result: {label}"
                )

            # 14.4 Only missing evaluations are recorded
            saved = 0

            for row, matrix in zip(rows, matrices):

                key = (
                    row["classifier"],
                    int(row["partition"]),
                    row["condition"],
                )

                if key in recorder.recorded_keys:
                    continue

                recorder.append(
                    row,
                    np.asarray(matrix, dtype=np.int32),
                )

                saved += 1

            report(
                f"SAVED {label} | +{saved} "
                f"| {len(recorder.recorded_keys)}/{EXPECTED_EVALUATIONS} "
                f"| clean F1={rows[0]['test_macro_f1']:.4f} "
                f"| {outcome['elapsed']:.1f}s"
            )

        model_failures = run_parallel(
            [
                (
                    model_id,
                    [
                        "--action", "worker-model",
                        "--model-id", model_id,
                    ],
                )
                for model_id in pending
            ],
            arguments.workers,
            arguments.timeout_seconds,
            MODEL_PREFIX,
            on_model,
        )

        # 14.5 The final progress is reported
        recovered = ResultRecorder(STAGE2_DIR)

        total = len(recovered.recorded_keys)

        report(
            f"STAGE 2 SUMMARY: {total}/{EXPECTED_EVALUATIONS} "
            f"evaluations | failed models: {len(model_failures)}"
        )

        if total == EXPECTED_EVALUATIONS and not model_failures:
            report("TASK 5.6.9: PASSED - all 10800 evaluations recorded.")

        else:
            report("STAGE 2 CHECKPOINT - rerun to complete missing models.")

            if model_failures:
                raise SystemExit(1)

    finally:

        terminate_all_workers()

        if LOCK_FILE.exists():
            LOCK_FILE.unlink()


# 15. The requested operation is executed
def main():

    arguments = get_arguments()

    if arguments.action == "worker-prepare":
        run_prepare_worker(arguments.partition)

    elif arguments.action == "worker-model":
        run_model_worker(arguments.model_id)

    else:
        run_supervisor(arguments)


if __name__ == "__main__":
    main()