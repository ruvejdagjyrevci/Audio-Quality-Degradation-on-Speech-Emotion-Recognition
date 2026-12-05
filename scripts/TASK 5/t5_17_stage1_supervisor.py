
# All Stage 1 classifiers are scheduled with isolated workers and safe recovery.

# 1. Required libraries are imported
import argparse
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

import joblib

from t5_02_feature_loader import get_feature_path

from t5_11_stage1_recorder import (
    PLAN_FILE,
    RESULTS_FILE,
    Stage1Recorder,
    get_trial_key,
    load_search_plan,
    normalize_result,
)

from t5_12_stage1_preprocessing import (
    CACHE_DIR,
    MANIFEST_FILE,
    file_checksum,
    get_source_hashes,
)


# 2. Project paths are defined
ROOT = Path(__file__).resolve().parents[2]

SCRIPT_DIR = Path(__file__).resolve().parent

TRIAL_SCRIPT = SCRIPT_DIR / "t5_16_stage1_trial.py"

SELECTION_DIR = ROOT / "outputs/TASK 5/selection"

LOG_FILE = SELECTION_DIR / "stage1_supervisor.log"

LOCK_FILE = SELECTION_DIR / "stage1_supervisor.lock"

UNRESOLVED_FILE = SELECTION_DIR / "stage1_unresolved.json"


# 3. Experiment settings and classifier order are defined
CLASSIFIER_ORDER = (
    "k-NN",
    "MLP",
    "Random Forest",
    "SVM",
)

CLASSIFIER_COUNTS = {
    "SVM": 480,
    "k-NN": 720,
    "Random Forest": 720,
    "MLP": 540,
}

ACTIVITY_NUMBERS = {
    "SVM": "5.5.3",
    "k-NN": "5.5.4",
    "Random Forest": "5.5.5",
    "MLP": "5.5.6",
}

PARTITIONS = tuple(range(5))

EXPECTED_TRIALS = 2460

PCA_ORDER = {
    "16": 0,
    "32": 1,
    "64": 2,
    "128": 3,
    "256": 4,
    "": 5,
}

ACTIVE_PROCESSES = {}
PROCESS_LOCK = threading.Lock()


# 4. Command-line options are defined
def get_arguments():

    parser = argparse.ArgumentParser(
        description="Execute Stage 1 with timeout protection and recovery."
    )

    parser.add_argument(
    "--workers",
    type=int,
    choices=(1, 2, 3, 4, 5, 6, 7, 8),
    default=2,
)

    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=180,
    )

    parser.add_argument(
        "--retry-timeout-seconds",
        type=int,
        default=900,
    )

    parser.add_argument(
        "--max-new-trials",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if args.timeout_seconds < 1:
        parser.error(
            "The primary timeout must be positive."
        )

    if args.retry_timeout_seconds < args.timeout_seconds:
        parser.error(
            "The retry timeout must not be smaller."
        )

    if (
        args.max_new_trials is not None
        and args.max_new_trials < 1
    ):
        parser.error(
            "The new-trial limit must be positive."
        )

    return args


# 5. A function for reporting and logging progress is defined
def report(message):

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    line = f"[{timestamp}] {message}"

    print(
        line,
        flush=True,
    )

    with LOG_FILE.open(
        "a",
        encoding="utf-8",
    ) as file:

        file.write(
            line + "\n"
        )


# 6. A function for terminating a worker process tree is defined
def terminate_process(process):

    if process.poll() is not None:
        return

    if os.name == "nt":

        subprocess.run(
            [
                "taskkill",
                "/PID",
                str(process.pid),
                "/T",
                "/F",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

    else:

        import signal

        try:
            os.killpg(
                process.pid,
                signal.SIGKILL,
            )

        except ProcessLookupError:
            pass

    if process.poll() is None:
        process.kill()


# 7. A function for stopping all active workers is defined
def terminate_all_workers():

    with PROCESS_LOCK:

        processes = list(
            ACTIVE_PROCESSES.values()
        )

    for process in processes:

        terminate_process(
            process
        )


# 8. A single trial is executed with timeout protection
def execute_isolated_trial(index, timeout_seconds):

    command = [
        sys.executable,
        "-u",
        str(TRIAL_SCRIPT),
        "--trial-index",
        str(index),
    ]

    environment = os.environ.copy()

    # Numerical libraries are restricted to one thread.
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):

        environment[variable] = "1"

    start = time.monotonic()
    process = None

    try:

        creation_flags = (
            subprocess.CREATE_NEW_PROCESS_GROUP
            if os.name == "nt"
            else 0
        )

        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
            start_new_session=(os.name != "nt"),
            env=environment,
        )

        with PROCESS_LOCK:
            ACTIVE_PROCESSES[process.pid] = process

        try:

            output, _ = process.communicate(
                timeout=timeout_seconds
            )

        except subprocess.TimeoutExpired:

            terminate_process(
                process
            )

            try:
                process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                terminate_process(process)

            return {
                "index": index,
                "status": "TIMEOUT",
                "elapsed": time.monotonic() - start,
                "error": (
                    f"Exceeded {timeout_seconds} seconds."
                ),
            }

        if process.returncode != 0:

            return {
                "index": index,
                "status": "ERROR",
                "elapsed": time.monotonic() - start,
                "error": output[-2000:],
            }

        result_lines = [
            line[len("STAGE1_RESULT:"):]
            for line in output.splitlines()
            if line.startswith("STAGE1_RESULT:")
        ]

        if len(result_lines) != 1:
            raise RuntimeError(
                "Worker did not return exactly one result."
            )

        payload = json.loads(
            result_lines[0]
        )

        if payload["trial_index"] != index:
            raise RuntimeError(
                "Worker returned an incorrect trial index."
            )

        return {
            "index": index,
            "status": "SUCCESS",
            "elapsed": time.monotonic() - start,
            "row": payload["row"],
        }

    except Exception as error:

        if process is not None:
            terminate_process(process)

        return {
            "index": index,
            "status": "ERROR",
            "elapsed": time.monotonic() - start,
            "error": repr(error),
        }

    finally:

        if process is not None:

            with PROCESS_LOCK:
                ACTIVE_PROCESSES.pop(
                    process.pid,
                    None,
                )


# 9. Frozen preprocessing caches are verified before training
def verify_preprocessing_caches():

    common_hashes = {
        "manifest": file_checksum(
            MANIFEST_FILE
        ),
        "clean_features": file_checksum(
            get_feature_path("clean")
        ),
        "search_plan": file_checksum(
            PLAN_FILE
        ),
    }

    if any(value is None for value in common_hashes.values()):
        raise FileNotFoundError(
            "A frozen Stage 1 source file is missing."
        )

    for partition_id in PARTITIONS:

        cache_file = (
            CACHE_DIR / f"p{partition_id:03d}.joblib"
        )

        cache = joblib.load(
            cache_file,
            mmap_mode="r",
        )

        expected_hashes = get_source_hashes(
            partition_id,
            common_hashes,
        )

        if not (
            cache["version"] == 1
            and cache["partition"] == partition_id
            and cache["seed"] == 1000 + partition_id
            and cache["source_hashes"] == expected_hashes
        ):

            raise RuntimeError(
                f"Invalid frozen cache p{partition_id:03d}."
            )

        del cache

    return True


# 10. Trial scheduling prioritizes lower-dimensional configurations
def scheduling_key(index, plan_rows):

    row = plan_rows[index]

    parameters = json.loads(
        row["hyperparams_json"]
    )

    kernel = parameters.get(
        "kernel",
        "",
    )

    kernel_priority = (
        0 if kernel == "linear"
        else 1
    )

    c_value = float(
        parameters.get("C", 0)
    )

    return (
        PCA_ORDER[row["pca_dim"]],
        kernel_priority,
        c_value,
        int(row["partition"]),
        row["hyperparams_json"],
    )


# 11. Planned trials are selected without repeating saved work
def select_pending_indices(
    classifier,
    plan_rows,
    recorder,
):

    indices = [
        index
        for index, row in enumerate(plan_rows)
        if row["classifier"] == classifier
        and not recorder.is_completed(row)
    ]

    indices.sort(
        key=lambda index: scheduling_key(
            index,
            plan_rows,
        )
    )

    return indices


# 12. A helper function describes a planned trial
def describe_trial(index, plan_rows):

    row = plan_rows[index]

    parameters = json.loads(
        row["hyperparams_json"]
    )

    return (
        f"{row['classifier']} "
        f"p{int(row['partition']):03d} "
        f"PCA={row['pca_dim'] or 'None'} "
        f"params={json.dumps(parameters, sort_keys=True)}"
    )


# 13. A group of trials is executed using bounded parallelism
def execute_group(
    indices,
    timeout_seconds,
    workers,
    executor,
    recorder,
    plan_rows,
):

    queue = deque(
        indices
    )

    running = {}

    failures = []

    last_heartbeat = time.monotonic()

    while queue or running:

        # 14. Available worker slots are filled
        while queue and len(running) < workers:

            index = queue.popleft()

            report(
                "START "
                + describe_trial(index, plan_rows)
            )

            future = executor.submit(
                execute_isolated_trial,
                index,
                timeout_seconds,
            )

            running[future] = index

        if not running:
            break

        completed, _ = wait(
            running,
            timeout=20,
            return_when=FIRST_COMPLETED,
        )

        # 15. Active trials are reported during long computations
        if not completed:

            if time.monotonic() - last_heartbeat >= 60:

                report(
                    f"HEARTBEAT: {len(running)} active, "
                    f"{len(queue)} queued, "
                    f"{len(recorder.records)}/2460 saved."
                )

                last_heartbeat = time.monotonic()

            continue

        # 16. The main process receives and verifies each result
        for future in completed:

            index = running.pop(
                future
            )

            outcome = future.result()

            if outcome["status"] != "SUCCESS":

                failures.append(
                    index
                )

                report(
                    f"{outcome['status']} "
                    f"{describe_trial(index, plan_rows)} "
                    f"| {outcome['elapsed']:.1f}s "
                    f"| {outcome['error']}"
                )

                continue

            row = outcome["row"]

            expected_key = get_trial_key(
                plan_rows[index]
            )

            actual_key = get_trial_key(
                row
            )

            if actual_key != expected_key:
                raise RuntimeError(
                    "Worker result does not match the frozen trial."
                )

            normalized = normalize_result(
                row,
                recorder.planned_keys,
            )

            recorder.append(
                normalized
            )

            report(
                f"SAVED {len(recorder.records)}/2460 "
                f"| {row['classifier']} "
                f"| p{int(row['partition']):03d} "
                f"| PCA={row['pca_dim'] or 'None'} "
                f"| F1={float(row['val_macro_f1']):.4f} "
                f"| {outcome['elapsed']:.1f}s"
            )

    return failures


# 17. A function for checking saved classifier results is defined
def count_results(recorder):

    return {
        classifier: sum(
            key[0] == classifier
            for key in recorder.records
        )
        for classifier in CLASSIFIER_COUNTS
    }


# 18. A single-supervisor execution lock is created
def acquire_lock():

    LOCK_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:

        descriptor = os.open(
            LOCK_FILE,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
        )

    except FileExistsError:

        raise RuntimeError(
            "Another supervisor lock exists. "
            "Check that no Stage 1 process is running "
            "before removing a stale lock file."
        )

    with os.fdopen(
        descriptor,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            str(os.getpid())
        )


# 19. The complete Stage 1 search is supervised
def run_stage1():

    args = get_arguments()

    if not TRIAL_SCRIPT.is_file():
        raise FileNotFoundError(
            TRIAL_SCRIPT
        )

    plan_rows, planned_keys = load_search_plan()

    if (
        len(plan_rows) != EXPECTED_TRIALS
        or len(planned_keys) != EXPECTED_TRIALS
    ):
        raise RuntimeError(
            "Frozen Stage 1 search plan is incomplete."
        )

    acquire_lock()

    try:

        report(
            "OPTIMIZED STAGE 1 EXECUTION STARTED"
        )

        report(
            f"Workers={args.workers}, "
            f"timeout={args.timeout_seconds}s, "
            f"retry_timeout={args.retry_timeout_seconds}s"
        )

        # 20. Frozen preprocessing is verified once
        verify_preprocessing_caches()

        plan_hash_before = file_checksum(
            PLAN_FILE
        )

        recorder = Stage1Recorder(
            RESULTS_FILE
        )

        initial_completed = len(
            recorder.records
        )

        report(
            f"Existing completed trials: {initial_completed}"
        )

        budget = args.max_new_trials

        all_failures = {}

        # 21. Classifiers are executed consecutively
        with ThreadPoolExecutor(
            max_workers=args.workers
        ) as executor:

            try:

                for classifier in CLASSIFIER_ORDER:

                    pending = select_pending_indices(
                        classifier,
                        plan_rows,
                        recorder,
                    )

                    if budget is not None:

                        pending = pending[:budget]

                        budget -= len(pending)

                    report(
                        f"ACTIVITY {ACTIVITY_NUMBERS[classifier]} "
                        f"| {classifier} "
                        f"| Selected new trials: {len(pending)}"
                    )

                    if not pending:

                        if budget == 0:
                            break

                        continue

                    # 22. The first pass uses the normal trial timeout
                    failures = execute_group(
                        pending,
                        args.timeout_seconds,
                        args.workers,
                        executor,
                        recorder,
                        plan_rows,
                    )

                    # 23. Unfinished attempts receive a longer retry
                    if failures:

                        report(
                            f"{classifier}: Retrying "
                            f"{len(failures)} unfinished trials."
                        )

                        failures = execute_group(
                            failures,
                            args.retry_timeout_seconds,
                            args.workers,
                            executor,
                            recorder,
                            plan_rows,
                        )

                    all_failures[classifier] = failures

                    completed = count_results(
                        recorder
                    )[classifier]

                    report(
                        f"{classifier}: "
                        f"{completed}/{CLASSIFIER_COUNTS[classifier]} "
                        "completed."
                    )

                    if budget == 0:
                        break

            except KeyboardInterrupt:

                report(
                    "Interrupt received. Stopping active workers."
                )

                terminate_all_workers()

                raise

            except BaseException:

                terminate_all_workers()

                raise

        # 24. Results are reloaded from disk after execution
        recovered = Stage1Recorder(
            RESULTS_FILE
        )

        final_counts = count_results(
            recovered
        )

        total = len(
            recovered.records
        )

        if file_checksum(PLAN_FILE) != plan_hash_before:
            raise RuntimeError(
                "The frozen Stage 1 plan was modified."
            )

        # 25. Final progress is reported for every classifier
        report(
            "STAGE 1 EXECUTION SUMMARY"
        )

        for classifier in CLASSIFIER_COUNTS:

            report(
                f"{classifier}: "
                f"{final_counts[classifier]}"
                f"/{CLASSIFIER_COUNTS[classifier]}"
            )

        report(
            f"Total: {total}/{EXPECTED_TRIALS}"
        )

        report(
            "Test data used: No"
        )

        # 26. The initial benchmark may finish before the complete search
        if args.max_new_trials is not None:

            if any(all_failures.values()):
                report(
                    "CHECKPOINT: INCOMPLETE - see trial failures."
                )
                raise SystemExit(1)

            report(
                "CHECKPOINT: PASSED - completed trials saved."
            )

            return

        # 27. The complete search must contain every planned result
        if (
            total == EXPECTED_TRIALS
            and all(
                final_counts[name] == target
                for name, target in CLASSIFIER_COUNTS.items()
            )
            and set(recovered.records) == planned_keys
        ):

            report(
                "STAGE 1 TRAINING: PASSED"
            )

            report(
                "All 2460 frozen trials are complete."
            )

        else:

            unresolved_indices = [
                index
                for index, row in enumerate(plan_rows)
                if not recovered.is_completed(row)
            ]

            unresolved = [
                {
                    "trial_index": index,
                    **plan_rows[index],
                }
                for index in unresolved_indices
            ]

            with UNRESOLVED_FILE.open(
                "w",
                encoding="utf-8",
            ) as file:

                json.dump(
                    unresolved,
                    file,
                    indent=2,
                )

            report(
                f"STAGE 1 INCOMPLETE: "
                f"{len(unresolved)} unresolved trials."
            )

            report(
                f"Unresolved report: "
                f"{UNRESOLVED_FILE.relative_to(ROOT)}"
            )

            raise SystemExit(1)

    finally:

        terminate_all_workers()

        if LOCK_FILE.exists():
            LOCK_FILE.unlink()


# 28. The optimized Stage 1 supervisor is executed
if __name__ == "__main__":
    run_stage1()
