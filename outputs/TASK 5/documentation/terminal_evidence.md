# Task 5.8.7 — Terminal and Validation Evidence

## 1. Stage 1 — Final Execution Evidence

```text
[2026-12-04 20:26:15] SAVED 2459/2460 | SVM | p004 | PCA=256 | F1=0.7294 | 4380.1s
[2026-12-04 20:26:35] HEARTBEAT: 1 active, 0 queued, 2459/2460 saved.
[2026-12-04 20:27:35] HEARTBEAT: 1 active, 0 queued, 2459/2460 saved.
[2026-12-04 20:28:35] HEARTBEAT: 1 active, 0 queued, 2459/2460 saved.
[2026-12-04 20:29:04] SAVED 2460/2460 | SVM | p003 | PCA=256 | F1=0.7380 | 5257.3s
[2026-12-04 20:29:04] SVM: 480/480 completed.
[2026-12-04 20:29:04] STAGE 1 EXECUTION SUMMARY
[2026-12-04 20:29:04] SVM: 480/480
[2026-12-04 20:29:04] k-NN: 720/720
[2026-12-04 20:29:04] Random Forest: 720/720
[2026-12-04 20:29:04] MLP: 540/540
[2026-12-04 20:29:04] Total: 2460/2460
[2026-12-04 20:29:04] Test data used: No
[2026-12-04 20:29:04] STAGE 1 TRAINING: PASSED
[2026-12-04 20:29:04] All 2460 frozen trials are complete.
```

## 2. Stage 1 — Interruption and Recovery Evidence

```text
[2026-12-04 00:58:26] Workers=2, timeout=180s, retry_timeout=900s
[2026-12-04 00:58:26] Existing completed trials: 15
[2026-12-04 00:59:21] Workers=2, timeout=180s, retry_timeout=900s
[2026-12-04 00:59:21] Existing completed trials: 19
[2026-12-04 01:27:14] Interrupt received. Stopping active workers.
[2026-12-04 01:28:58] Workers=4, timeout=180s, retry_timeout=900s
[2026-12-04 01:28:58] Existing completed trials: 493
[2026-12-04 01:39:53] Workers=4, timeout=180s, retry_timeout=900s
[2026-12-04 01:39:54] Existing completed trials: 721
[2026-12-04 02:22:05] TIMEOUT MLP p000 PCA=None params={"alpha": 0.0001, "hidden_layer_sizes": [256, 128], "learning_rate_init": 0.001} | 181.7s | Exceeded 180 seconds.
[2026-12-04 02:23:32] TIMEOUT MLP p000 PCA=None params={"alpha": 0.0001, "hidden_layer_sizes": [512], "learning_rate_init": 0.0003} | 180.4s | Exceeded 180 seconds.
[2026-12-04 02:23:43] TIMEOUT MLP p000 PCA=None params={"alpha": 0.0001, "hidden_layer_sizes": [512], "learning_rate_init": 0.001} | 180.3s | Exceeded 180 seconds.
[2026-12-04 02:23:50] TIMEOUT MLP p000 PCA=None params={"alpha": 0.001, "hidden_layer_sizes": [256, 128], "learning_rate_init": 0.0003} | 180.3s | Exceeded 180 seconds.
[2026-12-04 02:26:51] TIMEOUT MLP p000 PCA=None params={"alpha": 0.001, "hidden_layer_sizes": [512], "learning_rate_init": 0.0003} | 181.7s | Exceeded 180 seconds.
[2026-12-04 02:27:25] Interrupt received. Stopping active workers.
[2026-12-04 02:27:43] Workers=4, timeout=900s, retry_timeout=3600s
[2026-12-04 02:27:44] Existing completed trials: 1191
[2026-12-04 08:13:23] TIMEOUT SVM p000 PCA=16 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 08:13:27] TIMEOUT SVM p001 PCA=16 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 08:13:37] TIMEOUT SVM p002 PCA=16 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 08:13:39] TIMEOUT SVM p003 PCA=16 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 08:28:24] TIMEOUT SVM p004 PCA=16 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.3s | Exceeded 900 seconds.
[2026-12-04 08:36:09] TIMEOUT SVM p000 PCA=32 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 08:36:20] TIMEOUT SVM p001 PCA=32 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 08:41:08] TIMEOUT SVM p002 PCA=32 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 08:43:24] TIMEOUT SVM p003 PCA=32 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 08:51:10] TIMEOUT SVM p004 PCA=32 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 09:05:03] TIMEOUT SVM p000 PCA=64 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 09:06:10] TIMEOUT SVM p001 PCA=64 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 09:10:47] TIMEOUT SVM p002 PCA=64 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 09:13:10] TIMEOUT SVM p003 PCA=64 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 09:20:04] TIMEOUT SVM p004 PCA=64 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.3s | Exceeded 900 seconds.
[2026-12-04 09:41:35] TIMEOUT SVM p000 PCA=128 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 09:43:33] TIMEOUT SVM p001 PCA=128 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 09:44:50] TIMEOUT SVM p002 PCA=128 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 09:50:53] TIMEOUT SVM p003 PCA=128 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 09:56:35] TIMEOUT SVM p004 PCA=128 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 10:14:39] TIMEOUT SVM p000 PCA=256 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 10:14:58] TIMEOUT SVM p001 PCA=256 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 10:20:12] TIMEOUT SVM p002 PCA=256 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.2s | Exceeded 900 seconds.
[2026-12-04 10:23:35] TIMEOUT SVM p003 PCA=256 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.8s | Exceeded 900 seconds.
[2026-12-04 10:29:40] TIMEOUT SVM p004 PCA=256 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 900.8s | Exceeded 900 seconds.
[2026-12-04 11:02:00] SVM: Retrying 25 unfinished trials.
[2026-12-04 13:20:55] TIMEOUT SVM p000 PCA=64 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 3600.2s | Exceeded 3600 seconds.
[2026-12-04 13:22:45] TIMEOUT SVM p001 PCA=64 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 3600.2s | Exceeded 3600 seconds.
[2026-12-04 13:51:21] TIMEOUT SVM p002 PCA=64 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 3600.2s | Exceeded 3600 seconds.
[2026-12-04 14:08:28] TIMEOUT SVM p003 PCA=64 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 3600.2s | Exceeded 3600 seconds.
[2026-12-04 14:20:56] TIMEOUT SVM p004 PCA=64 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 3600.2s | Exceeded 3600 seconds.
[2026-12-04 14:22:46] TIMEOUT SVM p000 PCA=128 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 3600.2s | Exceeded 3600 seconds.
[2026-12-04 14:51:22] TIMEOUT SVM p001 PCA=128 params={"C": 100, "class_weight": "balanced", "kernel": "linear"} | 3600.2s | Exceeded 3600 seconds.
[2026-12-04 14:55:20] Interrupt received. Stopping active workers.
[2026-12-04 15:10:56] Workers=4, timeout=14400s, retry_timeout=14400s
[2026-12-04 15:11:01] Existing completed trials: 2445
[2026-12-04 15:33:50] Interrupt received. Stopping active workers.
[2026-12-04 15:37:46] Workers=6, timeout=14400s, retry_timeout=14400s
[2026-12-04 15:37:47] Existing completed trials: 2445
[2026-12-04 20:29:04] STAGE 1 TRAINING: PASSED
```

## 3. Stage 2 — Checkpoint Evidence

```text
[2026-12-04 23:54:55] STAGE 2 EXECUTION STARTED
[2026-12-05 00:07:48] STAGE 2 SUMMARY: 108/10800 evaluations | failed models: 0
[2026-12-05 00:07:48] STAGE 2 CHECKPOINT - rerun to complete missing models.
[2026-12-05 00:09:43] STAGE 2 EXECUTION STARTED
[2026-12-05 00:54:48] STAGE 2 EXECUTION STARTED
[2026-12-05 08:15:29] STAGE 2 SUMMARY: 10800/10800 evaluations | failed models: 0
[2026-12-05 08:15:29] TASK 5.6.9: PASSED - all 10800 evaluations recorded.
```

## 4. Stage 2 — Final Execution Evidence

```text
[2026-12-05 08:11:11] START mlp_p097
[2026-12-05 08:11:31] HEARTBEAT: 4 active, 2 queued.
[2026-12-05 08:11:35] SAVED mlp_p093 | +27 | 10665/10800 | clean F1=0.7352 | 447.2s
[2026-12-05 08:11:35] START mlp_p098
[2026-12-05 08:11:35] SAVED mlp_p094 | +27 | 10692/10800 | clean F1=0.7639 | 435.4s
[2026-12-05 08:11:35] START mlp_p099
[2026-12-05 08:12:35] HEARTBEAT: 4 active, 0 queued.
[2026-12-05 08:13:35] HEARTBEAT: 4 active, 0 queued.
[2026-12-05 08:13:42] SAVED mlp_p096 | +27 | 10719/10800 | clean F1=0.7814 | 216.8s
[2026-12-05 08:14:42] HEARTBEAT: 3 active, 0 queued.
[2026-12-05 08:15:02] SAVED mlp_p097 | +27 | 10746/10800 | clean F1=0.7944 | 230.6s
[2026-12-05 08:15:28] SAVED mlp_p098 | +27 | 10773/10800 | clean F1=0.7599 | 232.9s
[2026-12-05 08:15:29] SAVED mlp_p099 | +27 | 10800/10800 | clean F1=0.7770 | 233.5s
[2026-12-05 08:15:29] STAGE 2 SUMMARY: 10800/10800 evaluations | failed models: 0
[2026-12-05 08:15:29] TASK 5.6.9: PASSED - all 10800 evaluations recorded.
```

## 5. Final Independent Validation

The following is copied from the original validation summary.

# Task 5.7 â€” Final Results Validation

**Status:** PASSED  
**Validated:** 2026-12-05T18:24:37+00:00  
**Results file:** `outputs\TASK 5\results\stage2\mismatched_results.csv`  
**SHA-256:** `ac2e59d1b4101942af49ac1fc059854b47daf6157d10e7438b6d661df8ec64c8`

| Item | Check | Result | Detail |
|---|---|---|---|
| 5.7.1 | Output completeness | PASS | 10800/10800 rows, 400/400 models, 10800 confusion matrices, 0 missing |
| 5.7.2 | Result uniqueness | PASS | 0 duplicates, 0 missing, 0 unscheduled, arm/extractor labels valid |
| 5.7.3 | Partition and label alignment | PASS | 0 matrices with incorrect class support, 0 models with incorrect test size |
| 5.7.4 | Preprocessing isolation | PASS | 100/100 partitions verified |
| 5.7.5 | Configuration consistency | PASS | 0 rows deviate from the selected configuration, 0 models with inconsistent fit records |
| 5.7.6 | Numerical and metric integrity | PASS | 10800/10800 rows reproduce from their matrices |
| 5.7.7 | Clean-identity consistency | PASS | 400/400 models with identical clean and identity results |
| 5.7.8a | Recovery | PASS | 10800 keys recovered twice, 0 temporary files, results file unchanged |
| 5.7.8b | Reproducibility | PASS | 4/4 retrained models (p037) reproduce exactly |

## 6. Original Evidence Sources

- `outputs/TASK 5/selection/stage1_supervisor.log`
- `outputs/TASK 5/results/stage2/stage2_supervisor.log`
- `outputs/TASK 5/validation/final_validation_summary.md`
