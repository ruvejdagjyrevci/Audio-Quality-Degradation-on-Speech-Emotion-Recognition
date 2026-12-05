# Task 5.8.2 — Classification Environment

## 1. Execution Platform

The classification experiments were executed locally on a Windows computer using a Python virtual environment (`.venv`) and PowerShell through Visual Studio Code.

| Property | Value |
|---|---|
| Operating system | Windows 11 |
| OS build | 10.0.26300 |
| Architecture | AMD64 |
| Python version | 3.14.7 |
| Python implementation | CPython, 64-bit |
| Processor | AMD Ryzen 7 5700U with Radeon Graphics |
| Physical CPU cores | 8 |
| Logical CPU processors | 16 |
| Installed physical memory | 15.34 GiB |

The classification pipeline was executed using local CPU resources.

## 2. Python Dependencies

The following versions were reported from the active project virtual environment on December 5, 2026.

| Package | Version |
|---|---|
| numpy | 2.5.3 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |
| threadpoolctl | 3.8.0 |
| pandas | 3.0.6 |
| torch | 2.15.0 |
| transformers | 5.22.2 |
| torchaudio | Not installed |

The package versions above describe the environment inspected after experiment completion. The complete project dependency specification is maintained separately in `requirements.txt`.

## 3. Reproducibility Settings

The experiment uses 100 predefined speaker-disjoint partitions.

Partition identifiers range from `p000` to `p099`, with partition seeds defined as:

`seed = 1000 + partition_id`

The classifier construction configuration uses `random_state=42` where applicable.

The partition definitions remain frozen throughout hyperparameter selection, model fitting, and evaluation.

## 4. Stage 1 Configuration

Stage 1 evaluates predefined classifier and PCA combinations using five frozen partitions (`p000`–`p004`).

The complete Stage 1 search comprises:

- 492 unique classifier configurations
- 2,460 validation trials
- Four classifier families
- Six possible PCA configurations

Hyperparameter selection uses mean clean-validation macro-F1.

The selected configurations are exported to:

`outputs/TASK 5/selection/stage1_selected_configurations.json`

## 5. Stage 2 Execution Configuration

Stage 2 executes the mismatched evaluation protocol with:

- 100 frozen partitions
- Four classifier families
- 400 clean-trained classifier instances
- 27 evaluation conditions
- 10,800 evaluation records

The Stage 2 supervisor supports up to eight isolated workers and uses four workers by default.

Its default worker timeout is 7,200 seconds.

Each worker runs in a separate Python subprocess.

For its worker subprocesses, the supervisor explicitly sets the following environment variables to `1`:

- `OMP_NUM_THREADS`
- `OPENBLAS_NUM_THREADS`
- `MKL_NUM_THREADS`
- `NUMEXPR_NUM_THREADS`
- `VECLIB_MAXIMUM_THREADS`

The classifier fitting implementation also uses `threadpoolctl` to limit numerical operations to one thread.

The corresponding numerical environment variables were not explicitly configured in the inspected interactive PowerShell session. This does not conflict with the supervisor's worker-specific settings.

## 6. MLP Training Configuration

The MLP implementation uses:

- Adam optimizer
- ReLU activation
- Batch size: 64
- Maximum training epochs: 300
- Early-stopping patience: 15 epochs
- Manual early stopping using the clean validation partition
- Restoration of the selected best-performing model state

scikit-learn's internal MLP early stopping is disabled.

## 7. Execution and Validation Evidence

The Stage 2 execution completed on December 5, 2026.

The final supervisor log reported:

- 10,800 of 10,800 evaluations saved
- Zero failed models
- Task 5.6.9: PASSED

The subsequent Task 5.7 validation reported nine successful checks, including independent reconstruction of evaluation metrics and reproducibility testing.

The validation summary is stored at:

`outputs/TASK 5/validation/final_validation_summary.md`

The primary evaluation results are stored at:

`outputs/TASK 5/results/stage2/mismatched_results.csv`

## 8. Reproduction Considerations

Exact reproduction requires the frozen source data, feature arrays, partition definitions, selected configurations, compatible software dependencies, and the same numerical execution settings.

The processor, installed memory, Python version, and package versions are documented to support replication of the computational environment.

Execution times may vary across machines, even when the experimental configurations and evaluation results remain consistent.