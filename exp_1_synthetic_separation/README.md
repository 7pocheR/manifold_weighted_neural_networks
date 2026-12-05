# Synthetic Lipschitz separation

These scripts reproduce the experimental procedures in **Section 5 and Appendix C.3**, including **Table 6**, the scalar-gate initialization sweep, and the intervention/factorial diagnostics. Run the commands below from the repository root after installing the dependencies.

## Scripts and paper mapping

| Script or suite | Paper result | Runs | Output |
| --- | --- | ---: | --- |
| `train_initial.py`; `run.py --suite initial` | Table 6, T1–T7 | 7 conditions × 3 seeds = 21 | Initial-protocol JSON histories; `table6.csv` after aggregation |
| `train_diagnostics.py`; `--suite sweep` | Appendix C.3 initialization table, initial scalar gate 0.5/0.75/1/2 | 4 initializations × 3 seeds = 12 | MSE, directional Lipschitz estimates, scalar gates and gradient/norm diagnostics |
| `--suite intervention` | Scalar-gate rescaling after 1,000 epochs | 3 rescaling factors × 3 seeds = 9 | Per-run intervention record and final diagnostics |
| `--suite factorial` | Five combinations of module resets | 5 reset combinations × 3 seeds = 15 | Reset-specific MSE and diagnostics |
| `--suite slices` | One-dimensional fitted-function comparisons | Seed 42 at initial scalar gate 0.1/0.75/1 = 3 | 200-point model/target samples for four fixed backgrounds |
| `--suite auxiliary` | Additional depth and matrix-reinitialization controls | 18 | Separate auxiliary results, not additional Table 6 rows |
| `aggregate.py` | Table 6 and follow-up summaries | Selected suite | JSON summary, group CSVs and `per_seed_diagnostics.csv` |

`configurations.json` contains every full-run argument explicitly. `run.py --suite paper` selects the 60 runs in the first five rows; `--suite all` adds the 18 auxiliary runs. The wrapper executes runs sequentially and propagates child-process failures. Use `--dry-run` to inspect exact commands, or `--run-index N` to select one zero-based matrix entry for a scheduler array.

## Full experiment commands

Table 6:

```bash
python exp_1_synthetic_separation/run.py --suite initial --device cuda
python exp_1_synthetic_separation/aggregate.py --suite initial
```

Initialization, intervention, factorial and slice diagnostics:

```bash
python exp_1_synthetic_separation/run.py --suite sweep --device cuda
python exp_1_synthetic_separation/run.py --suite intervention --device cuda
python exp_1_synthetic_separation/run.py --suite factorial --device cuda
python exp_1_synthetic_separation/run.py --suite slices --device cuda
python exp_1_synthetic_separation/aggregate.py --suite paper
```

The last aggregation command expects the initial suite as well. Alternatively, use `--suite sweep`, `intervention`, `factorial` or `slices` to summarize a single completed suite. A single command runs all paper configurations:

```bash
python exp_1_synthetic_separation/run.py --suite paper --device cuda
```

For one condition/seed or a different output directory:

```bash
python exp_1_synthetic_separation/run.py --suite initial --condition T4 --seed 42 --device cuda --output-dir results/synthetic_t4
python exp_1_synthetic_separation/aggregate.py --suite initial --condition T4 --seed 42 --results-dir results/synthetic_t4
```

The SLURM equivalent is `sbatch exp_1_synthetic_separation/submit.slurm`, submitted from the repository root with the Python environment already active. It assigns one of the 60 paper configurations to each array task. Adapt partition and hardware directives to the target cluster. `RESULTS_DIR` changes the output base directory; `REPO_ROOT` changes the working directory.

## Paper configurations

All full initial runs use input dimension 8, width 128, 8 blocks, rank 64, 2,000 epochs, learning rate 0.001, gradient clipping at 1, a fresh batch of 1,024 samples per epoch, and a fixed 2,048-sample test set. Data are uniform on `[0,1]^8` and generated in memory. Seeds are **42, 123 and 7**. The residual scalar gate starts at 0.1. Each epoch consists of one optimizer update.

`train_initial.py` uses **Adam with cosine decay to 1% of the base rate, without warmup**. `train_diagnostics.py` uses **AdamW with zero weight decay and 5% linear warmup followed by cosine decay**. The diagnostic runner also samples additional directional probes. Keeping the two runners separate preserves their random-number consumption and optimization protocols.

| Condition | Middle blocks | Target | Table 6 final MSE mean ± sample SD |
| --- | --- | --- | --- |
| T1 | Grassmann composition | `2*x[0]` | 0.135 ± 0.006 |
| T2 | Grassmann residual with scalar gates | `2*x[0]` | 0.0003 ± 0.0005 |
| T3 | Grassmann composition | Continuous triangular wave, `k=4`, Lipschitz constant 8 | 0.083 ± 0.002 |
| T4 | Grassmann residual with scalar gates | Same triangular wave | 0.081 ± 0.002 |
| T5 | Unconstrained composition | Same triangular wave | 0.0004 ± 0.0001 |
| T6 | Grassmann composition | `0.3*sin(pi*x[0])`, Lipschitz constant about 0.94 | 0.0037 ± 0.0006 |
| T7 | Unconstrained residual with scalar gates | Same triangular wave | 0.0003 ± 0.0001 |

The Grassmann models re-project the input/output maps and middle blocks after each update. The unconstrained controls initialize the input/output maps with unit norm but do not re-project them during optimization. The numerical fit criterion `success` is distinct from successful program execution: a complete T1, T3 or T4 run may correctly have `success: false`.

For the initialization sweep, scalar-gate starts **0.5, 0.75, 1.0 and 2.0** correspond to reported final MSEs approximately **0.0642, 0.0280, 0.0071 and 0.0141**. The paper's default 0.1 MSE is the original Adam T4 mean; its directional diagnostic is a separate follow-up measurement. Aggregation keeps those records separate instead of substituting an AdamW run for the original Adam baseline. The sweep's displayed diagnostic columns use seed 42, while its MSE means use all three seeds.

The intervention suite multiplies the scalar gates by **2, 5 or 10 after the first 1,000 updates**, resets their optimizer moments, then continues for 1,000 updates. The factorial suite uses factor 10 with the five exact reset sets in the configuration file, including the full reset of both Grassmann matrices, input/output projections and biases. These are stochastic replication targets, not assertions that every run will match the reported decimals.

## Outputs and aggregation

Full outputs are separated under `results/synthetic/paper/{initial,sweep,intervention,factorial,slices,auxiliary}/`. Every run writes:

- A metric JSON with its configuration, complete epoch history, final/best test MSE, fit criterion and norm/Lipschitz diagnostics. Follow-up JSONs additionally contain scalar-gate gradients, intervention records and optional one-dimensional slices.
- A `.status.json` recording the command, runtime and process completion. It does not reinterpret a negative fit criterion as a process failure.

The default paper summary is `results/synthetic/paper/summary/paper/`. It includes `summary.json`, `group_summary.csv`, `table6.csv`, suite-specific CSVs, and `per_seed_diagnostics.csv`. Table 6 uses final MSE means/sample SD and across-seed means for its diagnostic columns. CSV columns prefixed `seed42_` provide the separate representative diagnostics used by the initialization table. Sample SD uses denominator `n-1`; a one-seed selection has no sample SD.

Missing or incomplete runs cause a nonzero aggregation exit status. `--allow-incomplete` exports a deliberately partial summary with its missing cells listed; it never labels that summary complete. Existing run outputs are protected unless `--overwrite` is requested. The JSON field `lip1_floor_mse` retains the target-specific affine-reference expression used by the experiment; it is not a general lower bound for arbitrary Lipschitz targets.

## CPU smoke checks

```bash
python exp_1_synthetic_separation/run.py --suite paper --smoke --device cpu
python exp_1_synthetic_separation/aggregate.py --suite paper --smoke
```

Smoke mode uses width 8, depth 2, 3 epochs, train/test sample counts 32/128, all seven initial architectures and one representative per follow-up family. It applies interventions after the first update and writes under `results/synthetic/smoke/`, separate from full results. This checks execution and aggregation, not the paper's MSE values. Full runs can also use `--device cpu`, but the full matrix is intended for GPU execution.
