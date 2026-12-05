# Manifold-Weighted Neural Networks: Experiment Code

Code for **Manifold-Weighted Neural Networks**, by Junyu Ren and Lek-Heng Lim, NeurIPS 2026.

[Read the paper (PDF)](paper.pdf).

This repository provides the training, evaluation, diagnostic and aggregation scripts for the paper's experiments. The commands below generate new results; saved training logs, model checkpoints and datasets are not included. Reported paper values are reference measurements, not exact acceptance thresholds for new stochastic runs.

License: [MIT](LICENSE). Upstream code and dataset attribution are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Paper-to-code map

Section and artifact numbers refer to the camera-ready paper. All commands in this README are run from the repository root.

| Directory | Paper location | Result to reproduce | Run and analysis scripts |
| --- | --- | --- | --- |
| [exp_1_synthetic_separation](exp_1_synthetic_separation/README.md) | Section 5.1; Appendix C.3, Table 6 | T1–T7 final MSE, Lipschitz diagnostics; initialization sweep, intervention, factorial reset and one-dimensional slices | `run.py`, `aggregate.py`; separate `train_initial.py` and `train_diagnostics.py` |
| [exp_2_cafc_construction](exp_2_cafc_construction/README.md) | Section 5.1; Appendix C.4, Figure 6 | Deterministic width-2 Grassmann construction, approximation errors and convergence figure | `construct.py` |
| [exp_3_s1q](exp_3_s1q/README.md) | Appendix C.6 | Augmented-width S1q regression, initialization calibration and constraint violation | `run.py`, `aggregate.py`; model implementation in `shared/` |
| [exp_4_cifar10](exp_4_cifar10/README.md) | Section 5.2; Appendix C.1–C.2, Table 5 | C0–C13 projection/factorization comparison: best and final CIFAR-10 test accuracy | `train.py`, `run.py`, `aggregate.py` |
| [exp_5_nanogpt](exp_5_nanogpt/README.md) | Section 5.2; Appendix C.5, Tables 7–8 | Dense and constrained language models: final validation cross-entropy at each Q/K or MLP rank | `run.py`, `aggregate.py`; model implementation in `shared/` |
| `data/` | Appendix C.5, data protocol | OpenWebText token binaries used by the language-model experiments | `prepare_openwebtext.py` |
| `slurm/` | All GPU training experiments | Optional single-job submission with configurable environment and data/output paths | `run_experiment.sh` |

## Environment

Use Python 3.11. Create an environment and install the pinned dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The reference versions are PyTorch 2.5.1, torchvision 0.20.1, NumPy 1.26.4 and Matplotlib 3.9.2. OpenWebText preparation also uses datasets 2.21.0, tiktoken 0.8.0 and the compatible data-loading versions specified in `requirements.txt`.

For Linux with CUDA 12.4, install the matching PyTorch wheels before the remaining requirements:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

See the [PyTorch installation guidance](https://pytorch.org/get-started/previous-versions/) for other CUDA platforms. The full CIFAR-10 and nanoGPT experiments are intended for CUDA GPUs; the reported language-model runs used bfloat16 on H100/H200/A100-class hardware. The deterministic construction and the explicit small smoke checks run on CPU. Full experiment commands may take substantial time; `--dry-run` prints the selected commands without executing training.

## 1. Synthetic separation: Table 6 and Appendix C.3

Run the original T1–T7 experiment and aggregate its three seeds:

```bash
python exp_1_synthetic_separation/run.py --suite initial --device cuda --output-dir results/synthetic
python exp_1_synthetic_separation/aggregate.py --suite initial --results-dir results/synthetic --output-dir results/summary/synthetic_initial
```

This selects seeds 42, 123 and 7, width 128, depth 8, rank fraction 0.5, 2,000 epochs, batch 1,024, Adam with learning rate 0.001 and cosine decay without warmup. The Table 6 reference final MSEs are:

| Condition | Target/model | Reported mean ± sample SD |
| --- | --- | --- |
| T1 | Lipschitz-2 linear, Grassmann composition | 0.135 ± 0.006 |
| T2 | Lipschitz-2 linear, Grassmann residual | 0.0003 ± 0.0005 |
| T3 | Sawtooth, Grassmann composition | 0.083 ± 0.002 |
| T4 | Sawtooth, Grassmann residual | 0.081 ± 0.002 |
| T5 | Sawtooth, unconstrained composition | 0.0004 ± 0.0001 |
| T6 | Lipschitz-0.94 sine, Grassmann composition | 0.0037 ± 0.0006 |
| T7 | Sawtooth, unconstrained residual | 0.0003 ± 0.0001 |

Run the additional Appendix C.3 diagnostics:

```bash
python exp_1_synthetic_separation/run.py --suite sweep --device cuda --output-dir results/synthetic
python exp_1_synthetic_separation/run.py --suite intervention --device cuda --output-dir results/synthetic
python exp_1_synthetic_separation/run.py --suite factorial --device cuda --output-dir results/synthetic
python exp_1_synthetic_separation/run.py --suite slices --device cuda --output-dir results/synthetic
python exp_1_synthetic_separation/aggregate.py --suite paper --results-dir results/synthetic --output-dir results/summary/synthetic
```

These additional experiments use the distinct AdamW protocol with zero weight decay and 5% warmup. The initialization sweep covers outer scalar coefficients 0.5, 0.75, 1 and 2; the intervention multiplies them by 2, 5 or 10 after epoch 1,000; the factorial experiment compares five module-reset choices. The aggregator exports individual seed diagnostics as well as summary values. The paper's default-0.1 MSE comes from the original Adam experiment and must not be conflated with a later AdamW diagnostic measurement. See the experiment README for the exact selections and output files.

`--suite paper` on the runner executes all 60 paper-linked synthetic runs. `--suite auxiliary` selects the separate 18 intervention/depth follow-ups. `--seed`, `--condition` and `--run-index` can select smaller subsets or one scheduler task. A completed run that does not fit its target remains a valid diagnostic result.

## 2. Deterministic CAFC construction: Figure 6

```bash
python exp_2_cafc_construction/construct.py --out-dir results/cafc
```

This needs no training or dataset. It evaluates the two implemented targets on 8,192 points at depths 4, 8, 16, 32, 64, 128 and 256, writes numerical errors to JSON, and generates the convergence/approximation PDF. Reference fitted slopes are approximately −1.91477 for the smooth target and −0.955655 for the staircase target, using depths at least 8. These are one-dimensional piecewise-linear interpolation rates, not a measured depth rate for the multidimensional universality theorem.

## 3. S1q: Appendix C.6

```bash
python exp_3_s1q/run.py --suite paper --device cuda --output-dir results/s1q
python exp_3_s1q/aggregate.py --results-dir results/s1q --output-dir results/summary/s1q
```

The primary Grassmann model has input dimension 3, state width 5, rank 2 and 16 residual atoms. It uses the smooth target, batch 256 and 5,000 AdamW iterations at learning rate 0.001 with zero weight decay. Primary seeds are 0, 1 and 2. The primary outer/inner coefficients are `(1, 1)`; the tuned comparison uses `(0.1, 1)`.

The reported primary mean final MSE is 0.0998, with a 99.25% mean reduction; the tuned mean is 0.0183. Here the reported loss statistic is the mean of the final 50 minibatch training losses, not an independent test-set MSE. The calibration also compares high-rank initial losses.

S1q explicitly selects fp64 SVD for polar projection, copying the result back to fp32 parameters. The separate nanoGPT commands retain fp32 polar projection. Full suite composition, precision settings and per-run outputs are specified in the experiment README.

## 4. CIFAR-10: Table 5

The runner obtains CIFAR-10 through torchvision in the specified data directory. It uses the standard 50,000/10,000 split, training crop/flip augmentation, and the normalization stated in Appendix C.1.

```bash
python exp_4_cifar10/run.py --suite paper --device cuda --data-dir data/cifar10 --output-dir results/cifar10
python exp_4_cifar10/aggregate.py --results-dir results/cifar10 --output-dir results/summary/cifar10
```

The model is an eight-layer, width-512 ReLU MLP with dropout 0.05. The full schedule is 400 epochs with batch 256, AdamW and five warmup epochs. `run.py` selects the paper's numerical-row seeds; it exposes `--condition` and `--seed` for a single run. The experiment README specifies every C0–C13 projection, factor rank, learning rate and seed set.

Reference final test accuracies include C0 **58.23 ± 0.45%**, C6 **66.79 ± 0.14%**, C9 **66.68 ± 0.15%**, C10 **66.54 ± 0.16%**, and C13 **63.28 ± 0.34%**. Statistics use sample standard deviation across the row's selected seeds.

The released commands use the standard 400-epoch runs. The published C4 row included one seed observed through epoch 372, so its exact numerical mean need not match a fresh complete run. Compare the main trends and mean/variability across seeds rather than expecting identical values.

C3 and C5 are numerical-failure controls, not accuracy rows. Run them separately:

```bash
python exp_4_cifar10/run.py --suite failures --device cuda --data-dir data/cifar10 --output-dir results/cifar10 --allow-expected-failures
python exp_4_cifar10/aggregate.py --suite failures --results-dir results/cifar10 --output-dir results/summary/cifar10_failures
```

The wrapper records completion/failure status. A new environment need not fail at the same update as the original run. The implementation preserves the reported parametrized-weight evaluation order, including its one-factor-update delay at epoch-end evaluation.

## 5. nanoGPT: Tables 7 and 8

First prepare OpenWebText:

```bash
python data/prepare_openwebtext.py --output-dir data/openwebtext
```

The script uses the documented nanoGPT procedure: GPT-2 tokenization, an appended end-of-text token, a shuffled validation split with fraction 0.0005 and seed 2357, and uint16 token binaries. Its selected dataset revision and processing settings are recorded with the outputs. Different corpus revisions and GPU execution can produce small metric differences. Full preparation downloads a large corpus and requires substantial disk space; no corpus download is needed for the smoke checks.

Run the two-seed convergence/control panel and four-seed low-rank panel:

```bash
python exp_5_nanogpt/run.py --suite controls --device cuda --data-dir data/openwebtext --output-dir results/nanogpt
python exp_5_nanogpt/run.py --suite low-rank --device cuda --data-dir data/openwebtext --output-dir results/nanogpt
python exp_5_nanogpt/aggregate.py --results-dir results/nanogpt --output-dir results/summary/nanogpt
```

Table 7 has seven configurations at rank 128 (or dense B0) with seeds 42 and 123. Table 8 has fourteen Q/K or MLP family/rank configurations with seeds 42, 123, 7 and 1234. In total these commands cover 70 runs. Use `--condition`, `--seed` and rank filters described in the experiment README to schedule individual runs.

All runs use six layers, two heads, model width 384, context 512, vocabulary 50,304, batch 32 with eight accumulation steps, AdamW peak learning rate 0.0006, 2,000 warmup iterations and cosine decay to 0.00006. The inclusive loop with `max_iters=20000` performs **20,001 updates**. Aggregation selects the separate final evaluation at iteration 20001 and computes mean/sample SD, not the iteration-20000 value or best scheduled checkpoint. A best saved checkpoint is not necessarily the final state used for the table.

Reference validation cross-entropies include dense B0 **3.6831 ± 0.0079**, Q/K Stiefel `QQᵀ` rank 64 **3.7074 ± 0.0108**, and free `UVᵀ` rank 64 **3.7053 ± 0.0142** nats/token. The full row definitions and reference values appear in the experiment README and configurations.

## Small execution checks

These commands run small CPU computations with generated inputs. They check execution, not paper-scale performance; their outputs are kept separate from full runs.

```bash
python exp_1_synthetic_separation/run.py --suite initial --seed 42 --smoke --device cpu --output-dir results/synthetic
python exp_2_cafc_construction/construct.py --out-dir results/cafc
python exp_3_s1q/run.py --suite primary --seed 0 --smoke --device cpu --output-dir results/s1q
python exp_4_cifar10/run.py --suite all --smoke --device cpu --output-dir results/cifar10
python exp_5_nanogpt/run.py --suite controls --condition B0 --seed 42 --smoke --device cpu --output-dir results/nanogpt
```

The CIFAR check uses generated local images without downloading CIFAR-10; the language-model check uses generated token sequences without downloading OpenWebText. Each experiment README includes further checks and the output files to inspect.

## Aggregation and scheduling

After the full training commands above, summarize all training experiments with:

```bash
python scripts/aggregate_results.py --results-dir results --output-dir results/summary
```

Aggregators reject missing required runs by default. `--allow-incomplete` produces explicitly incomplete summaries rather than presenting available seeds as a complete paper row. The CAFC command directly creates its numerical summary and Figure 6 PDF. Generated outputs are ignored by Git.

Full suite commands run configurations sequentially. For a cluster, submit individual configurations or use the per-experiment index selectors. Activate the Python environment before submission and adapt scheduler resources to your site:

```bash
sbatch --partition=general slurm/run_experiment.sh exp_5_nanogpt/run.py --suite controls --condition B0 --seed 42 --device cuda --data-dir data/openwebtext --output-dir results/nanogpt
```

The template uses one GPU and a 12-hour allocation; `MWNN_ROOT` and `PYTHON` can override the repository root and interpreter. It propagates the experiment exit status. Relative data/output paths are resolved from the repository root when using the template.

## Citation

```bibtex
@inproceedings{renlim2026manifoldweighted,
  title     = {Manifold-Weighted Neural Networks},
  author    = {Ren, Junyu and Lim, Lek-Heng},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
