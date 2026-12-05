# CIFAR-10 projection experiments

This experiment implements **Appendix C.1–C.2 and Table 5** of *Manifold-Weighted Neural Networks*. It compares fourteen hidden-weight constraints in the same non-residual CIFAR-10 MLP. These are finite-budget optimization and regularization experiments, separate from the universality constructions.

Run the commands below from the repository root, after installing the root requirements. Full runs require a CUDA-capable GPU. A small CPU check is provided separately.

## Commands and paper results

| Script / command | Paper result | Output |
| --- | --- | --- |
| `python exp_4_cifar10/prepare_data.py --data-dir data/cifar10` | Appendix C.1 data setup | Verified standard CIFAR-10 training/test files. |
| `python exp_4_cifar10/run.py --suite paper --device cuda` | All 57 numerical observations used by Table 5, with fresh 400-epoch runs | One `C*_seed*.json` history, execution record and log per selected condition/seed. |
| `python exp_4_cifar10/aggregate.py` | Table 5 means and sample standard deviations from fresh full runs | `results/cifar10/summary/table5.{json,csv,md}`. |
| `python exp_4_cifar10/run.py --suite failures --device cuda --allow-expected-failures` | Table 5 C3/C5 failure controls | Ten attempted condition/seed runs, with numerical failures recorded explicitly. |
| `python exp_4_cifar10/aggregate.py --suite all` | Numerical rows plus observed C3/C5 status | Summary that distinguishes complete, selected partial, failed and missing observations. |

To choose explicit directories:

```bash
python exp_4_cifar10/prepare_data.py --data-dir data/cifar10
python exp_4_cifar10/run.py --suite paper --device cuda \
  --data-dir data/cifar10 --output-dir results/cifar10
python exp_4_cifar10/aggregate.py --results-dir results/cifar10 \
  --output-dir results/cifar10/summary
```

The run wrapper executes cells sequentially. Inspect its exact commands without downloading data or starting training:

```bash
python exp_4_cifar10/run.py --suite paper --dry-run
```

Run one cell, for example C9 with seed 42:

```bash
python exp_4_cifar10/run.py --condition C9 --seed 42 \
  --device cuda --output-dir results/cifar10
```

Existing result files are not overwritten; choose a new output directory for a repeat. Numerical C3/C5 failures are allowed only with the explicit `--allow-expected-failures` option. Missing dependencies, unavailable CUDA and other execution errors remain failures and return a nonzero exit status.

## Exact configurations

The model has width 512, depth argument 8 (seven hidden square transformations), ReLU activation, dropout 0.05, trainable biases and no residual skips. The input/output dimensions are 3072 and 10. Every hidden square weight, including the C0 control, is initialized as a rank-160 Grassmann projector.

Float32 AdamW is used for 400 epochs, batch size 256, five warmup epochs and cosine learning-rate decay, with betas `(0.9, 0.999)` and epsilon `1e-8`. Gradient clipping is 1.0. Weight decay is zero on square weights/factors and biases, and 0.0005 on the rectangular input/output weights. The exact condition and selected seed matrix is encoded in `experiment.py` and expanded by `run.py`.

| ID | Hidden-weight rule | Learning rate | Factor rank | Selected numerical seeds | Reported best test % | Reported final test % |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| C0 | Dense AdamW | 0.001 | — | 11, 31, 42, 91, 137 | 58.60 ± 0.33 | 58.23 ± 0.45 |
| C1 | Symmetrized dense | 0.001 | — | 11, 31, 91, 137 | 57.89 ± 0.12 | 57.50 ± 0.16 |
| C2 | Full polar factor | 0.001 | — | 11, 31, 91, 137 | 61.58 ± 0.44 | 61.45 ± 0.37 |
| C3 | Rank-160 truncated SVD, free singular values | 0.001 | — | Failure control | — | — |
| C4 | Rank-160 partial isometry | 0.001 | — | 31, 42, 91, 137 | 66.15 ± 0.33 | 66.04 ± 0.28 |
| C5 | Rank-160 symmetric eigentruncation, free eigenvalues | 0.001 | — | Failure control | — | — |
| C6 | Rank-160 orthogonal projector | 0.001 | — | 11, 31, 42, 91, 137 | 66.95 ± 0.12 | 66.79 ± 0.14 |
| C7 | Symmetric free UVᵀ | 0.001 | 160 | 11, 31, 42, 91, 137 | 63.64 ± 0.24 | 63.41 ± 0.32 |
| C8 | Symmetric free UVᵀ | 0.002 | 160 | 11, 31, 42, 91, 137 | 63.39 ± 0.39 | 63.26 ± 0.39 |
| C9 | QR-projected QQᵀ | 0.001 | 160 | 11, 31, 42, 91, 137 | 66.90 ± 0.06 | 66.68 ± 0.15 |
| C10 | QR-projected QQᵀ | 0.002 | 160 | 11, 31, 42, 91, 137 | 66.67 ± 0.14 | 66.54 ± 0.16 |
| C11 | Symmetric free UVᵀ | 0.001 | 80 | 11, 31, 91, 137 | 63.25 ± 0.20 | 63.06 ± 0.32 |
| C12 | Symmetric free UVᵀ | 0.002 | 80 | 11, 31, 91, 137 | 63.59 ± 0.33 | 63.45 ± 0.31 |
| C13 | Free QQᵀ, no orthogonality projection | 0.002 | 160 | 7, 11, 31, 42, 91, 123, 137 | 63.42 ± 0.38 | 63.28 ± 0.34 |

C3/C5 use seeds 11, 31, 42, 91 and 137 in the separate failure-control suite. Their table entries report divergence rather than a numerical mean. The same failure need not occur at the same step on a different environment; saved records describe what actually occurred.

### Historical C4 convention

The published C4 row includes one seed observed through epoch 372. The main workflow runs every selected seed for 400 epochs and summarizes those complete runs; small numerical differences from the published row are expected. An optional `--paper-endpoints` argument retains the older observation convention for users who need that comparison, but it is not required for the main-result replication workflow.

## Data and evaluation

`prepare_data.py` downloads CIFAR-10 through torchvision and verifies the standard split of 50,000 training and 10,000 test images. Run it once before launching a parallel job array. Training also downloads the data automatically if it is absent.

Training transformations are RandomCrop(32, padding=4), RandomHorizontalFlip(0.5), tensor conversion and per-channel normalization with mean `(0.4914, 0.4822, 0.4465)` and standard deviation `(0.2470, 0.2435, 0.2616)`. Test transformations use tensor conversion and the same normalization. Training-loader order is shuffled; test-loader order is fixed. Accuracy is evaluated after every epoch. The training accuracy diagnostic uses the augmented training loader and therefore also consumes random draws.

For factor-parametrized conditions, the layer weight is derived before each minibatch forward pass. Epoch-end evaluation uses the weight from the final minibatch forward, without refreshing it after the final factor update. This evaluation convention is retained in the supplied implementation.

Each JSON contains configuration and environment metadata, run status, completed/scheduled epoch counts, and the per-epoch loss, accuracy and step/projection-norm histories. No model checkpoints or dataset copies are included in this repository.

Aggregation uses the arithmetic mean and **sample SD with denominator n−1**, selecting the seeds above. Missing seeds, unexpected extra seeds, invalid lengths, wrong configurations and unexpected failures are errors by default. `--allow-incomplete` writes an explicitly incomplete summary when investigating a subset; it does not silently certify a complete table.

The reported values above are reference outcomes from the paper, not embedded training outputs. Fresh training follows the supplied protocol, but GPU kernels, software versions and stochastic optimization can change individual values. This release does not promise bitwise reproduction.

## CPU smoke check

This command trains a width-16, depth-3 model for two epochs on small generated image tensors in **all fourteen conditions**. It downloads no data and does not reproduce Table 5 values.

```bash
python exp_4_cifar10/run.py --smoke --output-dir results/cifar10
python exp_4_cifar10/aggregate.py --smoke --results-dir results/cifar10
```

Smoke records are isolated under `results/cifar10/smoke/`, and their summaries are labeled as smoke results. Full CIFAR-10 training uses the CUDA default; `--device cpu` exists for portability but is not an efficient choice for the full matrix.

## SLURM array

`submit.sh` runs the 57 numerical cells as separate one-GPU tasks, with 12-hour allocations. From the repository root, after preparing data and activating the desired environment:

```bash
sbatch --partition=general exp_4_cifar10/submit.sh
```

Use the appropriate partition/account options for your cluster. Set `PYTHON`, `REPO_DIR`, `DATA_DIR` and `OUTPUT_DIR` in the submission environment when required. The launcher defaults to the submission directory as repository root and does not select a GPU model. Each task calls the same `run.py` configuration matrix with `--cell-index`; it does not use different experimental defaults.

Cite CIFAR-10's creators and the [dataset technical report](https://www.cs.toronto.edu/~kriz/cifar.html) when using these data.
