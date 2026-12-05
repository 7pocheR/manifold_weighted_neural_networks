# S1q: augmented-width regression

This experiment reproduces the synthetic diagnostic in **Appendix C.6**. Run commands from the repository root after installing its requirements.

```bash
python exp_3_s1q/run.py --suite paper --dry-run
python exp_3_s1q/run.py --suite paper
python exp_3_s1q/aggregate.py --suite paper
```

The `paper` suite contains eight runs: three primary seeds, three seeds with the selected scalar multiplier initialization, and two rank-4 calibration runs. The driver runs them sequentially on CPU. Each primary run uses 5,000 updates, batch size 256, AdamW learning rate 0.001, zero weight decay, input dimension 3, augmented width 5, 16 atoms, and rank 2. The paper reports about 2–3 minutes per primary seed. `--device cuda` selects a GPU.

| Suite | Result in Appendix C.6 | Paper reference |
| --- | --- | --- |
| `primary` | Rank 2, initial scalar multipliers `(s,t)=(1,1)`, seeds 0, 1, 2 | Mean final MSE 0.0998; mean reduction 99.25% |
| `tuned` | Rank 2, initial scalar multipliers `(s,t)=(0.1,1)`, seeds 0, 1, 2 | Mean final MSE 0.0183 |
| `paper` | Both groups above and the rank-4 initialization comparison | Initial-loss ratio approximately 500,000 |
| `calibration` | 18 auxiliary rank, depth, initialization, and precision comparisons | Supports the initialization comparison; individual rows are not all reported |
| `all` | All 24 configurations | Includes the paper suite and auxiliary comparisons |

`configurations.json` specifies every run. For one primary run, use `python exp_3_s1q/run.py --suite primary --seed 0`. Select an individual auxiliary configuration with `--run-id` and its ID from that file. `--output-dir PATH` changes the output location; existing nonempty run directories require `--overwrite`.

Each run writes `result.json`, `stdout.log`, and `run_status.json` under `results/s1q/<run-id>/`. Aggregation produces `summary.json` and `per_seed.csv`. Pass `--results-dir PATH` to read another location and optionally `--output-dir PATH` to write summaries elsewhere. Missing required runs cause an error; `--allow-incomplete` produces explicitly partial summaries.

MSE means the minibatch training loss: the initial and final values average the first and last 50 losses. They are not held-out test errors. The ratio compares these initial means for rank 4 with `s=1` versus `s=0.1`, at `t=1`. Polar projection computes the thin SVD and its matrix product in fp64, then copies the result back into fp32 parameters. This follows the precision specified in the paper; the saved configuration records the precision. The auxiliary fp32 comparison explicitly uses fp32. Numerical results may vary with the PyTorch build and hardware.

For a bounded execution check:

```bash
python exp_3_s1q/run.py --smoke --output-dir results/s1q_smoke
python exp_3_s1q/aggregate.py --smoke --results-dir results/s1q_smoke
python shared/test_polar_precision.py
```

The smoke command uses two updates, two atoms, and batch size eight for three representative configurations. Smoke run files and summaries always use a `smoke/` subdirectory of the selected paths, keeping them separate from full runs. Its values are execution checks, not paper results. Aggregation requires completed wrapper status; failed or interrupted runs count as missing.
