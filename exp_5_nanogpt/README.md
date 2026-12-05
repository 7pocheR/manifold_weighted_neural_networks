# nanoGPT: language-model comparisons

These scripts reproduce **Appendix C.5, Tables 7 and 8**, using six transformer layers, two heads, model width 384, context length 512, and the OpenWebText token streams prepared by [the data script](../data/README.md). Run commands from the repository root.

```bash
python data/prepare_openwebtext.py
python exp_5_nanogpt/run.py --suite all --dry-run
python exp_5_nanogpt/run.py --suite controls
python exp_5_nanogpt/run.py --suite low-rank
python exp_5_nanogpt/aggregate.py --suite all
```

| Suite | Paper result | Runs |
| --- | --- | --- |
| `controls` | Table 7: dense baseline and rank-128 Q/K and MLP controls | Seven conditions, seeds 42 and 123: 14 runs |
| `low-rank` | Table 8: Q/K and MLP rank comparisons | Fourteen rows, seeds 42, 123, 7, 1234: 56 runs |
| `all` | Tables 7 and 8 | 70 runs |

`configurations.json` contains the exact matrix, shared optimizer settings, and the paper's reference means and sample standard deviations. Condition names have these meanings:

| Condition | Modification |
| --- | --- |
| `B0` | Dense attention and MLP baseline |
| `G1q`, `G1u`, `G1lr` | Q/K factors: projected `QQᵀ`, free `QQᵀ`, and free `UVᵀ` |
| `G6A`, `G6Au`, `G6Alr` | Block MLP factors: projected `QQᵀ`, free `QQᵀ`, and free `UVᵀ` |

The driver uses CUDA and bf16 autocast, with fp32 polar projection and TF32 disabled. AdamW uses learning rate 0.0006, minimum learning rate 0.00006, 2,000 warmup steps, batch size 32, and eight gradient accumulation steps. The inclusive training loop performs **20,001 optimizer updates**. The final evaluation is at iteration 20,001; the nominal `max_iters=20000` setting is retained. Evaluation averages 100 validation batches. The paper reports about 9.5 hours per run on H100/H200/A100-class GPUs; the full suite is substantial and runs sequentially by default.

To run a single row and seed:

```bash
python exp_5_nanogpt/run.py --suite low-rank --condition G1q --rank 64 --seed 42
```

Use `--data-dir PATH` for existing `train.bin` and `val.bin`, and `--output-dir PATH` for run outputs. Separate condition/seed selections can run independently. Existing nonempty run directories require `--overwrite`.

Each run writes `metrics.json`, `provenance.json`, `stdout.log`, `run_status.json`, and a best-validation checkpoint under `results/nanogpt/<run-id>/`. The checkpoint reflects the best scheduled evaluation and need not be the final model. The aggregator reads the **final** validation cross-entropy in nats/token, calculates sample standard deviation with denominator `n−1`, and writes `summary.json` and `summary.csv`. It also preserves per-seed final constraint violations and reports their mean and maximum. Pass `--results-dir PATH` and optional `--output-dir PATH` for other locations. Missing required seeds cause an error; `--allow-incomplete` reports partial coverage explicitly.

Reference results include dense `B0` at **3.6831 ± 0.0079**, rank-64 `G1q` at **3.7074 ± 0.0108**, and rank-64 `G1lr` at **3.7053 ± 0.0142**. Reproduction should recover the comparisons within normal stochastic and hardware variation; exact decimal equality is not required.

For a small CPU check that requires no corpus:

```bash
python exp_5_nanogpt/run.py --smoke --output-dir results/nanogpt_smoke
python exp_5_nanogpt/aggregate.py --smoke --results-dir results/nanogpt_smoke
python shared/test_theory_fidelity.py --quick
```

The smoke command trains one tiny model for each of the seven conditions, using generated token IDs and a single update. Smoke files and summaries always use a `smoke/` subdirectory of the selected paths. Aggregation requires completed wrapper status; failed or interrupted runs count as missing. These outputs are not paper results. The GELU block-MLP experiments are empirical comparisons; the paper's universality results concern ReLU architectures.
