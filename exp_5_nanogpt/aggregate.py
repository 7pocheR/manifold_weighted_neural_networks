"""Aggregate final validation losses for Appendix C.5, Tables 7 and 8."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys

from run import CONFIG, ROOT, select_runs
from experiment_utils import run_is_complete


def collect(results_dir, document, runs, smoke=False):
    expected_end = 1 if smoke else 20001
    expected_steps = [1] if smoke else list(range(500, 20001, 500)) + [20001]
    known = {r['id'] for r in document['runs']}
    unknown = [p.parent.name for p in results_dir.glob('*/metrics.json') if p.parent.name not in known]
    if unknown:
        raise ValueError(f'Unexpected run directories: {unknown}')
    present, missing = [], []
    for run in runs:
        directory = results_dir / run['id']
        metric_path = directory / 'metrics.json'
        prov_path = directory / 'provenance.json'
        if not metric_path.exists() or not prov_path.exists() or not run_is_complete(directory):
            missing.append(run['id'])
            continue
        metrics = json.loads(metric_path.read_text())
        provenance = json.loads(prov_path.read_text())
        args = provenance['args']
        expected = dict(document['common'], condition=run['condition'], seed=run['seed'],
                        qk_rank=run['qk_rank'], ffn_rank=run['ffn_rank'])
        if smoke:
            expected.update(n_layer=1, n_head=2, d_model=16, block_size=8, vocab_size=64,
                            batch_size=2, grad_accum_steps=1, max_iters=0, warmup_iters=1,
                            eval_interval=1, eval_iters=1, log_interval=1, save_checkpoint=False)
            expected['qk_rank'] = 2 if run['qk_rank'] is not None else None
            expected['ffn_rank'] = 2 if run['ffn_rank'] is not None else None
        for key, value in expected.items():
            if key in {'device', 'dtype'}:
                continue
            if args.get(key) != value:
                raise ValueError(f'{run["id"]}: wrong {key}: {args.get(key)!r}, expected {value!r}')
        for key in ['n_layer', 'n_head', 'd_model', 'block_size', 'vocab_size']:
            if provenance['config'].get(key) != expected[key]:
                raise ValueError(f'{run["id"]}: resolved model has wrong {key}')
        if [m['iter'] for m in metrics] != expected_steps:
            raise ValueError(f'{run["id"]}: incomplete/wrong evaluation endpoints; expected final {expected_end}')
        if not all(math.isfinite(float(m['val_loss'])) for m in metrics):
            raise ValueError(f'{run["id"]}: non-finite validation loss')
        present.append(dict(run, val_loss=float(metrics[-1]['val_loss']),
                            final_stiefel_violation=float(metrics[-1]['stiefel']),
                            final_iteration=metrics[-1]['iter'], device=provenance['device'], dtype=provenance['dtype']))
    rows = []
    keys = list(dict.fromkeys((r['table'], r['condition'], r['rank']) for r in runs))
    for table, condition, rank in keys:
        selected = [r for r in runs if (r['table'], r['condition'], r['rank']) == (table, condition, rank)]
        values = [r for r in present if (r['table'], r['condition'], r['rank']) == (table, condition, rank)]
        losses = [r['val_loss'] for r in values]
        rows.append({'table': table, 'condition': condition, 'rank': rank,
                     'expected_seeds': [r['seed'] for r in selected], 'available_seeds': [r['seed'] for r in values],
                     'status': 'complete' if len(values) == len(selected) else 'partial',
                     'n': len(values), 'mean': statistics.mean(losses) if losses else None,
                     'sample_sd': statistics.stdev(losses) if len(losses) > 1 else None,
                     'mean_final_stiefel_violation': statistics.mean(r['final_stiefel_violation'] for r in values) if values else None,
                     'max_final_stiefel_violation': max((r['final_stiefel_violation'] for r in values), default=None)})
    return {'mode': 'smoke' if smoke else 'paper', 'final_iteration': expected_end,
            'missing_runs': missing, 'rows': rows, 'per_seed': present}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results/nanogpt')
    parser.add_argument('--output-dir', type=Path, help='Summary directory; defaults to results-dir')
    parser.add_argument('--suite', choices=['controls', 'low-rank', 'all'], default='all')
    parser.add_argument('--allow-incomplete', action='store_true', help='Report missing runs explicitly; invalid present records still fail')
    parser.add_argument('--smoke', action='store_true', help='Summarize the tiny seven-family driver checks, not paper results')
    args = parser.parse_args()
    if args.smoke:
        args.results_dir = args.results_dir / 'smoke'
        if args.output_dir:
            args.output_dir = args.output_dir / 'smoke'
    document = json.loads(CONFIG.read_text())
    runs = select_runs(document, args.suite, smoke=args.smoke)
    try:
        summary = collect(args.results_dir, document, runs, args.smoke)
    except (ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    if summary['missing_runs'] and not args.allow_incomplete:
        parser.error(f'{len(summary["missing_runs"])} required runs are missing; use --allow-incomplete to inspect partial coverage')
    output_dir = args.output_dir or args.results_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (output_dir / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary['rows'][0]))
        writer.writeheader()
        writer.writerows(summary['rows'])
    for row in summary['rows']:
        mean = 'missing' if row['mean'] is None else f'{row["mean"]:.4f}'
        sd = 'NA' if row['sample_sd'] is None else f'{row["sample_sd"]:.4f}'
        print(f'Table {row["table"]}: {row["condition"]} k={row["rank"]} n={row["n"]} {mean} +/- {sd} [{row["status"]}]')
    print(f'Wrote {output_dir / "summary.json"} and summary.csv')


if __name__ == '__main__':
    main()
