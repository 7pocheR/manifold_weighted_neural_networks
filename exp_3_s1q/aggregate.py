"""Aggregate first/last fifty minibatch losses for S1q, Appendix C.6."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from run import CONFIG, ROOT, select_runs
from experiment_utils import run_is_complete


def collect(results_dir, document, runs, smoke=False):
    known = {r['id'] for r in document['runs']}
    unknown = [p.parent.name for p in results_dir.glob('*/result.json') if p.parent.name not in known]
    if unknown:
        raise ValueError(f'Unexpected run directories: {unknown}')
    records, missing = [], []
    for run in runs:
        path = results_dir / run['id'] / 'result.json'
        if not path.exists() or not run_is_complete(path.parent):
            missing.append(run['id'])
            continue
        result = json.loads(path.read_text())
        expected = dict(run['config'])
        if smoke:
            expected.update(iters=2, batch=8, n_atoms=2, log_every=1, smooth_window=1)
        for key, value in expected.items():
            if key == 'device':
                continue
            if result['config'].get(key) != value:
                raise ValueError(f'{run["id"]}: wrong {key}: {result["config"].get(key)!r}, expected {value!r}')
        losses = result['loss_curve']
        if len(losses) != expected['iters'] or not all(math.isfinite(float(x)) for x in losses):
            raise ValueError(f'{run["id"]}: incomplete or non-finite trajectory')
        window = expected['smooth_window']
        initial = statistics.mean(losses[:window])
        final = statistics.mean(losses[-window:])
        reduction = 100 * (initial - final) / max(initial, 1e-12)
        for key, value in [('smoothed_init', initial), ('smoothed_final', final), ('rel_drop_pct', reduction)]:
            if not math.isclose(result['final_metrics'][key], value, rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(f'{run["id"]}: saved {key} disagrees with losses')
        records.append({'id': run['id'], 'suite': run['suite'], 'seed': expected['seed'],
                        'rank': expected['rank'], 'family': expected['family'],
                        'gate_init_s': expected['gate_init_s'], 'gate_init_t': expected['gate_init_t'],
                        'n_atoms': expected['n_atoms'], 'iters': expected['iters'],
                        'polar_precision': expected['polar_precision'], 'initial_mse': initial,
                        'final_mse': final, 'relative_drop_pct': reduction,
                        'stiefel_final': result['final_metrics']['stiefel_final']})
    summaries = {}
    for suite in ['primary', 'tuned']:
        expected_runs = [r for r in runs if r['suite'] == suite]
        rows = [r for r in records if r['suite'] == suite]
        if not expected_runs:
            continue
        summaries[suite] = {'n': len(rows), 'expected_n': len(expected_runs),
                            'status': 'complete' if len(rows) == len(expected_runs) else 'partial',
                            'mean_final_mse': statistics.mean(r['final_mse'] for r in rows) if rows else None,
                            'mean_relative_drop_pct': statistics.mean(r['relative_drop_pct'] for r in rows) if rows else None,
                            'sample_sd_final_mse': statistics.stdev(r['final_mse'] for r in rows) if len(rows) > 1 else None}
    high = [r for r in records if r['family'] == 'grassmann_qqt' and r['rank'] == 4 and r['gate_init_s'] == 1.0]
    low = [r for r in records if r['family'] == 'grassmann_qqt' and r['rank'] == 4 and r['gate_init_s'] == 0.1]
    ratio = high[0]['initial_mse'] / low[0]['initial_mse'] if len(high) == len(low) == 1 else None
    return {'mode': 'smoke' if smoke else 'paper', 'missing_runs': missing,
            'summaries': summaries, 'rank4_initial_mse_ratio': ratio, 'per_seed': records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results/s1q')
    parser.add_argument('--output-dir', type=Path, help='Summary directory; defaults to results-dir')
    parser.add_argument('--suite', choices=['paper', 'primary', 'tuned', 'calibration', 'all'], default='paper')
    parser.add_argument('--allow-incomplete', action='store_true')
    parser.add_argument('--smoke', action='store_true')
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
    with (output_dir / 'per_seed.csv').open('w', newline='') as stream:
        fields = list(summary['per_seed'][0]) if summary['per_seed'] else ['id', 'suite', 'seed', 'final_mse']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary['per_seed'])
    print(json.dumps(summary['summaries'], indent=2))
    print(f'Rank-4 initial-loss ratio: {summary["rank4_initial_mse_ratio"]}')
    print(f'Wrote {output_dir / "summary.json"} and per_seed.csv')


if __name__ == '__main__':
    main()
