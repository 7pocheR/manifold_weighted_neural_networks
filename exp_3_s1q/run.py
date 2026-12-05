"""Run the augmented-width S1q regression experiment in Appendix C.6."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'shared'))
from experiment_utils import cli_arguments, execute
CONFIG = Path(__file__).with_name('configurations.json')


def select_runs(document, suite='paper', seeds=None, ids=None, smoke=False):
    runs = [r for r in document['runs'] if suite == 'all' or
            (suite == 'paper' and r['paper_required']) or r['suite'] == suite]
    runs = [r for r in runs if (not seeds or r['config']['seed'] in seeds) and (not ids or r['id'] in ids)]
    if smoke:
        # Primary and tuned atom behavior, with each selected precision retained.
        seen = set()
        key = lambda r: (r['suite'], r['config']['family'], r['config']['polar_precision'])
        runs = [r for r in runs if not (key(r) in seen or seen.add(key(r)))]
    return runs


def configuration(run, args):
    cfg = dict(run['config'])
    cfg['device'] = args.device
    cfg['out'] = str(args.output_dir.resolve() / run['id'] / 'result.json')
    for key, option in [('use_outer_gate', 'no_outer_gate'), ('use_inner_gate', 'no_inner_gate'), ('use_bias', 'no_bias')]:
        cfg[option] = not cfg.pop(key)
    if args.smoke:
        cfg.update(iters=2, batch=8, n_atoms=2, log_every=1, smooth_window=1, device='cpu')
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=['paper', 'primary', 'tuned', 'calibration', 'all'], default='paper')
    parser.add_argument('--seed', type=int, nargs='+')
    parser.add_argument('--run-id', nargs='+')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/s1q')
    parser.add_argument('--device', default='cpu', choices=['cuda', 'cpu', 'auto'])
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Two-update CPU runs with two atoms and batch size eight')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        args.output_dir = args.output_dir / 'smoke'
    document = json.loads(CONFIG.read_text())
    runs = select_runs(document, args.suite, args.seed, args.run_id, args.smoke)
    if not runs:
        parser.error('No configuration matches the requested selection')
    for run in runs:
        cfg = configuration(run, args)
        command = [sys.executable, str(ROOT / 'shared/train_state_map_synthetic.py')] + cli_arguments(cfg, {'no_outer_gate', 'no_inner_gate', 'no_bias'})
        execute(command, args.output_dir.resolve() / run['id'], dry_run=args.dry_run, overwrite=args.overwrite)
    print(f'{len(runs)} configuration(s) {"listed" if args.dry_run else "completed"}.')


if __name__ == '__main__':
    main()
