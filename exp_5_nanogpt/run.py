"""Run the two nanoGPT panels in Appendix C.5, Tables 7 and 8."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'shared'))
from experiment_utils import cli_arguments, execute

CONFIG = Path(__file__).with_name('configurations.json')
BOOLS = {'compile', 'no_compile', 'save_checkpoint', 'no_bias', 'no_inner_gate', 'no_outer_gate', 'no_decay_lr'}


def select_runs(document, suite='all', conditions=None, ranks=None, seeds=None, smoke=False):
    runs = [r for r in document['runs'] if suite == 'all' or r['suite'] == suite]
    runs = [r for r in runs if (not conditions or r['condition'] in conditions)
            and (not ranks or r['rank'] in ranks) and (not seeds or r['seed'] in seeds)]
    if smoke:
        # One small driver run per selected family; no paper result is implied.
        seen = set()
        runs = [r for r in runs if not (r['condition'] in seen or seen.add(r['condition']))]
    return runs


def configuration(document, run, args):
    config = dict(document['common'])
    config.update(condition=run['condition'], seed=run['seed'], qk_rank=run['qk_rank'], ffn_rank=run['ffn_rank'],
                  data_dir=str(args.data_dir.resolve()), out_dir=str(args.output_dir.resolve() / run['id']), device=args.device)
    if args.smoke:
        config.update(n_layer=1, n_head=2, d_model=16, block_size=8, vocab_size=64,
                      batch_size=2, grad_accum_steps=1, max_iters=0, warmup_iters=1,
                      eval_interval=1, eval_iters=1, log_interval=1,
                      dtype='float32', device='cpu', save_checkpoint=False)
        config['qk_rank'] = 2 if run['qk_rank'] is not None else None
        config['ffn_rank'] = 2 if run['ffn_rank'] is not None else None
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=['controls', 'low-rank', 'all'], default='all')
    parser.add_argument('--condition', nargs='+', help='Restrict to B0, G1q, G1u, G1lr, G6A, G6Au or G6Alr')
    parser.add_argument('--rank', type=int, nargs='+')
    parser.add_argument('--seed', type=int, nargs='+')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/openwebtext')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/nanogpt')
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--dry-run', action='store_true', help='Print exact commands without running or writing files')
    parser.add_argument('--smoke', action='store_true', help='Tiny CPU jobs on generated tokens, one per selected model family')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        args.output_dir = args.output_dir / 'smoke'
    document = json.loads(CONFIG.read_text())
    runs = select_runs(document, args.suite, args.condition, args.rank, args.seed, args.smoke)
    if not runs:
        parser.error('No configuration matches the requested selection')
    if args.smoke:
        args.data_dir = args.output_dir / '_smoke_data'
        if not args.dry_run:
            import numpy as np
            args.data_dir.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(2026)
            for split in ['train', 'val']:
                rng.integers(0, 64, 256, dtype=np.uint16).tofile(args.data_dir / f'{split}.bin')
    elif not args.dry_run:
        for split in ['train', 'val']:
            path = args.data_dir / f'{split}.bin'
            if not path.is_file():
                parser.error(f'Missing {path}; run data/prepare_openwebtext.py first')
    for run in runs:
        cfg = configuration(document, run, args)
        command = [sys.executable, str(ROOT / 'shared/train_theory_faithful_gpt.py')] + cli_arguments(cfg, BOOLS)
        execute(command, args.output_dir.resolve() / run['id'], dry_run=args.dry_run, overwrite=args.overwrite)
    print(f'{len(runs)} configuration(s) {"listed" if args.dry_run else "completed"}.')


if __name__ == '__main__':
    main()
