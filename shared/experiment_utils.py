"""Small standard-library helpers for reproducible experiment commands."""
from __future__ import annotations
import json
import os
from pathlib import Path
import shlex
import subprocess


def cli_arguments(config: dict, boolean_flags=()) -> list[str]:
    args = []
    for key, value in config.items():
        if value is None:
            continue
        option = '--' + key.replace('_', '-')
        if key in boolean_flags:
            if value:
                args.append(option)
        else:
            args += [option, str(value)]
    return args


def execute(command: list[str], directory: Path, *, dry_run: bool, overwrite: bool) -> None:
    print(shlex.join(command), flush=True)
    if dry_run:
        return
    if directory.exists() and any(directory.iterdir()) and not overwrite:
        raise FileExistsError(f'{directory} is not empty; use --overwrite to rerun it')
    directory.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for name in ['result.json', 'metrics.json', 'provenance.json', 'ckpt.pt']:
            (directory / name).unlink(missing_ok=True)
    status_path = directory / 'run_status.json'
    status_path.write_text(json.dumps({'command': command, 'returncode': None,
                                       'status': 'running'}, indent=2) + '\n')
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    with (directory / 'stdout.log').open('w') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    status_path.write_text(json.dumps({
        'command': command, 'returncode': result.returncode,
        'status': 'complete' if result.returncode == 0 else 'failed',
    }, indent=2) + '\n')
    if result.returncode:
        raise RuntimeError(f'Run failed with exit {result.returncode}; see {directory / "stdout.log"}')


def run_is_complete(directory: Path) -> bool:
    path = directory / 'run_status.json'
    if not path.is_file():
        return False
    status = json.loads(path.read_text())
    return status.get('status') == 'complete' and status.get('returncode') == 0
