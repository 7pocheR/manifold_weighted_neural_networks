#!/usr/bin/env python3
"""Run the selected CIFAR-10 Table 5 configurations."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from experiment import CONDITIONS, cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["paper", "failures", "all"], default="paper")
    parser.add_argument("--condition", nargs="+", choices=list(CONDITIONS))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cell-index", type=int, help="Zero-based index after suite/condition/seed selection; useful for job arrays.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--data-dir", default="data/cifar10")
    parser.add_argument("--output-dir", default="results/cifar10")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--paper-endpoints", action="store_true", help="Explicitly stop the new C4/seed42 replication at372, retaining the400-epoch schedule.")
    parser.add_argument("--smoke", action="store_true", help="Tiny generated-image checks for all selected conditions; no data download.")
    parser.add_argument("--allow-expected-failures", action="store_true", help="Continue and allow only numerical C3/C5 failures; other failures remain fatal.")
    args = parser.parse_args()
    selected = cells(args.suite, args.condition, args.seed, args.smoke, args.paper_endpoints)
    if args.cell_index is not None:
        if not 0 <= args.cell_index < len(selected):
            parser.error("cell-index is outside the selected matrix")
        selected = [selected[args.cell_index]]
    if not selected:
        parser.error("No selected cells: check suite, condition and seed (smoke uses seed 0).")
    script = Path(__file__).resolve().with_name("train.py")
    out = Path(args.output_dir).expanduser().resolve()
    if args.smoke:
        out = out / "smoke"
    device = args.device or ("cpu" if args.smoke else "cuda")
    tasks = []
    for cell in selected:
        cmd = [sys.executable, str(script)]
        for key, value in cell["arguments"].items():
            cmd += ["--" + key.replace("_", "-"), str(value)]
        record = out / f"{cell['condition']}_seed{cell['seed']}.json"
        cmd += ["--device", device, "--data-dir", str(Path(args.data_dir).expanduser().resolve()), "--output", str(record)]
        if args.smoke:
            cmd += ["--smoke", "--threads", "2"]
        task = dict(cell, command=cmd, result_path=str(record))
        tasks.append(task)
        print(shlex.join(cmd), flush=True)
    if args.dry_run:
        print(f"Selected {len(tasks)} cells; no process started.")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    executions = []
    for task in tasks:
        result_path = Path(task["result_path"])
        # Refuse to overwrite prior observations, including an earlier failed run.
        if result_path.exists():
            print(f"Refusing to overwrite {result_path}; choose a fresh output directory.", file=sys.stderr)
            return 2
        log = result_path.with_suffix(".log")
        with log.open("w") as stream:
            run = subprocess.run(task["command"], stdout=stream, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, PYTHONUNBUFFERED="1"))
        execution = dict(task, exit_code=run.returncode, log_path=str(log))
        allow = False
        if run.returncode and result_path.exists():
            record = json.loads(result_path.read_text())
            allow = (args.allow_expected_failures and not args.smoke and task["failure_control"]
                     and record.get("error", {}).get("type") in ["FloatingPointError", "_LinAlgError", "LinAlgError"])
        execution["accepted_expected_numerical_failure"] = allow
        executions.append(execution)
        result_path.with_suffix(".execution.json").write_text(json.dumps(execution, indent=2) + "\n")
        print(f"{task['condition']} seed {task['seed']}: exit {run.returncode}; {log}", flush=True)
        if run.returncode and not allow:
            return run.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
