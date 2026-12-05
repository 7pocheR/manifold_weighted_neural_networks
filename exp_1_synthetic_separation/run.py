"""Run the explicit synthetic experiment matrix for Appendix C.3."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
SUITES = ("initial", "sweep", "intervention", "factorial", "slices", "auxiliary", "paper", "all")


def argument_value(arguments, name, default=None):
    return arguments[arguments.index(name) + 1] if name in arguments else default


def set_argument(arguments, name, value):
    if name in arguments:
        arguments[arguments.index(name) + 1] = str(value)
    else:
        arguments.extend([name, str(value)])


def select_runs(suite="paper", seeds=None, conditions=None, smoke=False):
    runs = json.loads((HERE / "configurations.json").read_text())["runs"]
    if suite == "paper":
        runs = [r for r in runs if r["scope"] == "paper"]
    elif suite != "all":
        runs = [r for r in runs if r["suite"] == suite]
    if seeds:
        runs = [r for r in runs if r["seed"] in seeds]
    if conditions:
        runs = [r for r in runs if r["condition"] in conditions]
    if smoke:
        # Exercise every initial architecture and one representative of each
        # follow-up family; use full-reset factorial to cover all reset modules.
        selected = []
        seen = set()
        for run in runs:
            if run["suite"] == "factorial" and run["group"] != "fac_full":
                continue
            key = (run["suite"], run["condition"] if run["suite"] == "initial" else
                   ("depth" if run["group"].startswith("d") else "reinit") if run["suite"] == "auxiliary" else "sample")
            if key in seen:
                continue
            seen.add(key)
            args = list(run["args"])
            for flag, value in [("--width", 8), ("--depth", 2), ("--epochs", 3),
                                ("--n_train", 32), ("--n_test", 128)]:
                set_argument(args, flag, value)
            if "--intervention_epoch" in args:
                set_argument(args, "--intervention_epoch", 1)
            selected.append({**run, "args": args, "mode": "smoke"})
        runs = selected
    else:
        runs = [{**r, "args": list(r["args"]), "mode": "paper"} for r in runs]
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, default="paper")
    parser.add_argument("--output-dir", type=Path, default=Path("results/synthetic"))
    parser.add_argument("--seed", action="append", type=int, help="Restrict to a seed; repeat for multiple seeds.")
    parser.add_argument("--condition", action="append", choices=[f"T{i}" for i in range(1, 8)])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--run-index", type=int, help="Run one zero-based row of the selected matrix, for scheduler arrays.")
    parser.add_argument("--dry-run", action="store_true", help="Print exact commands without creating outputs or training.")
    parser.add_argument("--smoke", action="store_true", help="Tiny CPU-compatible checks, saved under output-dir/smoke/.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing selected result/status files.")
    args = parser.parse_args()
    runs = select_runs(args.suite, args.seed, args.condition, args.smoke)
    if args.run_index is not None:
        if args.run_index < 0 or args.run_index >= len(runs):
            parser.error(f"--run-index must lie in [0,{len(runs)-1}]")
        runs = [runs[args.run_index]]
    if not runs:
        parser.error("No configured runs match this selection.")
    output = args.output_dir.resolve() / ("smoke" if args.smoke else "paper")
    environment = dict(os.environ, PYTHONUNBUFFERED="1")
    if args.smoke:
        environment.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    failures = []
    for index, run in enumerate(runs):
        result = output / run["result"]
        command = [sys.executable, str(HERE / run["script"]), *run["args"],
                   "--output_dir", str(result.parent), "--device", args.device]
        print(f"[{index + 1}/{len(runs)}] {shlex.join(command)}", flush=True)
        if args.dry_run:
            continue
        status_path = result.with_suffix(".status.json")
        if (result.exists() or status_path.exists()) and not args.overwrite:
            raise SystemExit(f"Output exists: {result}; choose a different output directory or --overwrite.")
        result.parent.mkdir(parents=True, exist_ok=True)
        # Remove a stale metric before an explicitly requested rerun so a
        # failed child cannot leave an older result looking newly complete.
        if result.exists():
            result.unlink()
        start = time.monotonic()
        process = subprocess.run(command, env=environment, check=False)
        status = {"run_id": run["id"], "mode": run["mode"], "protocol": run["protocol"],
                  "command": command, "returncode": process.returncode,
                  "script_sha256": hashlib.sha256((HERE / run["script"]).read_bytes()).hexdigest(),
                  "python_version": sys.version,
                  "elapsed_seconds": time.monotonic() - start,
                  "result_file": result.name,
                  "status": "complete" if process.returncode == 0 and result.is_file() else "failed"}
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        if status["status"] != "complete":
            failures.append(run["id"])
    if failures:
        raise SystemExit("Failed runs: " + ", ".join(failures))
    if not args.dry_run:
        print(f"Finished {len(runs)} runs. Outputs: {output}")


if __name__ == "__main__":
    main()
