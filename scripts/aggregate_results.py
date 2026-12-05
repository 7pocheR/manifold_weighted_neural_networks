"""Summarize generated experiment outputs using each experiment's metric rules."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/summary"))
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Report missing runs explicitly instead of requiring every cell.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    inputs = args.results_dir.resolve()
    outputs = args.output_dir.resolve()
    failed = []
    for directory, name in [
        ("exp_1_synthetic_separation", "synthetic"),
        ("exp_3_s1q", "s1q"),
        ("exp_4_cifar10", "cifar10"),
        ("exp_5_nanogpt", "nanogpt"),
    ]:
        command = [sys.executable, str(root / directory / "aggregate.py"),
                   "--results-dir", str(inputs / name),
                   "--output-dir", str(outputs / name)]
        if args.allow_incomplete:
            command.append("--allow-incomplete")
        print(f"Summarizing {name}", flush=True)
        result = subprocess.run(command, cwd=root, check=False)
        if result.returncode:
            failed.append(name)
    if failed:
        print("Aggregation failed for: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
