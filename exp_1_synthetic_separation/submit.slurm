#!/bin/bash
#SBATCH --job-name=mwnn-synthetic
#SBATCH --array=0-59
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=12:00:00
#SBATCH --output=synthetic-%A_%a.out

set -euo pipefail
export PYTHONUNBUFFERED=1
# Submit from the repository root, after activating the desired environment:
# sbatch exp_1_synthetic_separation/submit.slurm
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR}}"
cd "$REPO_ROOT"
python exp_1_synthetic_separation/run.py --suite paper \
  --run-index "$SLURM_ARRAY_TASK_ID" --device cuda \
  --output-dir "${RESULTS_DIR:-results/synthetic}"
