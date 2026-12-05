#!/usr/bin/env bash
#SBATCH --job-name=mwnn-cifar10
#SBATCH --array=0-56
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=mwnn-cifar10-%A_%a.log

# Activate the desired Python environment before sbatch; configure partition and
# account with sbatch options appropriate to the target cluster.
set -euo pipefail
export PYTHONUNBUFFERED=1
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "$REPO_DIR"
"${PYTHON:-python3}" exp_4_cifar10/run.py --suite paper \
  --cell-index "${SLURM_ARRAY_TASK_ID:?This launcher requires a SLURM array task}" \
  --device cuda --data-dir "${DATA_DIR:-data/cifar10}" \
  --output-dir "${OUTPUT_DIR:-results/cifar10}"
