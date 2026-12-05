#!/usr/bin/env bash
#SBATCH --job-name=mwnn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-%j.out

# Submit from the repository root. Select a partition/GPU type with sbatch
# options appropriate to your cluster, and activate your Python environment
# before submission. Pass one experiment command, normally one condition/seed.
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "${MWNN_ROOT:-${SLURM_SUBMIT_DIR:-.}}"
if [[ $# -eq 0 ]]; then
    echo "Usage: sbatch slurm/run_experiment.sh exp_*/run.py [arguments]" >&2
    exit 2
fi
exec "${PYTHON:-python}" "$@"
