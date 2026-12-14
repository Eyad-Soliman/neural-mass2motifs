#!/bin/bash
#SBATCH --job-name=nmm-sae
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=scripts/slurm/logs/%x-%j.out
# Usage: sbatch scripts/slurm/train_sae.sbatch configs/default.yaml [extra --set overrides]
source scripts/slurm/_env.sh
CFG="${1:-configs/default.yaml}"; shift || true
python scripts/03_train_sae.py --config "$CFG" --set "$@"
python scripts/04_score_units.py --config "$CFG" --run "$(python -c "from nmm.config import load_config; import sys; print(load_config('$CFG', sys.argv[1:])['run_name'])" "$@")"
