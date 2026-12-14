#!/bin/bash
#SBATCH --job-name=nmm-sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-8
#SBATCH --output=scripts/slurm/logs/%x-%A_%a.out
# Grid: k in {16,32,64} x seed in {0,1,2}. One array task per setting.
# Usage: sbatch scripts/slurm/sae_sweep_array.sbatch
source scripts/slurm/_env.sh
KS=(16 32 64); SEEDS=(0 1 2)
K=${KS[$((SLURM_ARRAY_TASK_ID / 3))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}
RUN="sae_4096_k${K}_s${SEED}"
python scripts/03_train_sae.py --config configs/default.yaml --set sae.k=$K seed=$SEED run_name=$RUN
python scripts/04_score_units.py --config configs/default.yaml --set seed=$SEED --run $RUN
