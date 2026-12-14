#!/bin/bash
#SBATCH --job-name=nmm-embed
#SBATCH --partition=gpu           # TODO: confirm partition name (gpu / preempt)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=scripts/slurm/logs/%x-%j.out
# Usage (from project root): sbatch scripts/slurm/embed.sbatch configs/default.yaml
source scripts/slurm/_env.sh
python scripts/02_embed_dreams.py --config "${1:-configs/default.yaml}"
