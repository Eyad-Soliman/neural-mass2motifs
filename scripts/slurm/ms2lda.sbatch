#!/bin/bash
#SBATCH --job-name=nmm-ms2lda
#SBATCH --partition=batch         # CPU job; TODO: confirm partition name
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=scripts/slurm/logs/%x-%j.out
# LDA with K=4096 on the full train fold is CPU-heavy; it belongs on the cluster.
module purge
module load anaconda/2024.10      # TODO: confirm module name
source activate ms2lda
cd "$SLURM_SUBMIT_DIR"; mkdir -p scripts/slurm/logs
python scripts/05_run_ms2lda.py --config "${1:-configs/default.yaml}"
