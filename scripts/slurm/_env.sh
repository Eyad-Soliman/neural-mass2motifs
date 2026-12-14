# Shared setup sourced by every sbatch script. Edit once for the Tufts HPC.
# Check module names with `module avail anaconda` / `module avail cuda` on the cluster.
module purge
module load anaconda/2024.10      # TODO: confirm the exact module name on Tufts HPC
source activate nmm               # created from environment.yml (see README)
cd "$SLURM_SUBMIT_DIR"            # submit from the project root
mkdir -p scripts/slurm/logs
export PYTHONUNBUFFERED=1
