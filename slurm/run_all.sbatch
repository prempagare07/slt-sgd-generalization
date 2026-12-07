#!/bin/bash
# Step 2 (compute node, htc partition): run the whole grid in parallel on one node,
# then aggregate the results and make the figures. One job, so it stays within the
# 2-running / 10-queued limit of class accounts as well as research accounts.
# Submitted by slurm/submit.sh after the setup job succeeds; can also be run alone with:
#   sbatch slurm/run_all.sbatch
#SBATCH -J slt-run
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 0-02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=%u@asu.edu

set -e
cd "$SLURM_SUBMIT_DIR"
module load mamba/latest
source activate slt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "node: $(hostname)  cores: $SLURM_CPUS_PER_TASK  start: $(date)"
python scripts/run_experiment.py --all --workers "$SLURM_CPUS_PER_TASK"
python scripts/aggregate.py
python scripts/make_plots.py
echo "finished: $(date)"
