#!/bin/bash
# Many replace-one runs (1000 per configuration) for 14 configurations, to estimate the
# expectations in Theorem 3 reliably. Writes results/expectation_pairs.csv and
# results/expectation_summary.csv. Submit from the repo root on the login node with:
#   bash slurm/submit_cert.sh slurm/run_expect.sbatch
#SBATCH -J slt-expect
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 0-01:00:00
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
python scripts/run_expectation.py --workers "$SLURM_CPUS_PER_TASK"
echo "finished: $(date)"
