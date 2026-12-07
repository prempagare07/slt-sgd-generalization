#!/bin/bash
# Re-runs the full grid with the contraction certificate of Theorem 3 recorded in every
# replace-one run, into results/raw_v2 (the original results/raw is left untouched),
# then rebuilds results/summary.csv and the figures. Uses the existing "slt" environment.
# Submit from the repo root on the login node with:  bash slurm/submit_cert.sh
#SBATCH -J slt-cert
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
python scripts/run_experiment.py --all --workers "$SLURM_CPUS_PER_TASK" --out results/raw_v2
python scripts/aggregate.py --raw results/raw_v2
python scripts/make_plots.py
echo "finished: $(date)"
