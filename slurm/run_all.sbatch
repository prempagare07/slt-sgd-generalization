#!/bin/bash
# Fallback: the whole grid in ONE job (serial). Use this if the job array is slow to schedule.
# Submit from the repo root:  sbatch slurm/run_all.sbatch
#SBATCH -J slt-all
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 0-03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=%u@asu.edu

module load mamba/latest
source activate slt
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/run_experiment.py --all
python scripts/aggregate.py
python scripts/make_plots.py
