#!/bin/bash
# Full sweep as a job array: one grid configuration (5 seeds) per task.
# Submit from the repo root:  sbatch slurm/sweep.sbatch
#SBATCH -J slt-sweep
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 0-00:30:00
#SBATCH --array=0-223
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=%u@asu.edu

module load mamba/latest
source activate slt
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/run_experiment.py --task-id "$SLURM_ARRAY_TASK_ID"
