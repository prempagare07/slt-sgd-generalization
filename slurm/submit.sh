#!/bin/bash
# Run this on the Sol LOGIN node from the repo root:  bash slurm/submit.sh
# It only submits jobs; all computation happens on compute nodes:
#   1. slt-setup  (lightwork partition): Python environment + dataset download
#   2. slt-run    (htc partition, 16 cores): all 224 configurations, aggregation, figures
# Job 2 starts automatically only if job 1 finishes successfully.
set -e
cd "$(dirname "$0")/.."
mkdir -p logs results/raw figures
SETUP=$(sbatch --parsable slurm/setup_env.sbatch)
RUN=$(sbatch --parsable --dependency=afterok:"$SETUP" slurm/run_all.sbatch)
echo "submitted setup job $SETUP and run job $RUN (starts after $SETUP succeeds)"
echo "check progress:  squeue -u \$USER     logs:  ls logs/"
