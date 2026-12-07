#!/bin/bash
# One-time setup on Sol. From the repo root:
#   interactive -p htc -c 4 -t 30      # get a compute node first
#   bash slurm/setup_env.sh
# If the data download fails with a network error, type `exit` to return to the
# login node and run only:  module load mamba/latest && source activate slt && python scripts/download_data.py
set -e
module load mamba/latest
if ! mamba env list | grep -qE "^slt[[:space:]]"; then
  mamba create -y -n slt -c conda-forge python=3.12 numpy scipy scikit-learn pandas matplotlib
fi
source activate slt
python -c "import numpy, sklearn, pandas, matplotlib; print('environment ok')"
mkdir -p logs results/raw figures
python scripts/download_data.py
echo "number of tasks in the grid: $(python scripts/run_experiment.py --count)"
