#!/bin/bash
# Step 1 (compute node, lightwork partition): build the Python environment and download the data.
# Research Computing asks that mamba environments are built on the lightwork partition, not on login nodes.
# Submitted by slurm/submit.sh; can also be run alone with:  sbatch slurm/setup_env.sbatch
#SBATCH -J slt-setup
#SBATCH -p lightwork
#SBATCH -q public
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 0-01:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=%u@asu.edu

set -e
cd "$SLURM_SUBMIT_DIR"
module load mamba/latest
if ! mamba env list | grep -qE "^slt[[:space:]]"; then
  mamba create -y -n slt -c conda-forge python=3.12 numpy scipy scikit-learn pandas matplotlib
fi
source activate slt
python -c "import numpy, sklearn, pandas, matplotlib; print('environment ok:', numpy.__version__, sklearn.__version__)"

if [ -f data/mnist35.npz ] && [ -f data/adult.npz ]; then
  echo "datasets already present"
else
  python scripts/download_data.py
fi
echo "tasks in the grid: $(python scripts/run_experiment.py --count)"
