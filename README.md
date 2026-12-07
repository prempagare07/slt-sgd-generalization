# Do generalization bounds track the generalization gap of SGD-trained linear classifiers?

CSE 598 Statistical Learning Theory, Fall 2026, course project (Prem Mahendra Pagare, solo).

## Question

The course gives two ways to bound the risk of a learned classifier:

1. **Rademacher bound** (uniform over the class). For a 1-Lipschitz loss and
   F = {x ↦ wᵀx : ‖w‖₂ ≤ B}, with probability ≥ 1 − δ, for every f ∈ F:
   R(f) ≤ R̂ₙ(f) + 2·(B/n)·√(Σᵢ‖xᵢ‖²) + √(log(1/δ)/(2n)).
2. **Algorithmic stability of SGD** (only the model SGD returns). For a convex, 1-Lipschitz,
   β-smooth loss and step sizes αₜ ≤ 2/β (Hardt, Recht & Singer, ICML 2016):
   |E[R − R̂ₙ]| ≤ (2/n)·Σₜ αₜ.

We train linear classifiers with **projected SGD** and check whether each bound follows the
measured gap between test and training loss as n, epochs, step size and B change.

## Setup

| Item | Choice |
|---|---|
| Model | f(x) = wᵀx, ‖w‖₂ ≤ B (bias as a constant feature) |
| Optimizer | projected SGD, w ← Proj_B(w − αₜ ∇ℓ), sampling with replacement |
| Loss | smoothed hinge, width h = 0.5: convex, 1-Lipschitz, (1/h)-smooth |
| Data | MNIST digit 3 vs 5; UCI Adult (income > 50K); every x scaled to ‖x‖₂ = 1 |
| Test set | 4,000 held-out examples per seed |
| Grid | n ∈ {250, …, 8000}, epochs ∈ {1, 5, 20}, steps {const 0.1, 0.5/√t}, B ∈ {1, 5, 25}, 5 seeds |
| Extension | delayed gradients (simulated asynchronous SGD), delay τ ∈ {0, 1, 4, 16, 64} |
| Measured | train/test loss and 0-1 error, both bounds, Monte Carlo empirical Rademacher complexity, replace-one-sample stability ‖w − w′‖ |

The course's Theorem 1 assumes the loss lies in [0, 1]. Our loss lies in [0, 1 + B], so
`summary.csv` reports both the course form and a range-corrected form
(confidence term multiplied by 1 + B).

## Layout

```
slt/data.py           datasets, normalization, train/test split
slt/sgd.py            smoothed hinge loss, projected SGD with optional delay
slt/bounds.py         Rademacher (closed form + Monte Carlo) and stability bounds
slt/experiment.py     the grid (224 configurations) and the per-configuration runner
scripts/download_data.py   one-time data download (needs internet)
scripts/run_experiment.py  run one task (--task-id), all tasks (--all), or count (--count)
scripts/aggregate.py       results/raw/*.csv -> results/all_runs.csv, results/summary.csv
scripts/make_plots.py      results/summary.csv -> figures/*.png, *.pdf
slurm/setup_env.sh    one-time Sol setup (environment + data)
slurm/sweep.sbatch    job array, one configuration per task (224 tasks)
slurm/run_all.sbatch  fallback: everything in one job
```

## Running on Sol

```bash
# 0. On ASU VPN
ssh <asurite>@sol.asu.edu
git clone git@github.com:prempagare07/slt-sgd-generalization.git
cd slt-sgd-generalization

# 1. One-time setup on a compute node (environment + data)
interactive -p htc -c 4 -t 30
bash slurm/setup_env.sh          # if the data download fails: exit, then run it on the login node
exit

# 2. Submit the sweep (from the repo root, on the login node)
sbatch slurm/sweep.sbatch        # or: sbatch slurm/run_all.sbatch
squeue -u $USER                  # watch progress
ls results/raw | wc -l           # should reach 224

# 3. Aggregate, plot, push
module load mamba/latest && source activate slt
python scripts/aggregate.py
python scripts/make_plots.py
git add results figures && git commit -m "Add sweep results" && git push
```

## Running locally

```bash
pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_experiment.py --all     # about 15-30 minutes on a laptop
python scripts/aggregate.py && python scripts/make_plots.py
```

Quick test without downloading anything: `python scripts/run_experiment.py --task-id 0 --dataset synthetic --out /tmp/test`.

## Third-party code and data

Libraries: NumPy, SciPy, scikit-learn (data loading and preprocessing only), pandas, Matplotlib.
Datasets: MNIST and UCI Adult, downloaded from OpenML through `sklearn.datasets.fetch_openml`.
No third-party learning code is used: SGD, the loss, projection, delays and all bounds are implemented in `slt/`.
