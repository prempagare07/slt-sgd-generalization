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
scripts/run_experiment.py  run all tasks in parallel (--all --workers N), one task (--task-id), or count (--count)
scripts/aggregate.py       results/raw/*.csv -> results/all_runs.csv, results/summary.csv
scripts/make_plots.py      results/summary.csv -> figures/*.png, *.pdf
slurm/submit.sh          run on the login node: submits the two jobs below
slurm/setup_env.sbatch   job 1, lightwork partition: Python environment + datasets
slurm/run_all.sbatch     job 2, htc partition, 16 cores: all 224 configurations, aggregation, figures
```

## Running on Sol

The login node is only used to clone, submit and push. Everything else runs on compute
nodes: the environment is built on the `lightwork` partition (as Research Computing asks),
and the experiments run as one 16-core job on `htc`. Two jobs in total, so this also fits
the class-account limit of 2 running / 10 queued jobs.

```bash
# On ASU VPN
ssh <asurite>@sol.asu.edu
git clone https://github.com/prempagare07/slt-sgd-generalization.git
cd slt-sgd-generalization

bash slurm/submit.sh     # submits slt-setup, then slt-run (starts when setup succeeds)
squeue -u $USER          # watch the two jobs
tail -f logs/slt-run_*.out

# When slt-run has finished: results/summary.csv and figures/ exist. Push them.
git add results figures && git commit -m "Add sweep results" && git push
```

If you have both a class and a research account, add `-A <account>` to the two `sbatch`
lines in `slurm/submit.sh`.

## Running locally

```bash
pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_experiment.py --all --workers 4   # about 10-20 minutes on a laptop
python scripts/aggregate.py && python scripts/make_plots.py
```

Quick test without downloading anything: `python scripts/run_experiment.py --task-id 0 --dataset synthetic --out /tmp/test`.

## Theorem 3 (contraction-aware stability) and the 1,000-run study

`slt/sgd.py::stability_certificate` computes the bound of Theorem 3 in the report on a pair of coupled
SGD runs. On Sol (login node, repo root):

```bash
bash slurm/submit_cert.sh                          # full grid with the certificate -> results/raw_v2
bash slurm/submit_cert.sh slurm/run_expect.sbatch  # 1,000 replace-one runs for 14 configurations
```

The second job writes `results/expectation_pairs.csv` and `results/expectation_summary.csv`.
The report is in `report/` (`report.tex`, compiled PDF).

## Third-party code and data

Libraries: NumPy, SciPy, scikit-learn (preprocessing only), pandas, Matplotlib.
Datasets: MNIST from the Keras mirror (`mnist.npz`) and UCI Adult from the UCI repository
(`adult.data`, `adult.test`); OpenML is used as a fallback for both.
No third-party learning code is used: SGD, the loss, projection, delays and all bounds are implemented in `slt/`.

## License

The code in this repository is released under the MIT License (see `LICENSE`).
The datasets are not included in the repository and remain under their original terms.

## Citation

If you use this code, its results or Theorem 3 (the contraction-aware stability bound), please cite:

```bibtex
@software{pagare2026sltsgd,
  author  = {Pagare, Prem Mahendra},
  title   = {Do Generalization Bounds Track the Generalization Gap of {SGD}-Trained Linear Classifiers?},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/prempagare07/slt-sgd-generalization},
  license = {MIT}
}
```

GitHub also shows a "Cite this repository" button generated from `CITATION.cff`.
