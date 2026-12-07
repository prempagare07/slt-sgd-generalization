"""Estimate the expectations in Theorem 3 with many replace-one runs per configuration.

With a strongly active constraint, ||w_T - w_T'|| is heavy-tailed: it is usually tiny (the
projection erases the replaced example) but large when the replaced example is drawn near the
end of training. The 10 replace-one runs per configuration of the main sweep are then too few to
estimate its mean. Here we use SEEDS x PAIRS = 1000 runs for a few configurations and record,
for every run:
  cert        C_T of Theorem 3 (an upper bound on dist, on every run)
  dist        ||w_T - w_T'||
  loss_diff   l(w_T'; z_j) - l(w_T; z_j) on the replaced example z_j; its mean is an unbiased
              estimate of the expected generalization gap (on-average stability identity)
  test_ldiff  max over the test set of |l(w_T; z) - l(w_T'; z)|
  last_hit    position (fraction of training) of the last step that used example j

On Sol:  python scripts/run_expectation.py --workers $SLURM_CPUS_PER_TASK
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slt import data, sgd  # noqa: E402
from slt.experiment import H, N_TEST  # noqa: E402

SEEDS, PAIRS = 5, 200


def configs():
    out = []
    for ds in data.DATASETS:
        for sch, lr in [("const", 0.1), ("invsqrt", 0.5)]:
            for B in (1, 5, 25):
                out.append(dict(dataset=ds, n=2000, epochs=5, schedule=sch, lr=lr, B=B))
        out.append(dict(dataset=ds, n=8000, epochs=1, schedule="const", lr=0.1, B=1))
    return out


def run(cfg, seed, pairs, dataset_override=None):
    X_all, y_all = data.load(dataset_override or cfg["dataset"])
    n = cfg["n"]
    Xtr, ytr, Xte, yte, Xpool, ypool = data.split(X_all, y_all, n, N_TEST, seed)
    order = sgd.sample_order(n, cfg["epochs"], seed)
    kw = dict(lr=cfg["lr"], schedule=cfg["schedule"], B=cfg["B"], h=H)
    w, _ = sgd.train(Xtr, ytr, order, **kw)
    tr_loss, _ = sgd.evaluate(w, Xtr, ytr, H)
    te_loss, _ = sgd.evaluate(w, Xte, yte, H)
    rng = np.random.default_rng(30_000 + seed)
    rows = []
    for p in range(pairs):
        j, k = rng.integers(n), rng.integers(len(ypool))
        Xp, yp = Xtr.copy(), ytr.copy()
        Xp[j], yp[j] = Xpool[k], ypool[k]
        c = sgd.stability_certificate(Xtr, ytr, Xp, yp, order, j, return_weights=True, **kw)
        wa, wb = c.pop("w"), c.pop("wp")
        zj_a, zj_b = ytr[j] * Xtr[j].dot(wa), ytr[j] * Xtr[j].dot(wb)
        z1, z2 = yte * (Xte @ wa), yte * (Xte @ wb)
        rows.append(dict(cfg, seed=seed, pair=p, gap=te_loss - tr_loss,
                         loss_diff=float(sgd.smoothed_hinge(zj_b, H) - sgd.smoothed_hinge(zj_a, H)),
                         test_ldiff=float(np.max(np.abs(sgd.smoothed_hinge(z1, H) - sgd.smoothed_hinge(z2, H)))),
                         **c))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--pairs", type=int, default=PAIRS)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--dataset", help="override (e.g. synthetic) for a quick local test")
    ap.add_argument("--out", default=str(ROOT / "results" / "expectation_pairs.csv"))
    a = ap.parse_args()
    jobs = [(cfg, seed) for cfg in configs() for seed in range(a.seeds)]
    print(f"{len(jobs)} jobs ({len(configs())} configurations x {a.seeds} seeds), {a.pairs} pairs each", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        futs = [ex.submit(run, cfg, seed, a.pairs, a.dataset) for cfg, seed in jobs]
        for f in as_completed(futs):
            r = f.result()
            rows += r
            print(f"done {r[0]['dataset']} B={r[0]['B']} {r[0]['schedule']} n={r[0]['n']} seed={r[0]['seed']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    keys = ["dataset", "n", "epochs", "schedule", "lr", "B"]
    g = df.groupby(keys)
    summ = g.agg(pairs=("cert", "size"), cert_mean=("cert", "mean"), cert_se=("cert", "sem"),
                 dist_mean=("dist", "mean"), dist_se=("dist", "sem"), dist_median=("dist", "median"),
                 loss_diff_mean=("loss_diff", "mean"), loss_diff_se=("loss_diff", "sem"),
                 test_ldiff_mean=("test_ldiff", "mean"), cert_noproj_mean=("cert_noproj", "mean"),
                 contract_frac=("contract_frac", "mean"), cert_holds=("cert", "size")).reset_index()
    summ["cert_holds"] = g.apply(lambda d: bool((d.dist <= d.cert * (1 + 1e-9) + 1e-12).all())).values
    gaps = df.drop_duplicates(keys + ["seed"]).groupby(keys).gap.agg(gap_mean="mean", gap_se="sem").reset_index()
    summ = summ.merge(gaps, on=keys)
    summ["hardt_bound"] = [2.0 / r.n * sum(sgd.step_size(t, r.schedule, r.lr) for t in range(1, r.n * r.epochs + 1))
                           for r in summ.itertuples()]
    summ.to_csv(Path(a.out).with_name("expectation_summary.csv"), index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
