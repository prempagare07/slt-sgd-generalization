"""Merge results/raw/*.csv into results/all_runs.csv and results/summary.csv (mean and std over seeds)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["study", "dataset", "n", "epochs", "schedule", "lr", "B", "delay"]
METRICS = ["train_loss", "test_loss", "gap", "train_err", "test_err", "err_gap", "w_norm",
           "rad_closed", "rad_mc", "conf_term", "rad_bound_course", "rad_bound_corrected",
           "rad_gap_course", "rad_gap_corrected", "alpha_sum", "stab_bound",
           "emp_param_stab", "emp_loss_stab", "cert_bound", "cert_noproj", "cert_dist", "cert_holds",
           "contract_frac", "hits", "runtime_s"]

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "results" / "raw"), help="folder with task_*.csv files")
    raw = Path(ap.parse_args().raw)
    files = sorted(raw.glob("task_*.csv"))
    if not files:
        raise SystemExit(f"no task_*.csv files found in {raw}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(ROOT / "results" / "all_runs.csv", index=False)
    metrics = [m for m in METRICS if m in df.columns]
    summ = df.groupby(KEYS)[metrics].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(ROOT / "results" / "summary.csv", index=False)
    print(f"{len(files)} task files, {len(df)} runs, {len(summ)} configurations -> results/summary.csv")
