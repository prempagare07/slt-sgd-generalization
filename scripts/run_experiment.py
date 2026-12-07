"""Run one or more configurations of the grid and save results/raw/task_XXXX.csv.

On Sol (one task per array job):   python scripts/run_experiment.py --task-id $SLURM_ARRAY_TASK_ID
Locally (everything, serially):    python scripts/run_experiment.py --all
How many tasks are there:          python scripts/run_experiment.py --count
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slt.experiment import build_grid, run_config  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task-id", type=int)
    p.add_argument("--all", action="store_true")
    p.add_argument("--count", action="store_true")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--no-stability", action="store_true")
    p.add_argument("--dataset", help="override the dataset (e.g. synthetic for a quick test)")
    p.add_argument("--out", default=str(ROOT / "results" / "raw"))
    args = p.parse_args()

    grid = build_grid()
    if args.count:
        print(len(grid))
        return
    ids = range(len(grid)) if args.all else [args.task_id]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for tid in ids:
        path = out / f"task_{tid:04d}.csv"
        if path.exists():
            print(f"task {tid}: exists, skipping")
            continue
        cfg = dict(grid[tid], task_id=tid)
        if args.dataset:
            cfg["dataset"] = args.dataset
        rows = run_config(cfg, seeds=args.seeds, stability=not args.no_stability)
        pd.DataFrame(rows).to_csv(path, index=False)
        r = pd.DataFrame(rows)
        print(f"task {tid} {cfg}: gap={r.gap.mean():.4f} rad_gap={r.rad_gap_course.mean():.4f} "
              f"stab={r.stab_bound.mean():.4f} time={r.runtime_s.sum():.1f}s", flush=True)


if __name__ == "__main__":
    main()
