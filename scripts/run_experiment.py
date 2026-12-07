"""Run one or more configurations of the grid and save results/raw/task_XXXX.csv.

On Sol (inside slurm/run_all.sbatch): python scripts/run_experiment.py --all --workers $SLURM_CPUS_PER_TASK
Locally (everything):                 python scripts/run_experiment.py --all --workers 4
One task only:                        python scripts/run_experiment.py --task-id 0
How many tasks are there:             python scripts/run_experiment.py --count
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slt.experiment import build_grid, run_config  # noqa: E402


def run_task(tid, cfg, seeds, stability, out):
    path = Path(out) / f"task_{tid:04d}.csv"
    rows = run_config(cfg, seeds=seeds, stability=stability)
    r = pd.DataFrame(rows)
    r.to_csv(path, index=False)
    return (f"task {tid} {cfg}: gap={r.gap.mean():.4f} rad_gap={r.rad_gap_course.mean():.4f} "
            f"stab={r.stab_bound.mean():.4f} time={r.runtime_s.sum():.1f}s")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task-id", type=int)
    p.add_argument("--all", action="store_true")
    p.add_argument("--count", action="store_true")
    p.add_argument("--workers", type=int, default=1, help="parallel processes (use the cores Slurm gave you)")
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
    todo = []
    for tid in ids:
        if (out / f"task_{tid:04d}.csv").exists():
            print(f"task {tid}: exists, skipping")
            continue
        cfg = dict(grid[tid], task_id=tid)
        if args.dataset:
            cfg["dataset"] = args.dataset
        todo.append((tid, cfg))
    print(f"{len(todo)} tasks to run with {args.workers} worker(s)", flush=True)
    stability = not args.no_stability
    if args.workers <= 1:
        for tid, cfg in todo:
            print(run_task(tid, cfg, args.seeds, stability, out), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_task, tid, cfg, args.seeds, stability, out) for tid, cfg in todo]
            for f in as_completed(futs):
                print(f.result(), flush=True)


if __name__ == "__main__":
    main()
