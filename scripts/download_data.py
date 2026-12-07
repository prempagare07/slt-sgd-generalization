"""Download and preprocess the datasets once. Run on the Sol LOGIN node (it has internet):

    python scripts/download_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slt import data  # noqa: E402

if __name__ == "__main__":
    for name, fn in [("mnist35", data.download_mnist35), ("adult", data.download_adult)]:
        X, y = fn()
        path = data.save(name, X, y)
        print(f"{name}: X {X.shape}, positives {int((y > 0).sum())}, negatives {int((y < 0).sum())} -> {path}")
