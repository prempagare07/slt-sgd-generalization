"""Datasets: MNIST (digit 3 vs 5) and UCI Adult (income > 50K).

Every example gets a constant bias feature appended and is then scaled to
unit Euclidean norm, so ||x||_2 = 1. This makes the hinge-type loss
1-Lipschitz in w (needed for both bounds) and gives K(x, x) = 1 for the
linear kernel.

Run `python scripts/download_data.py` once (on the Sol login node, which has
internet) to create data/mnist35.npz and data/adult.npz.
"""
import os
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get("SLT_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))

DATASETS = ("mnist35", "adult")


def _unit_norm_with_bias(X):
    X = np.asarray(X, dtype=np.float64)
    X = np.hstack([X, np.ones((X.shape[0], 1))])
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, 1e-12)


def download_mnist35():
    from sklearn.datasets import fetch_openml

    X, y = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto",
                        return_X_y=True, data_home=str(DATA_DIR / "sklearn"))
    y = y.astype(int)
    keep = (y == 3) | (y == 5)
    X = X[keep] / 255.0
    y = np.where(y[keep] == 3, 1.0, -1.0)
    return _unit_norm_with_bias(X), y


def download_adult():
    from sklearn.compose import ColumnTransformer
    from sklearn.datasets import fetch_openml
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    df, target = fetch_openml("adult", version=2, as_frame=True, parser="auto",
                              return_X_y=True, data_home=str(DATA_DIR / "sklearn"))
    cat = [c for c in df.columns if str(df[c].dtype) in ("category", "object")]
    num = [c for c in df.columns if c not in cat]
    df = df.copy()
    for c in cat:
        df[c] = df[c].astype(str)  # missing values become the category "nan"
    ct = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])
    X = ct.fit_transform(df)
    y = np.where(target.astype(str).str.contains(">50K"), 1.0, -1.0)
    return _unit_norm_with_bias(X), y


def make_synthetic(n=14000, d=50, seed=0):
    """Small linearly-separable-ish data, used only for quick local tests."""
    rng = np.random.default_rng(seed)
    w_true = rng.normal(size=d)
    X = rng.normal(size=(n, d))
    margin = X @ w_true / np.sqrt(d)
    y = np.where(margin + 0.3 * rng.normal(size=n) > 0, 1.0, -1.0)
    return _unit_norm_with_bias(X), y


def save(name, X, y):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.npz"
    np.savez_compressed(path, X=X.astype(np.float32), y=y.astype(np.int8))
    return path


def load(name):
    if name == "synthetic":
        return make_synthetic()
    path = DATA_DIR / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/download_data.py` first.")
    d = np.load(path)
    return d["X"].astype(np.float64), d["y"].astype(np.float64)


def split(X, y, n_train, n_test, seed):
    """Random disjoint train/test split. Also returns a pool of unused examples
    for the replace-one-sample stability test."""
    rng = np.random.default_rng(10_000 + seed)
    perm = rng.permutation(len(y))
    if n_train + n_test > len(y):
        raise ValueError(f"n_train + n_test = {n_train + n_test} > dataset size {len(y)}")
    te, tr, pool = perm[:n_test], perm[n_test:n_test + n_train], perm[n_test + n_train:]
    return X[tr], y[tr], X[te], y[te], X[pool], y[pool]
