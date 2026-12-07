"""Datasets: MNIST (digit 3 vs 5) and UCI Adult (income > 50K).

Every example gets a constant bias feature appended and is then scaled to
unit Euclidean norm, so ||x||_2 = 1. This makes the hinge-type loss
1-Lipschitz in w (needed for both bounds) and gives K(x, x) = 1 for the
linear kernel.

`python scripts/download_data.py` (run by slurm/setup_env.sbatch) creates
data/mnist35.npz and data/adult.npz. Sources: MNIST from the Keras mirror and Adult from
the UCI repository, with OpenML as a fallback for both.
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


MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
ADULT_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test",
]
ADULT_COLS = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
              "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
              "hours-per-week", "native-country", "income"]


def _download(url, dest):
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"downloading {url}", flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def _mnist_raw():
    """All 70,000 MNIST images. Primary source: the Keras mirror (a plain .npz file).
    Fallback: OpenML with the pure-Python ARFF parser (avoids the pandas-3 parser bug)."""
    try:
        d = np.load(_download(MNIST_URL, DATA_DIR / "raw" / "mnist.npz"))
        X = np.concatenate([d["x_train"], d["x_test"]]).reshape(-1, 784).astype(np.float64)
        y = np.concatenate([d["y_train"], d["y_test"]]).astype(int)
        return X, y
    except Exception as e:  # noqa: BLE001
        print(f"MNIST mirror failed ({e}); falling back to OpenML", flush=True)
        from sklearn.datasets import fetch_openml

        X, y = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff",
                            return_X_y=True, data_home=str(DATA_DIR / "sklearn"))
        return np.asarray(X, dtype=np.float64), np.asarray(y).astype(int)


def _adult_raw():
    """UCI Adult (train + test files, 48,842 rows). Fallback: OpenML with the liac-arff parser."""
    import pandas as pd

    try:
        frames = []
        for url in ADULT_URLS:
            path = _download(url, DATA_DIR / "raw" / url.rsplit("/", 1)[1])
            frames.append(pd.read_csv(path, header=None, names=ADULT_COLS, skipinitialspace=True,
                                      na_values="?", comment="|"))
        df = pd.concat(frames, ignore_index=True).dropna(subset=["income"])
        target = df.pop("income").astype(str).str.rstrip(".")
        return df, target
    except Exception as e:  # noqa: BLE001
        print(f"UCI download failed ({e}); falling back to OpenML", flush=True)
        from sklearn.datasets import fetch_openml

        df, target = fetch_openml("adult", version=2, as_frame=True, parser="liac-arff",
                                  return_X_y=True, data_home=str(DATA_DIR / "sklearn"))
        return df, target.astype(str)


def download_mnist35():
    X, y = _mnist_raw()
    keep = (y == 3) | (y == 5)
    X = X[keep] / 255.0
    y = np.where(y[keep] == 3, 1.0, -1.0)
    return _unit_norm_with_bias(X), y


def download_adult():
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    df, target = _adult_raw()
    df = df.copy()
    from pandas.api.types import is_numeric_dtype

    num = [c for c in df.columns if is_numeric_dtype(df[c])]
    cat = [c for c in df.columns if c not in num]
    for c in cat:
        df[c] = df[c].astype(str)  # missing values become the category "nan"
    for c in num:
        df[c] = df[c].astype(np.float64)
    ct = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])
    X = ct.fit_transform(df)
    y = np.where(target.str.contains(">50K"), 1.0, -1.0)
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
