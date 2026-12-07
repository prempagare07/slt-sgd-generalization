"""Projected SGD with a smoothed hinge loss, optionally with delayed gradients.

Loss on the margin z = y * w^T x, with smoothing width h in (0, 1]:

    l(z) = 0                    if z >= 1
           (1 - z)^2 / (2h)     if 1 - h < z < 1
           1 - z - h/2          if z <= 1 - h

l is convex, |l'(z)| <= 1 (1-Lipschitz) and l''(z) <= 1/h (smooth).
With ||x|| = 1 the loss is 1-Lipschitz and (1/h)-smooth in w.

Update (delay tau >= 0; tau = 0 is ordinary projected SGD):

    w_{t+1} = Proj_B( w_t - alpha_t * grad l(w_{t - tau}; z_{i_t}) ),
    Proj_B(w) = w * min(1, B / ||w||).
"""
from collections import deque

import numpy as np


def smoothed_hinge(z, h):
    z = np.asarray(z, dtype=np.float64)
    out = np.where(z >= 1.0, 0.0, np.where(z > 1.0 - h, (1.0 - z) ** 2 / (2.0 * h), 1.0 - z - h / 2.0))
    return out


def smoothed_hinge_dz(z, h):
    """Derivative of the loss with respect to the margin z."""
    if z >= 1.0:
        return 0.0
    if z > 1.0 - h:
        return -(1.0 - z) / h
    return -1.0


def step_size(t, schedule, lr):
    """t counts steps from 1."""
    if schedule == "const":
        return lr
    if schedule == "invsqrt":
        return lr / np.sqrt(t)
    raise ValueError(schedule)


def sample_order(n, epochs, seed):
    """Indices drawn uniformly with replacement (the setting of the stability analysis)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=epochs * n)


def train(X, y, order, *, lr, schedule, B, h, delay=0):
    """Run projected SGD over the given index order. Returns (w, sum of step sizes)."""
    d = X.shape[1]
    w = np.zeros(d)
    buf = deque([w], maxlen=delay + 1) if delay > 0 else None
    alpha_sum = 0.0
    for t, i in enumerate(order, start=1):
        a = step_size(t, schedule, lr)
        alpha_sum += a
        w_used = buf[0] if delay > 0 else w   # oldest kept iterate = w_{t - tau}
        xi = X[i]
        g = smoothed_hinge_dz(y[i] * xi.dot(w_used), h)
        if g != 0.0:
            w = w - (a * g * y[i]) * xi
            nrm = np.sqrt(w.dot(w))
            if nrm > B:
                w = w * (B / nrm)
        if delay > 0:
            buf.append(w)
    return w, alpha_sum


def evaluate(w, X, y, h):
    z = y * (X @ w)
    loss = float(np.mean(smoothed_hinge(z, h)))
    err = float(np.mean(z <= 0))
    return loss, err
