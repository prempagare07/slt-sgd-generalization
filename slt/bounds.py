"""Generalization bounds.

1. Rademacher bound (course, Lecture 9, Theorems 1-2): for an M-Lipschitz loss
   and F = {x -> w^T x : ||w||_2 <= B}, with probability >= 1 - delta,
       R(f) <= R_n(f) + 2 M Rad(F) + sqrt(log(1/delta) / (2n)),
       Rad(F) <= (B / n) * sqrt(sum_i K(x_i, x_i)),  K(x, x) = ||x||^2.
   The confidence term in that statement assumes a loss with range [0, 1].
   Our loss lies in [0, 1 + B] (since |w^T x| <= B), so we also report the
   range-corrected bound with (1 + B) * sqrt(log(1/delta) / (2n)).

2. Uniform-stability bound for SGD (Hardt, Recht & Singer, ICML 2016, Thm 3.8):
   convex, L-Lipschitz, beta-smooth loss and step sizes alpha_t <= 2 / beta give
       |E[R(w_T) - R_n(w_T)]| <= eps_stab <= (2 L^2 / n) * sum_t alpha_t.
   Here L = 1 and beta = 1/h. Projection onto the B-ball is non-expansive, so
   the argument still applies to projected SGD.
"""
import numpy as np


def rademacher_closed_form(X, B):
    n = X.shape[0]
    return B / n * np.sqrt(np.sum(X * X))


def rademacher_monte_carlo(X, B, draws=200, seed=0):
    """Empirical Rademacher complexity: E_sigma sup_{||w||<=B} (1/n) sum sigma_i w^T x_i
    = (B/n) E_sigma ||sum_i sigma_i x_i||."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    sig = rng.choice([-1.0, 1.0], size=(draws, n))
    return float(B / n * np.mean(np.linalg.norm(sig @ X, axis=1)))


def confidence_term(n, delta):
    return float(np.sqrt(np.log(1.0 / delta) / (2.0 * n)))


def stability_bound(alpha_sum, n, L=1.0):
    return float(2.0 * L * L * alpha_sum / n)
