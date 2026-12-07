"""The experiment grid and a single-configuration runner."""
import itertools
import time

import numpy as np

from . import bounds, data, sgd

H = 0.5          # smoothing width of the loss -> beta = 1/h = 2, so step sizes must be <= 2h = 1
DELTA = 0.05     # confidence level of the Rademacher bound
N_TEST = 4000
N_PERTURB = 2    # replace-one-sample runs per seed for the empirical stability estimate

SCHEDULES = [("const", 0.1), ("invsqrt", 0.5)]


def build_grid():
    """Main sweep + delay (asynchronous-SGD) extension. Task id = index into this list."""
    grid = []
    for ds, n, ep, (sch, lr), B in itertools.product(
            data.DATASETS, [250, 500, 1000, 2000, 4000, 8000], [1, 5, 20], SCHEDULES, [1, 5, 25]):
        grid.append(dict(dataset=ds, n=n, epochs=ep, schedule=sch, lr=lr, B=B, delay=0, study="main"))
    for ds, tau in itertools.product(data.DATASETS, [1, 4, 16, 64]):
        grid.append(dict(dataset=ds, n=2000, epochs=5, schedule="const", lr=0.1, B=5, delay=tau, study="delay"))
    return grid


def run_config(cfg, seeds=5, stability=True):
    X_all, y_all = data.load(cfg["dataset"])
    rows = []
    for seed in range(seeds):
        t0 = time.time()
        Xtr, ytr, Xte, yte, Xpool, ypool = data.split(X_all, y_all, cfg["n"], N_TEST, seed)
        order = sgd.sample_order(cfg["n"], cfg["epochs"], seed)
        kw = dict(lr=cfg["lr"], schedule=cfg["schedule"], B=cfg["B"], h=H, delay=cfg["delay"])
        w, alpha_sum = sgd.train(Xtr, ytr, order, **kw)
        tr_loss, tr_err = sgd.evaluate(w, Xtr, ytr, H)
        te_loss, te_err = sgd.evaluate(w, Xte, yte, H)

        n = cfg["n"]
        rad_cf = bounds.rademacher_closed_form(Xtr, cfg["B"])
        rad_mc = bounds.rademacher_monte_carlo(Xtr, cfg["B"], seed=seed)
        conf = bounds.confidence_term(n, DELTA)
        loss_range = 1.0 + cfg["B"]
        row = dict(cfg)
        row.update(
            seed=seed, h=H, delta=DELTA,
            train_loss=tr_loss, test_loss=te_loss, gap=te_loss - tr_loss,
            train_err=tr_err, test_err=te_err, err_gap=te_err - tr_err,
            w_norm=float(np.linalg.norm(w)),
            rad_closed=rad_cf, rad_mc=rad_mc, conf_term=conf,
            rad_bound_course=tr_loss + 2 * rad_cf + conf,
            rad_bound_corrected=tr_loss + 2 * rad_cf + loss_range * conf,
            rad_gap_course=2 * rad_cf + conf,
            rad_gap_corrected=2 * rad_cf + loss_range * conf,
            alpha_sum=alpha_sum,
            stab_bound=bounds.stability_bound(alpha_sum, n),
            stab_valid=bool(sgd.step_size(1, cfg["schedule"], cfg["lr"]) <= 2 * H),
        )

        if stability:
            # Replace one training example with a fresh one; same sampling order.
            rng = np.random.default_rng(20_000 + seed)
            dists, ldiffs, certs = [], [], []
            for _ in range(N_PERTURB):
                j = rng.integers(n)
                k = rng.integers(len(ypool))
                Xp, yp = Xtr.copy(), ytr.copy()
                Xp[j], yp[j] = Xpool[k], ypool[k]
                wp, _ = sgd.train(Xp, yp, order, **kw)
                dists.append(float(np.linalg.norm(w - wp)))
                z1, z2 = yte * (Xte @ w), yte * (Xte @ wp)
                ldiffs.append(float(np.max(np.abs(sgd.smoothed_hinge(z1, H) - sgd.smoothed_hinge(z2, H)))))
                if cfg["delay"] == 0:   # Theorem 3 covers ordinary (undelayed) projected SGD
                    certs.append(sgd.stability_certificate(
                        Xtr, ytr, Xp, yp, order, j, lr=cfg["lr"], schedule=cfg["schedule"], B=cfg["B"], h=H))
            row.update(emp_param_stab=float(np.mean(dists)), emp_loss_stab=float(np.mean(ldiffs)))
            if certs:
                row.update(
                    cert_bound=float(np.mean([c["cert"] for c in certs])),
                    cert_noproj=float(np.mean([c["cert_noproj"] for c in certs])),
                    cert_dist=float(np.mean([c["dist"] for c in certs])),
                    cert_holds=bool(all(c["dist"] <= c["cert"] * (1 + 1e-9) + 1e-12 for c in certs)),
                    contract_frac=float(np.mean([c["contract_frac"] for c in certs])),
                    hits=float(np.mean([c["hits"] for c in certs])),
                )
        row["runtime_s"] = time.time() - t0
        rows.append(row)
    return rows
