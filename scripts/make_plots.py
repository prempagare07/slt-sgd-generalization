"""Figures for the report, from results/summary.csv -> figures/*.png and *.pdf."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "lines.linewidth": 1.6, "lines.markersize": 5,
})
FIGSIZE = (7, 3.0)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
NAMES = {"mnist35": "MNIST 3 vs 5", "adult": "UCI Adult"}
C_GAP, C_RAD, C_STAB, C_EMP = "#1F2933", "#2A9D8F", "#D9731F", "#5C6B7A"


def save(fig, name, axes=None, ncol=3):
    """Save as PNG and PDF. If axes is given, draw one shared legend below the panels."""
    FIG.mkdir(exist_ok=True)
    if axes is not None:
        handles, labels = axes[0].get_legend_handles_labels()
        rows = -(-len(labels) // ncol)
        fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False)
        h = fig.get_figheight()
        fig.tight_layout(rect=[0, (0.08 + 0.21 * rows) / h, 1, 1])
    else:
        fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def log_ticks(ax, vals):
    """Log x-axis with one plain label per grid value (no crowded minor labels)."""
    from matplotlib.ticker import NullFormatter
    vals = sorted(set(vals))
    ax.set_xscale("log")
    ax.set_xticks(vals)
    ax.set_xticklabels([f"{v:g}" for v in vals])
    ax.xaxis.set_minor_formatter(NullFormatter())


def sel(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


def plot_vs_n(s, schedule, lr, epochs, B):
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    for ax, ds in zip(axes, ["mnist35", "adult"]):
        d = sel(s, study="main", dataset=ds, schedule=schedule, lr=lr, epochs=epochs, B=B).sort_values("n")
        ax.errorbar(d.n, d.gap_mean, yerr=d.gap_std, color=C_GAP, marker="o", label="measured gap (test − train loss)")
        ax.plot(d.n, d.rad_gap_course_mean, color=C_RAD, marker="s", label="Rademacher term (course form)")
        ax.plot(d.n, d.rad_gap_corrected_mean, color=C_RAD, ls="--", marker="s", label="Rademacher term (range-corrected)")
        ax.plot(d.n, d.stab_bound_mean, color=C_STAB, marker="^", label="SGD stability bound")
        log_ticks(ax, d.n); ax.set_yscale("log")
        ax.set_xlabel("training samples n"); ax.set_title(NAMES[ds])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("loss gap / bound")
    save(fig, f"gap_vs_n_{schedule}_ep{epochs}_B{B}", axes, ncol=2)


def plot_vs_n_grid(s, epochs, B):
    """2x2 version of plot_vs_n: rows = step schedule, columns = data set, one shared legend."""
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.4), sharex=True)
    rows = [("const", 0.1, "constant step 0.1"), ("invsqrt", 0.5, "step 0.5/sqrt(t)")]
    for r, (schedule, lr, rlab) in enumerate(rows):
        for c, ds in enumerate(["mnist35", "adult"]):
            ax = axes[r, c]
            d = sel(s, study="main", dataset=ds, schedule=schedule, lr=lr, epochs=epochs, B=B).sort_values("n")
            ax.errorbar(d.n, d.gap_mean, yerr=d.gap_std, color=C_GAP, marker="o", label="measured gap (test − train loss)")
            ax.plot(d.n, d.rad_gap_course_mean, color=C_RAD, marker="s", label="Rademacher term (course form)")
            ax.plot(d.n, d.rad_gap_corrected_mean, color=C_RAD, ls="--", marker="s", label="Rademacher term (range-corrected)")
            ax.plot(d.n, d.stab_bound_mean, color=C_STAB, marker="^", label="SGD stability bound")
            log_ticks(ax, d.n); ax.set_yscale("log"); ax.grid(alpha=0.3)
            ax.set_title(f"{NAMES[ds]}, {rlab}", fontsize=10)
            if r == 1:
                ax.set_xlabel("training samples n")
            if c == 0:
                ax.set_ylabel("loss gap / bound")
    save(fig, f"gap_vs_n_grid_ep{epochs}_B{B}", axes.ravel(), ncol=2)


def plot_vs_epochs(s, n, B):
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    for ax, ds in zip(axes, ["mnist35", "adult"]):
        for sch, lr, ls in [("const", 0.1, "-"), ("invsqrt", 0.5, "--")]:
            d = sel(s, study="main", dataset=ds, schedule=sch, lr=lr, n=n, B=B).sort_values("epochs")
            ax.plot(d.epochs, d.gap_mean, color=C_GAP, ls=ls, marker="o", label=f"gap ({sch})")
            ax.plot(d.epochs, d.stab_bound_mean, color=C_STAB, ls=ls, marker="^", label=f"stability bound ({sch})")
            ax.plot(d.epochs, d.rad_gap_course_mean, color=C_RAD, ls=ls, marker="s", label=f"Rademacher term ({sch})")
        log_ticks(ax, [1, 5, 20]); ax.set_yscale("log"); ax.set_xlabel("epochs"); ax.set_title(NAMES[ds]); ax.grid(alpha=0.3)
    axes[0].set_ylabel("loss gap / bound")
    save(fig, f"gap_vs_epochs_n{n}_B{B}", axes, ncol=2)


def plot_vs_B(s, n, epochs):
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    for ax, ds in zip(axes, ["mnist35", "adult"]):
        d = sel(s, study="main", dataset=ds, schedule="const", lr=0.1, n=n, epochs=epochs).sort_values("B")
        ax.plot(d.B, d.gap_mean, color=C_GAP, marker="o", label="measured gap")
        ax.plot(d.B, d.rad_gap_course_mean, color=C_RAD, marker="s", label="Rademacher term")
        ax.plot(d.B, d.stab_bound_mean, color=C_STAB, marker="^", label="stability bound")
        ax.plot(d.B, d.test_err_mean, color=C_EMP, ls=":", marker="x", label="test error (0-1)")
        log_ticks(ax, d.B); ax.set_yscale("log"); ax.set_xlabel("radius B"); ax.set_title(NAMES[ds]); ax.grid(alpha=0.3)
    axes[0].set_ylabel("value (log scale)")
    save(fig, f"gap_vs_B_n{n}_ep{epochs}", axes, ncol=4)


def plot_stability(s, floor=1e-5):
    """Stability bound vs measured stability. Measured values below `floor` (the two SGD runs
    merged, or the replaced example was never sampled) are drawn at `floor` as open markers."""
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    for ax, ds in zip(axes, ["mnist35", "adult"]):
        d = sel(s, study="main", dataset=ds)
        if "emp_loss_stab_mean" not in d:
            continue
        for sch, color, lab in [("const", C_STAB, "constant step 0.1"), ("invsqrt", C_RAD, "step 0.5/sqrt(t)")]:
            e = d[d.schedule == sch]
            x = e.emp_loss_stab_mean.clip(lower=floor)
            low = e.emp_loss_stab_mean < floor
            ax.scatter(x[~low], e.stab_bound_mean[~low], s=16, color=color, alpha=0.8, label=lab)
            if low.any():
                ax.scatter(x[low], e.stab_bound_mean[low], s=16, facecolors="none", edgecolors=color)
        lo, hi = floor, 10
        ax.plot([lo, hi], [lo, hi], color="grey", lw=1, ls="--", label="y = x")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo / 2, hi); ax.set_ylim(1e-2, 10)
        ax.set_xlabel("measured stability (replace one example)")
        ax.set_title(NAMES[ds]); ax.grid(alpha=0.3)
    axes[0].set_ylabel(r"stability bound $(2/n)\sum_t \alpha_t$")
    save(fig, "stability_bound_vs_measured", axes, ncol=3)


def plot_certificate(s, floor=1e-10):
    """Theorem 3 (contraction certificate) and Hardt et al.'s bound against the measured
    parameter stability ||w_T - w'_T||, one point per main-study configuration."""
    if "cert_bound_mean" not in s:
        return
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    for ax, ds in zip(axes, ["mnist35", "adult"]):
        d = sel(s, study="main", dataset=ds)
        x = d.emp_param_stab_mean.clip(lower=floor)
        ax.scatter(x, d.stab_bound_mean, s=14, marker="^", color=C_STAB, alpha=0.75,
                   label="Hardt et al. bound (Theorem 2)")
        ax.scatter(x, d.cert_bound_mean.clip(lower=floor), s=14, marker="s", color=C_RAD, alpha=0.75,
                   label="contraction bound (Theorem 3)")
        ax.plot([floor, 10], [floor, 10], color="grey", lw=1, ls="--", label="y = x")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"measured $\|w_T - w_T'\|$ (replace one example)")
        ax.set_title(NAMES[ds]); ax.grid(alpha=0.3)
    axes[0].set_ylabel("bound on $\\|w_T - w_T'\\|$")
    save(fig, "certificate_vs_measured", axes, ncol=3)


def plot_delay(s):
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    for ax, ds in zip(axes, ["mnist35", "adult"]):
        base = sel(s, study="main", dataset=ds, n=2000, epochs=5, schedule="const", lr=0.1, B=5)
        d = pd.concat([base, sel(s, study="delay", dataset=ds)]).sort_values("delay")
        x = d.delay.replace(0, 0.5)
        ax.plot(x, d.gap_mean, color=C_GAP, marker="o", label="measured gap")
        if "emp_param_stab_mean" in d:
            ax.plot(x, d.emp_param_stab_mean, color=C_STAB, marker="^", label=r"measured $\|w - w'\|$")
        ax.plot(x, d.test_err_mean, color=C_EMP, ls=":", marker="x", label="test error (0-1)")
        log_ticks(ax, x); ax.set_xticklabels([f"{v:g}" for v in sorted(set(d.delay))])
        ax.set_xlabel(r"gradient delay $\tau$"); ax.set_title(NAMES[ds]); ax.grid(alpha=0.3)
    save(fig, "delay_extension", axes, ncol=3)


if __name__ == "__main__":
    s = pd.read_csv(ROOT / "results" / "summary.csv")
    for ep in (1, 5, 20):
        plot_vs_n(s, "const", 0.1, ep, 5)
        plot_vs_n(s, "invsqrt", 0.5, ep, 5)
    plot_vs_n_grid(s, 5, 5)
    plot_vs_epochs(s, 2000, 5)
    plot_vs_B(s, 2000, 5)
    plot_stability(s)
    plot_certificate(s)
    if (s.study == "delay").any():
        plot_delay(s)
    print("figures written to", FIG)
