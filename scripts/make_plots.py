"""Figures for the report, from results/summary.csv -> figures/*.png and *.pdf."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
NAMES = {"mnist35": "MNIST 3 vs 5", "adult": "UCI Adult"}
C_GAP, C_RAD, C_STAB, C_EMP = "#1F2933", "#2A9D8F", "#D9731F", "#5C6B7A"


def save(fig, name):
    FIG.mkdir(exist_ok=True)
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
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, ds in zip(axes, ["mnist35", "adult"]):
        d = sel(s, study="main", dataset=ds, schedule=schedule, lr=lr, epochs=epochs, B=B).sort_values("n")
        ax.errorbar(d.n, d.gap_mean, yerr=d.gap_std, color=C_GAP, marker="o", label="measured gap (test - train loss)")
        ax.plot(d.n, d.rad_gap_course_mean, color=C_RAD, marker="s", label="Rademacher term (course form)")
        ax.plot(d.n, d.rad_gap_corrected_mean, color=C_RAD, ls="--", marker="s", label="Rademacher term (range-corrected)")
        ax.plot(d.n, d.stab_bound_mean, color=C_STAB, marker="^", label="SGD stability bound")
        log_ticks(ax, d.n); ax.set_yscale("log")
        ax.set_xlabel("training samples n"); ax.set_title(NAMES[ds])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("loss gap / bound")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Gap vs n ({schedule} step, lr={lr}, {epochs} epochs, B={B})", fontsize=11)
    save(fig, f"gap_vs_n_{schedule}_ep{epochs}_B{B}")


def plot_vs_epochs(s, n, B):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, ds in zip(axes, ["mnist35", "adult"]):
        for sch, lr, ls in [("const", 0.1, "-"), ("invsqrt", 0.5, "--")]:
            d = sel(s, study="main", dataset=ds, schedule=sch, lr=lr, n=n, B=B).sort_values("epochs")
            ax.plot(d.epochs, d.gap_mean, color=C_GAP, ls=ls, marker="o", label=f"gap ({sch})")
            ax.plot(d.epochs, d.stab_bound_mean, color=C_STAB, ls=ls, marker="^", label=f"stability bound ({sch})")
            ax.plot(d.epochs, d.rad_gap_course_mean, color=C_RAD, ls=ls, marker="s", label=f"Rademacher term ({sch})")
        log_ticks(ax, [1, 5, 20]); ax.set_yscale("log"); ax.set_xlabel("epochs"); ax.set_title(NAMES[ds]); ax.grid(alpha=0.3)
    axes[0].set_ylabel("loss gap / bound"); axes[0].legend(fontsize=7)
    fig.suptitle(f"Gap vs epochs (n={n}, B={B})", fontsize=11)
    save(fig, f"gap_vs_epochs_n{n}_B{B}")


def plot_vs_B(s, n, epochs):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, ds in zip(axes, ["mnist35", "adult"]):
        d = sel(s, study="main", dataset=ds, schedule="const", lr=0.1, n=n, epochs=epochs).sort_values("B")
        ax.plot(d.B, d.gap_mean, color=C_GAP, marker="o", label="measured gap")
        ax.plot(d.B, d.rad_gap_course_mean, color=C_RAD, marker="s", label="Rademacher term")
        ax.plot(d.B, d.stab_bound_mean, color=C_STAB, marker="^", label="stability bound")
        ax.plot(d.B, d.test_err_mean, color=C_EMP, ls=":", marker="x", label="test error (0-1)")
        log_ticks(ax, d.B); ax.set_yscale("log"); ax.set_xlabel("radius B"); ax.set_title(NAMES[ds]); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Effect of the constraint radius B (n={n}, {epochs} epochs, const step)", fontsize=11)
    save(fig, f"gap_vs_B_n{n}_ep{epochs}")


def plot_stability(s):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, ds in zip(axes, ["mnist35", "adult"]):
        d = sel(s, study="main", dataset=ds)
        if "emp_loss_stab_mean" not in d:
            continue
        ax.scatter(d.emp_loss_stab_mean, d.stab_bound_mean, s=14, color=C_STAB, alpha=0.7)
        lo = min(d.emp_loss_stab_mean.min(), d.stab_bound_mean.min())
        hi = max(d.emp_loss_stab_mean.max(), d.stab_bound_mean.max())
        ax.plot([lo, hi], [lo, hi], color="grey", lw=1, ls="--", label="y = x")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("measured stability (max loss change, replace-one)")
        ax.set_ylabel("stability bound  2/n * sum(alpha_t)"); ax.set_title(NAMES[ds]); ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    save(fig, "stability_bound_vs_measured")


def plot_delay(s):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, ds in zip(axes, ["mnist35", "adult"]):
        base = sel(s, study="main", dataset=ds, n=2000, epochs=5, schedule="const", lr=0.1, B=5)
        d = pd.concat([base, sel(s, study="delay", dataset=ds)]).sort_values("delay")
        x = d.delay.replace(0, 0.5)
        ax.plot(x, d.gap_mean, color=C_GAP, marker="o", label="measured gap")
        if "emp_param_stab_mean" in d:
            ax.plot(x, d.emp_param_stab_mean, color=C_STAB, marker="^", label="measured ||w - w'||")
        ax.plot(x, d.test_err_mean, color=C_EMP, ls=":", marker="x", label="test error (0-1)")
        log_ticks(ax, x); ax.set_xticklabels([f"{v:g}" for v in sorted(set(d.delay))])
        ax.set_xlabel("gradient delay tau"); ax.set_title(NAMES[ds]); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Simulated asynchronous SGD: delayed gradients (n=2000, 5 epochs, B=5)", fontsize=11)
    save(fig, "delay_extension")


if __name__ == "__main__":
    s = pd.read_csv(ROOT / "results" / "summary.csv")
    for ep in (1, 5, 20):
        plot_vs_n(s, "const", 0.1, ep, 5)
        plot_vs_n(s, "invsqrt", 0.5, ep, 5)
    plot_vs_epochs(s, 2000, 5)
    plot_vs_B(s, 2000, 5)
    plot_stability(s)
    if (s.study == "delay").any():
        plot_delay(s)
    print("figures written to", FIG)
