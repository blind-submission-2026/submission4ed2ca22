"""Figure: internal MIMIC-IV discrimination by landmark for every model (AUROC and AUPRC, 95% CI).

Input: a metrics.csv written by scripts/evaluate.py (model names must be keys of hgnn.plotstyle.MODELS).
  python scripts/fig_benchmark.py results/tables/main/metrics.csv
  python scripts/fig_benchmark.py results/tables/main/metrics.csv --controls   # adds panel C (structure controls,
                                                                                # results/tables/controls) -> fig_benchmark_controls
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.plotstyle import INK2, MODELS, landmark_axis, save, setup  # noqa: E402


def panel_controls(ax):
    p = pd.read_csv(ROOT / "results/tables/controls/paired_diff.csv")
    p = p[p["metric"] == "auroc"]
    for k, (name, lab, mk, ls) in enumerate([("ctrl_random", "Random relation graph", "o", "-"),
                                             ("ctrl_novar", "No links between observations", "s", "--")]):
        g = p[p["vs"] == name].sort_values("landmark")
        x = g["landmark"].values * (0.97 if k == 0 else 1.03)
        col = MODELS["gnn"][0]  # both controls are variants of ObsGNN, so they keep its colour
        ax.errorbar(x, g["diff"], yerr=[g["diff"] - g["lo"], g["hi"] - g["diff"]], fmt="none", ecolor=col,
                    elinewidth=1)
        ax.plot(x, g["diff"], color=col, marker=mk, ls=ls, lw=1.4, markeredgecolor="white", markeredgewidth=0.8,
                label=lab)
    ax.axhline(0, color=INK2, lw=0.8)
    landmark_axis(ax)
    ax.set_ylabel("ObsGNN minus control (AUROC)")
    ax.set_title("C  Structure controls", loc="left", fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper right")


def main(path, controls=False):
    setup()
    d = pd.read_csv(path)
    # SOFA (AUROC ~0.64-0.68) is reported in the table and caption; plotting it would compress the learned models
    order = [m for m in MODELS if m in set(d["model"]) and m != "sofa"]
    if controls:
        fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6))
        axes, cax = axes[:2], axes[2]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharex=True)
    offsets = np.linspace(0.93, 1.07, len(order))
    for ax, (metric, title) in zip(axes, [("auroc", "A  AUROC"), ("auprc", "B  AUPRC")]):
        for k, m in enumerate(order):
            c, mk, lab = MODELS[m]
            g = d[d["model"] == m].sort_values("landmark")
            x = g["landmark"].values * offsets[k]
            if f"{metric}_lo" in g:
                ax.errorbar(x, g[metric], yerr=[g[metric] - g[f"{metric}_lo"], g[f"{metric}_hi"] - g[metric]],
                            fmt="none", ecolor=c, elinewidth=1, capsize=0)
            ax.plot(x, g[metric], color=c, marker=mk, markeredgecolor="white", markeredgewidth=0.8, label=lab,
                    lw=1.6)
        landmark_axis(ax)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel(metric.upper())
    if controls:
        panel_controls(cax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12),
               fontsize=8)
    fig.tight_layout()
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    save(fig, out / ("fig_benchmark_controls" if controls else "fig_benchmark"))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else ROOT / "results/tables/main/metrics.csv", controls="--controls" in sys.argv)
