"""Figure: information parity reverses the apparent early advantage of the graph model.

Paired AUROC difference (HeteroTransGNN - LightGBM-summary) with 95% bootstrap CI per landmark, under the original
asymmetric protocol and under information parity. Input: results/tables/secondary/parity.csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.plotstyle import INK2, SLOTS, landmark_axis, save, setup  # noqa: E402


def main():
    setup()
    d = pd.read_csv(ROOT / "results/tables/secondary/parity.csv")
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.axhline(0, color=INK2, lw=1)
    styles = {"asymmetric comparison": (SLOTS[1], "s", 0.94,
                                                 "Asymmetric: comparator restricted to post-onset data"),
              "information parity": (SLOTS[0], "o", 1.06, "Information parity: identical input window")}
    for proto, (c, mk, shift, lab) in styles.items():
        g = d[d["protocol"] == proto].sort_values("landmark")
        x = g["landmark"].values * shift
        ax.errorbar(x, g["diff"], yerr=[g["diff"] - g["lo"], g["hi"] - g["diff"]], fmt="none", ecolor=c,
                    elinewidth=1.5, capsize=0)
        ax.plot(x, g["diff"], color=c, marker=mk, markeredgecolor="white", markeredgewidth=1, label=lab)
    landmark_axis(ax)
    ax.set_ylabel("ΔAUROC, graph model − LightGBM\n(paired bootstrap, 95% CI)")
    ax.legend(loc="lower right", fontsize=8)
    ax.annotate("Graph model better", xy=(0.01, 0.97), xycoords="axes fraction", va="top", fontsize=8, color=INK2)
    ax.annotate("Graph model worse", xy=(0.01, 0.03), xycoords="axes fraction", va="bottom", fontsize=8,
                color=INK2)
    lim = np.abs(d[["lo", "hi"]].values).max() * 1.15
    ax.set_ylim(-lim, lim)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    save(fig, out / "fig_parity")


if __name__ == "__main__":
    main()
