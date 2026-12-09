"""Supplemental Figure S2. Demoted ObsGNN graph-structure controls, State-node GNN, and architectural ablations.

A  MIMIC-IV internal discrimination of ObsGNN vs structural controls (random edges, no variable-interaction edges,
   State-node GNN) across 3–96 h (non-strawman verification of the graph architecture).
B  Architectural ablations of State-node GNN (TransformerConv baseline): mean ΔAUROC across all 6 landmarks (95% CI).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import FULL_W, INK, INK2, LIGHT, LM, MM, MODELS, MUTED, OI, T, ax_mm, dodge, letter_mm, lm_axis, save  # noqa

H = 88


def main():
    cm = pd.read_csv(T / "controls/metrics.csv")
    ab = pd.read_csv(T / "ablation.csv").sort_values("dmean", ascending=True).reset_index(drop=True)

    fig = plt.figure(figsize=(FULL_W, H * MM))

    # Panel A: structural controls over 3-96 h
    letter_mm(fig, 3, 5.5, "A", "ObsGNN vs structural controls (MIMIC-IV)")
    ax = ax_mm(fig, 16, 12, 62, 60)
    spec = [
        ("gnn", "ObsGNN (full)", OI["blue"], "o", "-"),
        ("ctrl_novar", "No var–var edges", OI["skyblue"], "^", "--"),
        ("ctrl_random", "Random edges", OI["orange"], "s", ":"),
        ("gnn_state", "State-node GNN", OI["grey"], "D", "-."),
    ]
    for k, (mkey, lab, col, mk, ls) in enumerate(spec):
        g = cm[cm.model == mkey].set_index("landmark").reindex(LM)
        x = np.arange(6) + dodge(k, len(spec), 0.12)
        ax.errorbar(x, g["auroc"], yerr=[g["auroc"] - g["auroc_lo"], g["auroc_hi"] - g["auroc"]],
                    color=col, marker=mk, ls=ls, ms=3.4, capsize=1.2, elinewidth=0.6, lw=1.05,
                    mec="white", mew=0.3, label=lab)
    lm_axis(ax)
    ax.set_ylabel("AUROC (95% CI)")
    ax.set_ylim(0.808, 0.898)
    ax.legend(loc="lower right", fontsize=5.8, handlelength=2.0, labelspacing=0.3, borderaxespad=0.2)
    ax.text(0.03, 0.96, "3 h Δ vs random: +0.012 (p < 0.001)\n24 h Δ vs State-node: +0.009 (p = 0.004)",
            transform=ax.transAxes, fontsize=5.5, color=INK2, va="top")

    # Panel B: State-node GNN architectural ablations (mean ΔAUROC across 6 landmarks)
    letter_mm(fig, 86, 5.5, "B", "State-node GNN architectural ablations")
    ax2 = ax_mm(fig, 124, 12, 47, 60)
    ax2.axvline(0, color=INK2, lw=0.65)
    y = np.arange(len(ab))
    cols = [OI["vermillion"] if v < -0.01 else (OI["blue"] if v > 0.003 else OI["grey"]) for v in ab["dmean"]]
    ax2.barh(y, ab["dmean"], height=0.62, color=cols, alpha=0.88)
    ax2.errorbar(ab["dmean"], y, xerr=[ab["dmean"] - ab["dmean_lo"], ab["dmean_hi"] - ab["dmean"]],
                 fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5)
    short = {
        "Edge attributes: none": "No edge attributes",
        "GraphSAGE (cannot use edge attributes)": "GraphSAGE (no edge attr.)",
        "Concept init: zero (no variable identity)": "Zero concept init",
        "Edge attributes: value only": "Edge attr.: value only",
        "1 layer": "1 GNN layer",
        "Concept init: Bio-ClinicalBERT, trainable": "Bio-ClinicalBERT (train.)",
        "Concept init: random, frozen": "Random init (frozen)",
        "Concept init: learned embedding": "Learned concept emb.",
        "3 layers": "3 GNN layers",
        "Extended edge attributes + whole-window look-back": "Extended edge + full win.",
        "No history edges": "No history edges",
        "GATv2 instead of graph transformer": "GATv2 vs Transformer",
    }
    ax2.set_yticks(y)
    ax2.set_yticklabels([short.get(a, a) for a in ab["ablation"]], fontsize=5.6)
    ax2.set_xlim(-0.098, 0.022)
    ax2.set_xlabel("Mean ΔAUROC vs State-node GNN (95% CI)")

    save(fig, "FigureS2_obsgnn_ablation")


if __name__ == "__main__":
    main()
