"""Figure: what the models use (MIMIC-IV test patients).

A  LightGBM-plus TreeSHAP: share of total importance per concept and landmark (15 concepts with the highest mean
   share; cell text = rank among all concepts at that landmark).
B  Transport-schema LightGBM-plus: share of importance carried by the concepts that NWICU never records, against the
   loss in AUROC from the MIMIC-IV test set to NWICU (one point per landmark).
C  ObsGNN concept occlusion (mean absolute change in logit) against LightGBM-plus SHAP importance at 24 hours
   (drawn when results/tables/gnn_occlusion.csv exists).
Inputs: results/tables/{shap_concepts,shap_transport,gnn_occlusion,importance_agreement}.csv,
        results/tables/{transport/pooled,nwicu/metrics}.csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.plotstyle import INK, INK2, LANDMARKS, SLOTS, save, setup  # noqa: E402

T = ROOT / "results/tables"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#9cc3ef", SLOTS[0], "#123f7a"])
LABEL = {"age": "Age", "male": "Sex"}


def panel_heatmap(a, n=15):
    s = pd.read_csv(T / "shap_concepts.csv")
    top = s.groupby("concept")["share"].mean().sort_values(ascending=False).index[:n]
    share = s[s["concept"].isin(top)].pivot(index="concept", columns="landmark", values="share").loc[top]
    rank = s[s["concept"].isin(top)].pivot(index="concept", columns="landmark", values="rank").loc[top]
    im = a.imshow(100 * share.values, cmap=SEQ, aspect="auto", vmin=0)
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            v = share.values[i, j] / share.values.max()
            a.text(j, i, int(rank.values[i, j]), ha="center", va="center", fontsize=6.5,
                   color="white" if v > 0.55 else INK)
    a.set_xticks(range(len(LANDMARKS)))
    a.set_xticklabels([f"{L} h" for L in LANDMARKS])
    a.set_yticks(range(len(top)))
    a.set_yticklabels([LABEL.get(c, c) for c in top], fontsize=7.5)
    a.grid(False)
    a.set_xlabel("Landmark")
    for sp in a.spines.values():
        sp.set_visible(False)
    cb = plt.colorbar(im, ax=a, fraction=0.05, pad=0.02)
    cb.set_label("Share of total importance (%)", fontsize=7.5)
    cb.outline.set_visible(False)
    a.set_title("A  LightGBM-plus: importance by concept\n(cell = rank at that landmark)", loc="left",
                fontweight="bold", fontsize=9)


def panel_nwicu(b):
    t = pd.read_csv(T / "shap_transport.csv").set_index("landmark")
    p = pd.read_csv(T / "transport/pooled.csv")
    internal = p[(p["model"].str.startswith("lgbm_plus")) & (p["strategy"] == "internal_mimic")].set_index("landmark")
    nw = pd.read_csv(T / "nwicu/metrics.csv")
    nw = nw[nw["model"] == "lgbm_plus"].set_index("landmark")
    x = 100 * t.loc[LANDMARKS, "share_absent_in_nwicu"]
    y = internal.loc[LANDMARKS, "auroc"] - nw.loc[LANDMARKS, "auroc"]
    b.plot(x, y, color=SLOTS[1], lw=1.2, zorder=1)
    b.scatter(x, y, s=48, color=SLOTS[1], edgecolor="white", linewidth=1.2, zorder=2)
    for L, xi, yi in zip(LANDMARKS, x, y):
        b.annotate(f"{L} h", (xi, yi), xytext=(6, -3), textcoords="offset points", fontsize=7.5, color=INK2)
    b.set_xlabel("Importance on concepts absent in NWICU (%)")
    b.set_ylabel("AUROC loss, MIMIC-IV to NWICU")
    b.set_title("B  LightGBM-plus: missing concepts\nand loss of AUROC in NWICU", loc="left", fontweight="bold",
                fontsize=9)


def panel_gnn(c, L=24, letter="C"):
    f = T / "gnn_occlusion.csv"
    if not f.exists():
        c.axis("off")
        c.text(0.5, 0.5, "ObsGNN occlusion pending", ha="center", va="center", color=INK2)
        return
    g = pd.read_csv(f)
    s = pd.read_csv(T / "shap_concepts.csv")
    j = g[g["landmark"] == L].merge(s[s["landmark"] == L], on="concept")
    c.scatter(100 * j["share"], j["mean_abs_dlogit"], s=18, color=SLOTS[0], edgecolor="white", linewidth=0.6)
    # a few labelled points; labels sit in empty parts of the panel with thin leader lines
    spots = {"Temperature": (0.22, 0.95), "Heart rate": (0.22, 0.88), "WBC": (0.22, 0.81),
             "Blood urea nitrogen": (0.99, 0.30), "GCS motor": (0.99, 0.23)}
    for name, xy in spots.items():
        r = j[j["concept"] == name]
        if r.empty:
            continue
        r = r.iloc[0]
        c.scatter(100 * r["share"], r["mean_abs_dlogit"], s=22, color=SLOTS[1], edgecolor="white", linewidth=0.6,
                  zorder=3)
        c.annotate(name, (100 * r["share"], r["mean_abs_dlogit"]), xytext=xy, textcoords="axes fraction",
                   fontsize=6.8, color=INK, va="center", ha="right" if xy[0] > 0.5 else "left",
                   arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=1, shrinkB=3))
    c.set_xscale("log")
    c.set_yscale("log")
    agr = pd.read_csv(T / "importance_agreement.csv").set_index("landmark")
    c.set_xlabel(f"LightGBM-plus SHAP share at {L} h (%)")
    c.set_ylabel(f"ObsGNN occlusion effect at {L} h\n(mean |change in logit|)")
    c.set_title(f"{letter}  ObsGNN vs LightGBM-plus\n(Spearman ρ = {agr.loc[L, 'spearman']:.2f})", loc="left",
                fontweight="bold", fontsize=9)


def main(jamia=False):
    setup()
    if jamia:  # two panels; the missing-concept analysis has its own figure (scripts/fig_missing.py)
        fig, (a, c) = plt.subplots(1, 2, figsize=(8.6, 4.4), gridspec_kw={"width_ratios": [1.25, 1.0]})
        panel_heatmap(a)
        panel_gnn(c, letter="B")
        fig.tight_layout()
        (ROOT / "figures/jamia").mkdir(parents=True, exist_ok=True)
        save(fig, ROOT / "figures/jamia/fig_interpret")
        return
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11.6, 4.4), gridspec_kw={"width_ratios": [1.25, 0.9, 1.0]})
    panel_heatmap(a)
    panel_nwicu(b)
    panel_gnn(c)
    fig.tight_layout()
    save(fig, ROOT / "figures/fig_interpret")


if __name__ == "__main__":
    main(jamia="--jamia" in sys.argv)
