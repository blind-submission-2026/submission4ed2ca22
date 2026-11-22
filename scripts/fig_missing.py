"""Figure: concepts that NWICU never records and the loss of AUROC from MIMIC-IV to NWICU (JAMIA Figure 5).

A  LightGBM-plus (transport schema): AUROC in the MIMIC-IV test set with all 89 concepts, with the 16 concepts that
   NWICU never records removed, and for a model trained on the 73 concepts NWICU records; AUROC in NWICU for the
   89-concept and the 73-concept model, and for the 73-concept model in NWICU patients without COVID-19.
B  ObsGNN (transport schema): MIMIC-IV with all concepts and with the 16 concepts removed; NWICU.
C  Loss of AUROC from MIMIC-IV to NWICU, split into the part reproduced by removing the 16 concepts in MIMIC-IV
   (full minus masked) and the remainder (masked MIMIC-IV minus NWICU).
Inputs: results/tables/missing/auroc.csv, results/tables/covid/metrics.csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.plotstyle import INK2, LANDMARKS, MODELS, landmark_axis, save, setup  # noqa: E402


def line(ax, d, key, label, color, ls, marker, mfc=None):
    g = d[d["setting"] == key].sort_values("landmark")
    ax.errorbar(g["landmark"], g["auroc"], yerr=[g["auroc"] - g["lo"], g["hi"] - g["auroc"]], fmt="none",
                ecolor=color, elinewidth=0.8, alpha=0.6)
    ax.plot(g["landmark"], g["auroc"], color=color, ls=ls, marker=marker, mfc=mfc or color, mec=color, lw=1.6,
            label=label)


def main():
    setup()
    d = pd.read_csv(ROOT / "results/tables/missing/auroc.csv")
    cv = pd.read_csv(ROOT / "results/tables/covid/metrics.csv")
    cv = cv[(cv["model"] == "lgbm_plus_73") & (cv["group"] == "without COVID-19")]
    cv = cv.assign(setting="nwicu_lgbm73_nocovid")[["setting", "landmark", "auroc", "lo", "hi"]]
    d = pd.concat([d, cv], ignore_index=True)
    cl, cg, cn = MODELS["lgbm_plus"][0], MODELS["gnn"][0], "#4a3aa7"
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12.4, 4.1), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})

    line(a, d, "mimic_lgbm_full", "MIMIC-IV, all 89 concepts", cl, "-", "s")
    line(a, d, "mimic_lgbm_masked", "MIMIC-IV, 16 concepts removed", cl, "--", "s", "white")
    line(a, d, "mimic_lgbm73", "MIMIC-IV, trained on 73 concepts", cl, ":", "D", "white")
    line(a, d, "nwicu_lgbm89", "NWICU, 89-concept model", cn, "-", "o")
    line(a, d, "nwicu_lgbm73", "NWICU, 73-concept model", cn, ":", "D", "white")
    line(a, d, "nwicu_lgbm73_nocovid", "NWICU, 73-concept model,\npatients without COVID-19", cn, "-.", "^", "white")
    landmark_axis(a)
    a.set_ylabel("AUROC")
    a.set_title("A  LightGBM-plus", loc="left", fontweight="bold", fontsize=9)
    a.legend(fontsize=6.6, loc="lower left", ncol=1)

    line(b, d, "mimic_gnn_full", "MIMIC-IV, all 89 concepts", cg, "-", "o")
    line(b, d, "mimic_gnn_masked", "MIMIC-IV, 16 concepts removed", cg, "--", "o", "white")
    line(b, d, "nwicu_gnn89", "NWICU", cn, "-", "o")
    landmark_axis(b)
    b.set_ylabel("AUROC")
    b.set_title("B  ObsGNN", loc="left", fontweight="bold", fontsize=9)
    b.legend(fontsize=6.6, loc="lower left")
    lo = min(a.get_ylim()[0], b.get_ylim()[0])
    hi = max(a.get_ylim()[1], b.get_ylim()[1])
    a.set_ylim(lo, hi), b.set_ylim(lo, hi)

    p = d.pivot(index="landmark", columns="setting", values="auroc")
    x = np.arange(len(LANDMARKS))
    w = 0.38
    for k, (m, col, lab) in enumerate([("lgbm", cl, "LightGBM-plus"), ("gnn", cg, "ObsGNN")]):
        nw = "nwicu_lgbm89" if m == "lgbm" else "nwicu_gnn89"
        part = (p[f"mimic_{m}_full"] - p[f"mimic_{m}_masked"]).values
        rest = (p[f"mimic_{m}_masked"] - p[nw]).values
        xs = x + (k - 0.5) * w
        c.bar(xs, part, w * 0.92, color=col, label=f"{lab}: reproduced by removing the 16 concepts")
        c.bar(xs, rest, w * 0.92, bottom=part, color="white", edgecolor=col, hatch="///", lw=0.8,
              label=f"{lab}: remainder")
        for xi, pa, re_ in zip(xs, part, rest):
            c.text(xi, pa + re_ + 0.003, f"{100 * pa / (pa + re_):.0f}%", ha="center", fontsize=6.3, color=INK2)
    c.set_xticks(x)
    c.set_xticklabels([f"{h} h" for h in LANDMARKS])
    c.set_xlabel("Landmark (hours after sepsis onset)")
    c.set_ylabel("Loss of AUROC, MIMIC-IV to NWICU")
    c.set_title("C  Share of the loss reproduced in MIMIC-IV", loc="left", fontweight="bold", fontsize=9)
    c.legend(fontsize=6.4, loc="upper left")
    c.set_ylim(0, max((p["mimic_gnn_full"] - p["nwicu_gnn89"]).max(), (p["mimic_lgbm_full"] - p["nwicu_lgbm89"]).max())
               * 1.45)
    c.grid(axis="x", visible=False)
    fig.tight_layout()
    (ROOT / "figures/jamia").mkdir(parents=True, exist_ok=True)
    save(fig, ROOT / "figures/jamia/fig_missing")


if __name__ == "__main__":
    main()
