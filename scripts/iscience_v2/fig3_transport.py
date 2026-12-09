"""Figure 3 (Act 1/2). Cross-continental zero-shot transport across 159 US hospitals, NWICU, and European SICdb.

A  eICU-CRD (159 held-out US hospitals, 3-seed ensembles): left, REML pooled AUROC (95% CI) over 3–96 h with
   LightGBM-plus REML/HKSJ 95% prediction interval and hospital-recorded APACHE IVa benchmark; right, hospital-level
   heterogeneity at 24 h (k = 93 hospitals with ≥5 deaths; 95% CI thick bar, 95% HKSJ PI thin bar).
B  NWICU (Chicago, USA; 16 concepts never recorded): zero-shot AUROC (95% CI) vs MIMIC-IV 89-concept reference.
C  SICdb (Salzburg, Europe; 6 concepts never recorded): zero-shot AUROC (95% CI) vs native SAPS 3 and MIMIC-IV ref.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import (FAMILIES, FULL_W, INK, INK2, LM, MM, MODELS, MUTED, OI, SCORE_C, T, ax_mm, dodge, letter_mm,  # noqa
                    lm_axis, model_handles, save, text_mm)

H = 132


def mimic_ref():
    p = pd.read_csv(T / "transport_3seed/pooled.csv")
    return p[(p.strategy == "internal_mimic") & (p.model == "lgbm_plus")].set_index("landmark").reindex(LM)["auroc"]


def panel_a(fig, mref):
    reml = pd.read_csv(T / "transport_3seed/meta_reml.csv").query("strategy == 'zero_shot'")
    hosp = pd.read_csv(T / "transport_3seed/hospital_auroc.csv").query("strategy == 'zero_shot' and landmark == 24")
    ap = pd.read_csv(T / "transport_3seed/apache_paired_3seed.csv").query("model == 'lgbm_plus'").set_index("landmark")

    letter_mm(fig, 3, 12.5, "A", "eICU-CRD (159 held-out US hospitals): zero-shot 3-seed REML pooled AUROC and hospital heterogeneity")

    # Left: time course across 3-96 h + 95% PI ribbon for LightGBM-plus + APACHE IVa
    ax = ax_mm(fig, 16, 19.5, 82, 40)
    ax.plot(range(6), mref.values, color=MUTED, ls=":", lw=0.9, zorder=1)
    gl = reml[reml.model == "lgbm_plus"].set_index("landmark").reindex(LM)
    ax.fill_between(range(6), gl["pi_lo"], gl["pi_hi"], color=MODELS["lgbm_plus"][1], alpha=0.12, lw=0, zorder=1)
    for k, key in enumerate(FAMILIES):
        g = reml[reml.model == key].set_index("landmark").reindex(LM)
        lab, col, mk = MODELS[key]
        x = np.arange(6) + dodge(k, 4, 0.13)
        ax.errorbar(x, g["pooled"], yerr=[g["pooled"] - g["ci_lo"], g["ci_hi"] - g["pooled"]],
                    color=col, marker=mk, ms=3.4, capsize=1.2, elinewidth=0.6, lw=1.05, mec="white", mew=0.3, zorder=3)
    # APACHE IVa at 24, 48, 96 h (indices 3, 4, 5)
    ap_sub = ap.reindex([24, 48, 96])
    ax.errorbar([3, 4, 5], ap_sub["apache_auroc"],
                yerr=[ap_sub["apache_auroc"] - ap_sub["apache_lo"], ap_sub["apache_hi"] - ap_sub["apache_auroc"]],
                color=SCORE_C, ls="--", marker="D", mfc="white", mec=SCORE_C, ms=3.5, capsize=1.3,
                elinewidth=0.65, lw=0.95, zorder=4)
    ax.annotate("vs APACHE IVa:\nΔ +0.047 to +0.098\n(24–96 h, p < 0.001)",
                xy=(4, ap_sub.loc[48, "apache_auroc"] - 0.006), xytext=(2.15, 0.678),
                fontsize=5.8, color=INK, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", lw=0.55, color=INK2, connectionstyle="arc3,rad=0.12"))
    ax.text(5.2, mref.iloc[-1] + 0.005, "MIMIC-IV ref.", ha="right", va="bottom", fontsize=5.6, color=INK2, style="italic")
    lm_axis(ax)
    ax.set_ylabel("AUROC (REML pooled, 95% CI)")
    ax.set_ylim(0.64, 0.895)
    hs = [
        Patch(fc=MODELS["lgbm_plus"][1], alpha=0.18, ec="none", label="LightGBM-plus 95% PI"),
        Line2D([], [], color=SCORE_C, ls="--", marker="D", mfc="white", mec=SCORE_C, ms=3.3, lw=0.95, label="APACHE IVa"),
    ]
    ax.legend(handles=hs, loc="lower left", fontsize=5.8, handlelength=1.8, labelspacing=0.35, borderaxespad=0.2)

    # Right: 24 h hospital-level distribution (k = 93 hospitals) + REML CI & HKSJ PI
    ax2 = ax_mm(fig, 118, 19.5, 53, 40)
    rng = np.random.default_rng(7)
    order = FAMILIES
    ap24 = ap.loc[24, "apache_auroc"]
    ax2.axvline(ap24, color=SCORE_C, ls="--", lw=0.75, zorder=1)
    ax2.text(ap24 - 0.007, 3.68, f"APACHE IVa\n({ap24:.3f})", ha="right", va="top", fontsize=5.5, color=INK2)
    for idx, key in enumerate(order):
        yv = len(order) - 1 - idx
        lab, col, mk = MODELS[key]
        hsub = hosp[hosp.model == key]
        jit = rng.uniform(-0.17, 0.17, size=len(hsub))
        sz = np.clip(np.sqrt(hsub["n"].values) * 0.52, 3.5, 18)
        ax2.scatter(hsub["auroc"], np.full(len(hsub), yv) + jit, s=sz, color=col, alpha=0.20, ec="none", zorder=2)
        row = reml[(reml.model == key) & (reml.landmark == 24)].iloc[0]
        ax2.plot([row["pi_lo"], row["pi_hi"]], [yv, yv], color=INK, lw=0.85, zorder=4)
        ax2.plot([row["pi_lo"], row["pi_lo"]], [yv - 0.09, yv + 0.09], color=INK, lw=0.85, zorder=4)
        ax2.plot([row["pi_hi"], row["pi_hi"]], [yv - 0.09, yv + 0.09], color=INK, lw=0.85, zorder=4)
        ax2.plot([row["ci_lo"], row["ci_hi"]], [yv, yv], color=col, lw=2.8, solid_capstyle="butt", zorder=5)
        ax2.plot(row["pooled"], yv, marker=mk, ms=4.2, color=col, mec="white", mew=0.45, zorder=6)
        ax2.text(1.015, yv, f"{row['pooled']:.3f}\n[{row['pi_lo']:.2f}–{row['pi_hi']:.2f}]",
                 ha="right", va="center", fontsize=5.4, color=INK)
    ax2.set_yticks(range(len(order)))
    ax2.set_yticklabels([MODELS[k][0] for k in order[::-1]], fontsize=6.2)
    ax2.set_xlim(0.62, 1.02)
    ax2.set_xticks([0.65, 0.75, 0.85, 0.95])
    ax2.set_ylim(-0.55, 3.82)
    ax2.set_xlabel("Hospital AUROC at 24 h (k = 93)")
    ax2.text(1.00, 1.01, "REML [95% PI]", transform=ax2.transAxes, ha="right", va="bottom", fontsize=5.6, color=INK2)


def panel_b(fig, mref):
    nw = pd.read_csv(T / "nwicu/metrics.csv")
    letter_mm(fig, 3, 73.5, "B", "NWICU (Chicago, USA; 16 absent): zero-shot")
    ax = ax_mm(fig, 16, 80, 68, 41)
    ax.plot(range(6), mref.values, color=MUTED, ls=":", lw=0.9, zorder=1)
    for k, key in enumerate(FAMILIES):
        g = nw[nw.model == key].set_index("landmark").reindex(LM)
        lab, col, mk = MODELS[key]
        x = np.arange(6) + dodge(k, 4, 0.13)
        ax.errorbar(x, g["auroc"], yerr=[g["auroc"] - g["auroc_lo"], g["auroc_hi"] - g["auroc"]],
                    color=col, marker=mk, ms=3.4, capsize=1.2, elinewidth=0.6, lw=1.05, mec="white", mew=0.3, zorder=3)
    l24 = nw[(nw.model == "lgbm_plus") & (nw.landmark == 24)]["auroc"].iloc[0]
    ax.annotate("", xy=(2.82, l24 + 0.005), xytext=(2.82, mref.loc[24] - 0.004),
                arrowprops=dict(arrowstyle="<->", lw=0.65, color=INK2))
    ax.text(2.68, (l24 + mref.loc[24]) / 2, f"−{mref.loc[24] - l24:.3f}", ha="right", va="center", fontsize=5.9, color=INK)
    ax.text(5.2, mref.iloc[-1] + 0.005, "MIMIC-IV ref.", ha="right", va="bottom", fontsize=5.6, color=INK2, style="italic")
    ax.text(0.03, 0.05, "LightGBM-plus leads all deep models\nat all 6 landmarks (17/18 pairs p < 0.05)",
            transform=ax.transAxes, fontsize=5.9, color=INK2, va="bottom")
    lm_axis(ax)
    ax.set_ylabel("AUROC (95% CI)")
    ax.set_ylim(0.63, 0.895)


def panel_c(fig, mref):
    sc = pd.read_csv(T / "sicdb/saps3_auroc.csv")
    letter_mm(fig, 90, 73.5, "C", "SICdb (Salzburg, Europe; 6 absent): vs SAPS 3")
    ax = ax_mm(fig, 103, 80, 68, 41)
    ax.plot(range(6), mref.values, color=MUTED, ls=":", lw=0.9, zorder=1)
    for k, key in enumerate(FAMILIES):
        g = sc[sc.model == key].set_index("landmark").reindex(LM)
        lab, col, mk = MODELS[key]
        x = np.arange(6) + dodge(k, 4, 0.13)
        ax.errorbar(x, g["auroc"], yerr=[g["auroc"] - g["auroc_lo"], g["auroc_hi"] - g["auroc"]],
                    color=col, marker=mk, ms=3.4, capsize=1.2, elinewidth=0.6, lw=1.05, mec="white", mew=0.3, zorder=3)
    sp = sc[sc.model == "SAPS 3"].set_index("landmark").reindex(LM)
    ax.errorbar(np.arange(6), sp["auroc"], yerr=[sp["auroc"] - sp["auroc_lo"], sp["auroc_hi"] - sp["auroc"]],
                color=SCORE_C, ls="--", marker="D", mfc="white", mec=SCORE_C, ms=3.4, capsize=1.2,
                elinewidth=0.65, lw=0.95, zorder=4)
    l24 = sc[(sc.model == "lgbm_plus") & (sc.landmark == 24)]["auroc"].iloc[0]
    s24 = sp.loc[24, "auroc"]
    ax.annotate("", xy=(2.88, s24 + 0.006), xytext=(2.88, l24 - 0.005),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color=MODELS["lgbm_plus"][1]))
    ax.text(2.78, 0.836, f"+{l24 - s24:.3f}", ha="right", va="center", fontsize=6.0,
            fontweight="bold", color=MODELS["lgbm_plus"][1])
    ax.text(5.2, mref.iloc[-1] + 0.005, "MIMIC-IV ref.", ha="right", va="bottom", fontsize=5.6, color=INK2, style="italic")
    ax.text(0.03, 0.05, "LightGBM-plus beats SAPS 3 at 6–96 h\n(+0.045–0.047 at 24–96 h, p < 0.001);\nno deep model significantly beats SAPS 3",
            transform=ax.transAxes, fontsize=5.8, color=INK2, va="bottom")
    lm_axis(ax)
    ax.set_ylabel("AUROC (95% CI)")
    ax.set_ylim(0.63, 0.895)
    hs = [Line2D([], [], color=SCORE_C, ls="--", marker="D", mfc="white", mec=SCORE_C, ms=3.3, lw=0.95, label="Native SAPS 3")]
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.01, 0.25), fontsize=5.9, handlelength=1.8, borderaxespad=0.1)


def main():
    mref = mimic_ref()
    fig = plt.figure(figsize=(FULL_W, H * MM))
    hs = model_handles(FAMILIES) + [Line2D([], [], color=MUTED, ls=":", lw=0.95, label="MIMIC-IV 89-concept ref.")]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=5, fontsize=6.3,
               handlelength=1.8, columnspacing=1.3, borderaxespad=0.1)
    panel_a(fig, mref)
    panel_b(fig, mref)
    panel_c(fig, mref)
    save(fig, "Figure3")


if __name__ == "__main__":
    main()
