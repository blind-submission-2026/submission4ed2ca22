"""Figure 4 (Act 2). Dual-continent counterfactual masking decomposition of cross-system AUROC loss.

A  NWICU (16 never-recorded concepts): concept-group attribution of predicted AUROC loss on MIMIC-IV (LightGBM-plus).
B  Cross-architecture vulnerability on MIMIC-IV (48 h, 95% CI): masking NWICU's 16 concepts vs SICdb's 6 concepts,
   showing ~100% GCS attribution for SICdb (non-GCS 3 concepts = 0.000 across all 4 families) and ~2x deeper sensitivity.
C  NWICU: share of observed transfer drop reproduced by masking the 16 absent concepts across all 4 model families.
D  European SICdb: left, share of transfer drop reproduced in general ICU wards (CWIN/INBD, mortality 18.1%) across
   4 families; right, case-mix spectrum contrast between all SICdb (incl. postoperative IMC, mortality 10.9%) and
   general ICU wards (LightGBM-plus, 24 h & 96 h).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import (FAMILIES, FULL_W, INK, INK2, LIGHT, LM, MM, MODELS, MUTED, OI, T, ax_mm, dodge, letter_mm,  # noqa
                    lm_axis, model_handles, save, text_mm)

H = 136


def panel_a(fig):
    g = pd.read_csv(T / "missing/groups.csv")
    letter_mm(fig, 3, 12.5, "A", "NWICU (16 absent): concept-group attribution (MIMIC-IV)")
    ax = ax_mm(fig, 16, 19.5, 68, 40)
    spec = [
        ("All 16 concepts", "All 16 combined", INK, "s", "--"),
        ("Glasgow Coma Scale", "GCS (3)", OI["vermillion"], "o", "-"),
        ("Oxygen and ventilation", "O2 & ventilation (3)", OI["skyblue"], "^", "-"),
        ("Other", "Other labs & CVP (5)", OI["grey"], "D", "-"),
        ("Arterial blood gases", "Arterial blood gas (5)", OI["blue"], "v", "-"),
    ]
    for k, (grp, lab, col, mk, ls) in enumerate(spec):
        sub = g[g.group == grp].set_index("landmark").reindex(LM)
        x = np.arange(6) + dodge(k, len(spec), 0.10)
        ax.errorbar(x, sub["loss"], yerr=[sub["loss"] - sub["lo"], sub["hi"] - sub["loss"]],
                    color=col, marker=mk, ls=ls, ms=3.2, capsize=1.1, elinewidth=0.55, lw=1.0,
                    mfc="white" if ls == "--" else col, mec=col if ls == "--" else "white", mew=0.5 if ls == "--" else 0.3,
                    label=lab)
    ax.axhline(0, color=MUTED, lw=0.5)
    ax.annotate("GCS alone: 60–66%\nof 16-concept loss",
                xy=(2.85, 0.035), xytext=(2.6, 0.019), ha="center", va="center",
                fontsize=5.6, color=OI["vermillion"],
                arrowprops=dict(arrowstyle="->", lw=0.55, color=OI["vermillion"]))
    lm_axis(ax)
    ax.set_ylabel("Predicted ΔAUROC loss (95% CI)")
    ax.set_ylim(-0.008, 0.102)
    ax.legend(loc="upper left", fontsize=5.7, handlelength=1.8, labelspacing=0.28, borderaxespad=0.15)


def panel_b(fig):
    dp = pd.read_csv(T / "phase3_deep_masking/drops_paired.csv")
    dp = dp[dp.comparison.str.contains("full -") & (dp.landmark == 48)]
    letter_mm(fig, 90, 12.5, "B", "Architecture vulnerability & ~100% GCS attribution (48 h)")
    ax = ax_mm(fig, 103, 19.5, 68, 40)
    scens = [("masked_nwicu16", "NWICU\n16 absent"), ("masked_sicdb6", "SICdb\n6 absent"),
             ("masked_gcs3", "GCS only\n(3 of 6)"), ("masked_non_gcs3", "Non-GCS\n(PT/Cort/TIBC)")]
    bw = 0.18
    for m_i, mkey in enumerate(FAMILIES):
        lab, col, _ = MODELS[mkey]
        xs = np.arange(len(scens)) + dodge(m_i, 4, bw)
        ys, lo, hi = [], [], []
        for sc, _ in scens:
            row = dp[(dp.model == mkey) & (dp.scenario == sc)].iloc[0]
            ys.append(row["drop"])
            lo.append(max(0, row["drop"] - row["lo"]))
            hi.append(max(0, row["hi"] - row["drop"]))
        ax.bar(xs, ys, width=bw * 0.9, color=col, alpha=0.88, yerr=[lo, hi],
               error_kw=dict(ecolor=INK, elinewidth=0.55, capsize=1.2, capthick=0.55))
    ax.axhline(0, color=INK2, lw=0.55)
    ax.set_xticks(range(len(scens)))
    ax.set_xticklabels([s[1] for s in scens], fontsize=6.0)
    ax.set_ylabel("Predicted ΔAUROC drop (48 h)")
    ax.set_ylim(-0.006, 0.126)
    ax.annotate("All 4 models:\n~100% from GCS,\n0.000 from non-GCS",
                xy=(2.98, 0.006), xytext=(2.88, 0.098), ha="center", va="center", fontsize=5.6, color=INK,
                arrowprops=dict(arrowstyle="->", lw=0.55, color=INK2, connectionstyle="arc3,rad=-0.10"))
    ax.annotate("GRU-D ~2×\ntree drop", xy=(1.09, 0.074), xytext=(1.55, 0.112), ha="center", va="center",
                fontsize=5.5, color=INK2, arrowprops=dict(arrowstyle="->", lw=0.5, color=INK2))


def panel_c(fig):
    sh = pd.read_csv(T / "phase3_deep_masking/share_summary.csv").query("target == 'NWICU'")
    letter_mm(fig, 3, 73.5, "C", "NWICU: share of transfer drop explained by 16 absent concepts")
    ax = ax_mm(fig, 16, 80, 68, 41)
    ax.axhspan(50, 100, color=LIGHT, alpha=0.45, lw=0, zorder=0)
    ax.axhline(100, color=MUTED, ls="--", lw=0.6, zorder=1)
    ax.axhline(50, color=MUTED, ls=":", lw=0.55, zorder=1)
    for k, key in enumerate(FAMILIES):
        g = sh[sh.model == key].set_index("landmark").reindex(LM)
        lab, col, mk = MODELS[key]
        x = np.arange(6) + dodge(k, 4, 0.13)
        y = 100 * g["share"].values
        ylo = np.clip(100 * g["share_lo"].values, 0, 125)
        yhi = np.clip(100 * g["share_hi"].values, 0, 125)
        ax.errorbar(x, y, yerr=[y - ylo, yhi - y], color=col, marker=mk, ms=3.4, capsize=1.1,
                    elinewidth=0.55, lw=1.05, mec="white", mew=0.3, zorder=3)
    ax.text(0.03, 0.06, "Early loss (3–12 h): 64–80% schema gap\nLate loss (96 h): case-mix / COVID-19 shift grows",
            transform=ax.transAxes, fontsize=5.7, color=INK2, va="bottom")
    lm_axis(ax)
    ax.set_ylabel("Share of transfer drop explained (%)")
    ax.set_ylim(0, 125)
    ax.set_yticks([0, 25, 50, 75, 100, 125])


def panel_d(fig):
    sh = pd.read_csv(T / "phase3_deep_masking/share_summary.csv").query("target == 'SICdb_ICU_wards'")
    dec = pd.read_csv(T / "missing_sicdb/decomposition.csv").set_index("landmark")
    letter_mm(fig, 90, 73.5, "D", "European SICdb: general ICU wards vs all-cohort spectrum")

    # Left: share explained in general ICU wards (CWIN/INBD, mortality 18.1%) across 4 families
    ax = ax_mm(fig, 103, 80, 41, 41)
    ax.axhspan(50, 100, color=LIGHT, alpha=0.45, lw=0, zorder=0)
    ax.axhline(100, color=MUTED, ls="--", lw=0.6, zorder=1)
    ax.axhline(50, color=MUTED, ls=":", lw=0.55, zorder=1)
    for k, key in enumerate(FAMILIES):
        g = sh[sh.model == key].set_index("landmark").reindex(LM)
        lab, col, mk = MODELS[key]
        x = np.arange(6) + dodge(k, 4, 0.13)
        y = 100 * g["share"].values
        ylo = np.clip(100 * g["share_lo"].values, 0, 125)
        yhi = np.clip(100 * g["share_hi"].values, 0, 125)
        ax.errorbar(x, y, yerr=[y - ylo, yhi - y], color=col, marker=mk, ms=3.0, capsize=1.0,
                    elinewidth=0.5, lw=0.95, mec="white", mew=0.3, zorder=3)
    ax.text(0.04, 0.04, "General ICU wards\n(CWIN/INBD; 18.1% mort.)", transform=ax.transAxes,
            fontsize=5.4, color=INK2, va="bottom")
    lm_axis(ax)
    ax.set_ylabel("Share of transfer drop (%)")
    ax.set_ylim(0, 125)
    ax.set_yticks([0, 25, 50, 75, 100, 125])

    # Right: All SICdb (10.9% mortality, incl. IMC) vs ICU wards (18.1%) observed vs predicted drop (LightGBM-plus)
    ax2 = ax_mm(fig, 152, 80, 20, 41)
    # 4 bars: 24h All, 24h ICU, 96h All, 96h ICU (observed drop bars) + predicted drop marker/line
    ys = [3, 2, 0.8, -0.2]
    obs = [dec.loc[24, "actual_drop_all"], dec.loc[24, "actual_drop_icu"],
           dec.loc[96, "actual_drop_all"], dec.loc[96, "actual_drop_icu"]]
    pred = [dec.loc[24, "pred_drop_6"], dec.loc[24, "pred_drop_6"],
            dec.loc[96, "pred_drop_6"], dec.loc[96, "pred_drop_6"]]
    cols = ["#A7D7C5", OI["green"], "#A7D7C5", OI["green"]]
    ax2.barh(ys, obs, height=0.68, color=cols, ec="none")
    for yv, pv, ov in zip(ys, pred, obs):
        ax2.plot([pv, pv], [yv - 0.36, yv + 0.36], color=OI["vermillion"], lw=1.4, zorder=4)
        ax2.text(max(ov, pv) + 0.004, yv, f"{ov:.3f}", va="center", ha="left", fontsize=5.3, color=INK)
    ax2.set_yticks(ys)
    ax2.set_yticklabels(["24 h\nAll", "24 h\nICU", "96 h\nAll", "96 h\nICU"], fontsize=5.6)
    ax2.tick_params(axis="y", length=0, pad=2)
    ax2.set_xlim(0, 0.132)
    ax2.set_xticks([0, 0.05, 0.10])
    ax2.set_xticklabels(["0", "0.05", "0.10"], fontsize=5.8)
    ax2.set_xlabel("ΔAUROC drop\n(LightGBM-plus)")
    ax2.set_ylim(-0.85, 3.75)
    hs = [
        Patch(fc="#A7D7C5", label="All SICdb"),
        Patch(fc=OI["green"], label="ICU wards"),
        Line2D([], [], color=OI["vermillion"], lw=1.4, label="Pred. (6 abs.)"),
    ]
    ax2.legend(handles=hs, loc="upper right", bbox_to_anchor=(1.05, 1.08), fontsize=5.1,
               handlelength=1.0, labelspacing=0.2, borderaxespad=0)


def main():
    fig = plt.figure(figsize=(FULL_W, H * MM))
    fig.legend(handles=model_handles(FAMILIES), loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=4,
               fontsize=6.3, handlelength=1.8, columnspacing=1.5, borderaxespad=0.1)
    panel_a(fig)
    panel_b(fig)
    panel_c(fig)
    panel_d(fig)
    save(fig, "Figure4")


if __name__ == "__main__":
    main()
