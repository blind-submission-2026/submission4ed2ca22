"""Figure 5 (Act 3). Zero-target-data pre-deployment paradigm: symmetric retraining and quantitative drop law.

A  NWICU (73-concept source-subset retraining): paired AUROC recovery (retrained − direct 89-concept, 95% CI)
   across all 4 model families (24/24 model-landmarks improved, all p ≤ 0.021).
B  European SICdb (83-concept source-subset retraining): paired AUROC recovery across all 4 model families,
   showing monotonic 24–96 h gains (up to +0.064) and LightGBM-plus remaining #1 at all 6 landmarks.
C  Quantitative schema-audit law & 5-scenario stress test: left, 5 realistic EHR gap scenarios on 159 eICU-CRD
   hospitals (predicted vs observed drop and zero-data retrain recovery); right, source-predicted vs target-observed
   AUROC drop across eICU simulated (n = 30, r = 0.940) + real NWICU and SICdb (n = 42, Spearman ρ = 0.916).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import (COHORTS, FAMILIES, FULL_W, INK, INK2, LIGHT, LM, MM, MODELS, MUTED, OI, T, ax_mm, dodge,  # noqa
                    letter_mm, lm_axis, model_handles, save, text_mm)

H = 136


def panel_ab(fig):
    rp = pd.read_csv(T / "symmetric_retrain/recovery_paired.csv")
    mt = pd.read_csv(T / "symmetric_retrain/metrics.csv")

    # Panel A: NWICU 73-concept retrain
    letter_mm(fig, 3, 12.5, "A", "NWICU (73-concept retrain): zero-target-data recovery")
    ax = ax_mm(fig, 16, 19.5, 68, 40)
    ax.axhline(0, color=INK2, lw=0.65)
    sub = rp[rp.target == "NWICU"]
    for k, key in enumerate(FAMILIES):
        g = sub[sub.model == key].set_index("landmark").reindex(LM)
        lab, col, mk = MODELS[key]
        x = np.arange(6) + dodge(k, 4, 0.13)
        ax.errorbar(x, g["diff"], yerr=[g["diff"] - g["lo"], g["hi"] - g["diff"]],
                    color=col, marker=mk, ms=3.4, capsize=1.2, elinewidth=0.6, lw=1.05, mec="white", mew=0.3)
    ax.text(0.03, 0.96, "24/24 model–landmarks improved (all p ≤ 0.021)\n24 h post-retrain: LGBM 0.798 (#1) · GRU-D 0.793",
            transform=ax.transAxes, fontsize=5.6, color=INK2, va="top")
    lm_axis(ax)
    ax.set_ylabel("ΔAUROC recovery (retrained − direct)")
    ax.set_ylim(-0.045, 0.082)

    # Panel B: SICdb 83-concept retrain
    letter_mm(fig, 90, 12.5, "B", "European SICdb (83-concept retrain): zero-target-data recovery")
    ax2 = ax_mm(fig, 103, 19.5, 68, 40)
    ax2.axhline(0, color=INK2, lw=0.65)
    sub2 = rp[rp.target == "SICdb_all"]
    for k, key in enumerate(FAMILIES):
        g = sub2[sub2.model == key].set_index("landmark").reindex(LM)
        lab, col, mk = MODELS[key]
        x = np.arange(6) + dodge(k, 4, 0.13)
        ax2.errorbar(x, g["diff"], yerr=[g["diff"] - g["lo"], g["hi"] - g["diff"]],
                     color=col, marker=mk, ms=3.4, capsize=1.2, elinewidth=0.6, lw=1.05, mec="white", mew=0.3)
    ax2.text(0.03, 0.96, "Deep models recover +0.055–0.064 at 96 h\nLGBM-plus: no early dip, #1 at all 6 landmarks\n(24 h 0.865, +0.055 vs SAPS 3)",
             transform=ax2.transAxes, fontsize=5.5, color=INK2, va="top")
    lm_axis(ax2)
    ax2.set_ylabel("ΔAUROC recovery (retrained − direct)")
    ax2.set_ylim(-0.045, 0.082)


def panel_c(fig):
    sp = pd.read_csv(T / "stress_test/stress_paired.csv")
    lv = pd.read_csv(T / "stress_test/law_validation.csv")
    lc = pd.read_csv(T / "stress_test/law_correlation.csv")

    letter_mm(fig, 3, 74, "C", "Pre-deployment schema-audit law: 5 hospital gap scenarios and two-continent validation")

    # Left: 5 realistic EHR gap scenarios on 159 eICU-CRD hospitals (LightGBM-plus, mean across 6 landmarks + 96 h)
    ax = ax_mm(fig, 30, 82, 58, 42)
    scens = [
        ("NWICU_16_broad", "NWICU-style\n(16 absent)"),
        ("GCS_only", "GCS only\n(3 absent)"),
        ("ABG_FiO2", "ABG + FiO2\n(7 absent)"),
        ("Coag_Lactate", "Coag + Lactate\n(5 absent)"),
        ("Vent_CVP", "Vent + CVP\n(5 absent)"),
    ]
    e_drop = sp[(sp.cohort == "eICU-CRD_159") & (sp.comparison == "direct_drop (full - masked)")]
    m_drop = sp[(sp.cohort == "MIMIC-IV") & (sp.comparison == "direct_drop (full - masked)")]
    e_rec = sp[(sp.cohort == "eICU-CRD_159") & (sp.comparison == "recovery (retrained - masked)")]

    y_pos = np.arange(len(scens))[::-1]
    bh = 0.25
    for i, (sc, lab) in enumerate(scens):
        yv = y_pos[i]
        pm = m_drop[m_drop.scenario == sc]["diff"].mean()
        em = e_drop[e_drop.scenario == sc]["diff"].mean()
        rm = e_rec[e_rec.scenario == sc]["diff"].mean()
        r96 = e_rec[(e_rec.scenario == sc) & (e_rec.landmark == 96)]["diff"].iloc[0]
        ax.barh(yv + bh, pm, height=bh * 0.9, color=OI["blue"], alpha=0.82)
        ax.barh(yv, em, height=bh * 0.9, color=OI["orange"], alpha=0.90)
        ax.barh(yv - bh, rm, height=bh * 0.9, color=OI["green"], alpha=0.90)
        # plot individual 6-landmark dots lightly on top of bars
        ax.scatter(m_drop[m_drop.scenario == sc]["diff"], np.full(6, yv + bh), s=6, color=INK, alpha=0.35, zorder=4)
        ax.scatter(e_drop[e_drop.scenario == sc]["diff"], np.full(6, yv), s=6, color=INK, alpha=0.35, zorder=4)
        ax.scatter(e_rec[e_rec.scenario == sc]["diff"], np.full(6, yv - bh), s=6, color=INK, alpha=0.35, zorder=4)
        ax.plot(r96, yv - bh, marker=">", ms=3.5, color=OI["green"], mec=INK, mew=0.4, zorder=5)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([s[1] for s in scens], fontsize=5.9)
    ax.set_xlim(-0.004, 0.088)
    ax.set_xlabel("Mean ΔAUROC across 3–96 h (dots = landmarks)")
    hs = [
        Patch(fc=OI["blue"], alpha=0.82, label="Predicted drop (MIMIC-IV)"),
        Patch(fc=OI["orange"], alpha=0.90, label="Observed drop (eICU 159)"),
        Patch(fc=OI["green"], alpha=0.90, label="Retrain recovery (eICU 159)"),
        Line2D([], [], color="none", marker=">", ms=3.8, mfc=OI["green"], mec=INK, mew=0.4, label="96 h recovery"),
    ]
    ax.legend(handles=hs, loc="lower right", fontsize=5.4, handlelength=1.2, labelspacing=0.25, borderaxespad=0.15)

    # Right: quantitative validation scatter (source_pred_drop vs target_obs_drop)
    ax2 = ax_mm(fig, 108, 82, 62, 42)
    ax2.plot([-0.005, 0.14], [-0.005, 0.14], color=MUTED, ls="--", lw=0.7, zorder=1)
    # eICU 5 simulated scenarios (n=30)
    sim = lv[lv.source_type == "eICU_simulated_3seed"]
    scen_mk = {"eICU_159_NWICU_16_broad": ("o", OI["blue"], "eICU simulated (5 gaps, n=30)"),
               "eICU_159_GCS_only": ("o", OI["blue"], None),
               "eICU_159_ABG_FiO2": ("o", OI["blue"], None),
               "eICU_159_Coag_Lactate": ("o", OI["blue"], None),
               "eICU_159_Vent_CVP": ("o", OI["blue"], None)}
    ax2.scatter(sim["source_pred_drop"], sim["target_obs_drop"], s=20, color=OI["skyblue"],
                ec=OI["blue"], lw=0.6, alpha=0.9, label="eICU sim. (n = 30)", zorder=3)
    # Real US NWICU (n=6)
    rnw = lv[lv.target == "NWICU_real_16absent"]
    ax2.scatter(rnw["source_pred_drop"], rnw["target_obs_drop"], s=26, marker="D", color=OI["orange"],
                ec=INK, lw=0.45, label="NWICU real (n = 6)", zorder=4)
    # Real EU SICdb all (n=6)
    rsc = lv[lv.target == "SICdb_real_all_6absent"]
    ax2.scatter(rsc["source_pred_drop"], rsc["target_obs_drop"], s=28, marker="^", color=OI["green"],
                ec=INK, lw=0.45, label="SICdb all (n = 6)", zorder=4)
    # Real EU SICdb ICU wards (hollow green triangles for context, not counted in n=42)
    ricu = lv[lv.target == "SICdb_real_ICU_wards_6absent"]
    ax2.scatter(ricu["source_pred_drop"], ricu["target_obs_drop"], s=24, marker="^", fc="white",
                ec=OI["green"], lw=0.75, label="SICdb ICU wards", zorder=3)
    # Linear fit on eICU simulated
    m_fit, b_fit = np.polyfit(sim["source_pred_drop"], sim["target_obs_drop"], 1)
    xx = np.linspace(0, 0.082, 50)
    ax2.plot(xx, m_fit * xx + b_fit, color=OI["blue"], lw=0.85, ls="-", alpha=0.75, zorder=2)

    r30 = lc[lc.subset.str.contains("n=30")].iloc[0]
    r42 = lc[lc.subset.str.contains("SICdb_all")].iloc[0]
    ax2.text(0.03, 0.96,
             f"eICU simulated (n = 30):\n  r = {r30['drop_pearson_r']:.3f}, MAE = {r30['drop_mae']:.3f}\n"
             f"+ Real NWICU & SICdb (n = 42):\n  ρ = {r42['drop_spearman_rho']:.3f}, r = {r42['drop_pearson_r']:.3f}",
             transform=ax2.transAxes, fontsize=5.3, va="top", color=INK,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=LIGHT, lw=0.6, alpha=0.92))
    ax2.text(0.086, 0.088, "y = x", fontsize=5.4, color=MUTED, rotation=33, ha="right", va="bottom")
    ax2.set_xlim(-0.004, 0.092)
    ax2.set_ylim(-0.014, 0.148)
    ax2.set_xlabel("Source-predicted AUROC drop (MIMIC-IV)")
    ax2.set_ylabel("Target observed AUROC drop")
    ax2.legend(loc="lower right", fontsize=5.1, handlelength=0.9, labelspacing=0.20, borderaxespad=0.15)


def main():
    fig = plt.figure(figsize=(FULL_W, H * MM))
    fig.legend(handles=model_handles(FAMILIES), loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=4,
               fontsize=6.3, handlelength=1.8, columnspacing=1.5, borderaxespad=0.1)
    panel_ab(fig)
    panel_c(fig)
    save(fig, "Figure5")


if __name__ == "__main__":
    main()
