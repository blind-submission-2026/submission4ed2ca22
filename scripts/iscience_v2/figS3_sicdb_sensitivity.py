"""Supplemental Figure S3. European SICdb sensitivity, ward stratification, and zero-target-data recovery by stratum.

A  Zero-shot 24 h AUROC (95% CI) of LightGBM-plus vs ObsGNN and native SAPS 3 across all 12 clinical, surgical,
   prophylaxis, ICU-ward vs IMC, sex, and age subgroups in European SICdb.
B  Zero-target-data 83-concept source retraining recovery (LightGBM-plus, 24 h & 96 h, 95% CI) across key SICdb strata.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import FULL_W, INK, INK2, LIGHT, MM, MODELS, MUTED, OI, SCORE_C, T, ax_mm, letter_mm, save  # noqa

H = 104


def main():
    sg = pd.read_csv(T / "sicdb/subgroups.csv").query("landmark == 24")
    sr = pd.read_csv(T / "missing_sicdb/subgroup_recovery.csv")

    fig = plt.figure(figsize=(FULL_W, H * MM))

    # Panel A: 24 h AUROC across 12 key SICdb subgroups
    letter_mm(fig, 3, 5.5, "A", "SICdb sensitivity & subgroup discrimination at 24 h")
    strata = [
        ("all", "All SICdb (n=9,451)"),
        ("excl_prophylaxis_24h", "Excl. ≤24 h prophylaxis"),
        ("excl_prophylaxis_48h", "Excl. ≤48 h prophylaxis"),
        ("non_cardiac_surg", "Non-cardiac surgery"),
        ("icu_wards_CWIN_INBD", "General ICU (CWIN/INBD)"),
        ("non_surgical_medical", "Medical (non-surgical)"),
        ("admission_sepsis_yes", "Admission sepsis flag"),
        ("unit_INID", "Post-op IMC (INID)"),
        ("sex_female", "Female"),
        ("sex_male", "Male"),
        ("age_lt65", "Age < 65 y"),
        ("age_ge80", "Age ≥ 80 y"),
    ]
    ax = ax_mm(fig, 38, 12, 68, 78)
    y = np.arange(len(strata))[::-1]
    for i, (sk, lab) in enumerate(strata):
        yv = y[i]
        if i in (0, 6, 8, 10):
            ax.axhline(yv + 0.5, color=LIGHT, lw=0.6)
        for off, mkey, col, mk, mfc in [
            (0.18, "lgbm_plus", MODELS["lgbm_plus"][1], "s", MODELS["lgbm_plus"][1]),
            (0.0, "SAPS 3", SCORE_C, "D", "white"),
            (-0.18, "gnn", MODELS["gnn"][1], "o", MODELS["gnn"][1]),
        ]:
            row = sg[(sg.subgroup == sk) & (sg.model == mkey)].iloc[0]
            ax.errorbar(row["auroc"], yv + off,
                        xerr=[[row["auroc"] - row["auroc_lo"]], [row["auroc_hi"] - row["auroc"]]],
                        color=col, marker=mk, mfc=mfc, mec=col, ms=3.2, capsize=1.0, elinewidth=0.55,
                        label=MODELS.get(mkey, ("Native SAPS 3",))[0] if i == 0 else None)
    ax.set_yticks(y)
    ax.set_yticklabels([s[1] for s in strata], fontsize=5.8)
    ax.set_xlim(0.64, 0.94)
    ax.set_xlabel("Zero-shot AUROC at 24 h (95% CI)")
    ax.legend(loc="upper left", fontsize=5.7, handlelength=1.4, borderaxespad=0.15)

    # Panel B: 83-concept retrain recovery across SICdb strata (24 h & 96 h)
    letter_mm(fig, 112, 5.5, "B", "83-concept retrain recovery (LightGBM-plus)")
    b_strata = [
        ("all", "All SICdb"),
        ("excl_prophylaxis_24h", "Excl. ≤24 h proph."),
        ("excl_prophylaxis_48h", "Excl. ≤48 h proph."),
        ("non_cardiac_surg", "Non-cardiac surg."),
        ("excl_cardiac_and_proph24", "Excl. card. & proph."),
        ("icu_wards_CWIN_INBD", "General ICU wards"),
        ("non_surgical_medical", "Medical sepsis"),
        ("admission_sepsis_yes", "Adm. sepsis flag"),
    ]
    ax2 = ax_mm(fig, 134, 12, 37, 78)
    ax2.axvline(0, color=INK2, lw=0.65)
    yb = np.arange(len(b_strata))[::-1]
    for i, (sk, lab) in enumerate(b_strata):
        yv = yb[i]
        for off, L, col, mk in [(0.14, 24, OI["blue"], "o"), (-0.14, 96, OI["vermillion"], "s")]:
            row = sr[(sr.subgroup == sk) & (sr.landmark == L)].iloc[0]
            ax2.errorbar(row["recovery"], yv + off,
                         xerr=[[row["recovery"] - row["lo"]], [row["hi"] - row["recovery"]]],
                         color=col, marker=mk, ms=3.3, capsize=1.1, elinewidth=0.6,
                         label=f"{L} h" if i == 0 else None)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([s[1] for s in b_strata], fontsize=5.6)
    ax2.set_xlim(-0.015, 0.085)
    ax2.set_xlabel("ΔAUROC (83-concept − 89-concept)")
    ax2.legend(loc="upper right", fontsize=5.8, handlelength=1.4, borderaxespad=0.15)

    save(fig, "FigureS3_sicdb_sensitivity")


if __name__ == "__main__":
    main()
