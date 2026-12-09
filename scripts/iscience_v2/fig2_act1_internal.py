"""Figure 2 (Act 1). Evaluation artefacts and fair-window internal performance.

A  Unequal look-back windows manufacture a deep-model advantage (+0.038 AUROC at 3 h) that disappears under
   information parity (ObsGNN minus LightGBM-summary, MIMIC-IV test set).
B  Fair-window MIMIC-IV internal discrimination of the four model families (3-seed ensembles, 95% CI).
C  Fair-window internal calibration at 24 h (decile calibration curves; legend gives calibration slope).
D  Measurement-process features (LightGBM-plus minus LightGBM-summary) help only in some health systems.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import (COHORTS, DER, FAMILIES, FULL_W, INK, INK2, LM, MM, MODELS, MUTED, OI, T, ax_mm, dodge,  # noqa
                    letter_mm, lm_axis, model_handles, save, text_mm)

H = 124


def panel_a(fig):
    p = pd.read_csv(T / "secondary/parity.csv")
    letter_mm(fig, 3, 5, "A", "Unequal look-back creates a spurious deep-model gain")
    ax = ax_mm(fig, 17, 12, 62, 38)
    styles = {"asymmetric comparison": dict(color=MUTED, mfc="white", ls="--", marker="o",
                                            label="Unequal windows (LightGBM post-onset only)"),
              "information parity": dict(color=INK, mfc=INK, ls="-", marker="o",
                                         label="Information parity (both −24 h)")}
    for k, (proto, st) in enumerate(styles.items()):
        g = p[p.protocol == proto].set_index("landmark").reindex(LM)
        x = np.arange(6) + dodge(k, 2, 0.16)
        ax.errorbar(x, g["diff"], yerr=[g["diff"] - g["lo"], g["hi"] - g["diff"]], color=st["color"], ls=st["ls"],
                    marker=st["marker"], mfc=st["mfc"], mec=st["color"], ms=3.6, capsize=1.6, elinewidth=0.7,
                    label=st["label"])
    ax.axhline(0, color=INK2, lw=0.6)
    g = p[p.protocol == "asymmetric comparison"].set_index("landmark").loc[3]
    ax.annotate(f"+{g['diff']:.3f}\n({g['lo']:.3f}–{g['hi']:.3f})", xy=(-0.08, g["diff"]), xytext=(0.70, 0.027),
                fontsize=6.1, color=INK, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.55, color=INK2))
    lm_axis(ax)
    ax.set_ylabel("ΔAUROC, ObsGNN − LightGBM-summary")
    ax.set_ylim(-0.022, 0.062)
    ax.legend(loc="upper right", fontsize=5.9, handlelength=2.1, borderaxespad=0.15)


def panel_b(fig):
    m = pd.read_csv(T / "main/metrics.csv")
    letter_mm(fig, 92, 5, "B", "Fair window: internal discrimination (MIMIC-IV)")
    ax = ax_mm(fig, 106, 12, 64, 38)
    for k, key in enumerate(FAMILIES):
        g = m[m.model == key].set_index("landmark").reindex(LM)
        lab, col, mk = MODELS[key]
        x = np.arange(6) + dodge(k, 4, 0.13)
        ax.errorbar(x, g["auroc"], yerr=[g["auroc"] - g["auroc_lo"], g["auroc_hi"] - g["auroc"]], color=col,
                    marker=mk, ms=3.4, capsize=1.3, elinewidth=0.6, lw=1.0, mec="white", mew=0.3)
    lm_axis(ax)
    ax.set_ylabel("AUROC (95% CI)")
    ax.set_ylim(0.82, 0.893)
    ax.legend(handles=model_handles(FAMILIES), loc="lower right", ncol=2, fontsize=6.0, columnspacing=1.0,
              handlelength=1.8, borderaxespad=0.1)
    g = m.set_index(["model", "landmark"])
    ax.text(0.02, 0.97, f"24 h: LightGBM-plus {g.loc[('lgbm_plus', 24), 'auroc']:.3f} · "
            f"ObsGNN {g.loc[('gnn', 24), 'auroc']:.3f}\nSOFA 0.635–0.679 (off scale)", transform=ax.transAxes,
            fontsize=6.0, va="top", color=INK2)


def panel_c(fig):
    b = pd.read_csv(DER / "ext_calbins.csv").query("cohort == 'mimic' and landmark == 24 and mode == 'raw'")
    m = pd.read_csv(T / "main/metrics.csv").query("landmark == 24").set_index("model")
    letter_mm(fig, 3, 64, "C", "Internal calibration, 24 h")
    ax = ax_mm(fig, 17, 70, 38, 38)
    ax.plot([0, 0.8], [0, 0.8], color=MUTED, lw=0.6, ls=(0, (3, 2)))
    hs = []
    for key in FAMILIES:
        g = b[b.model == key].sort_values("bin")
        lab, col, mk = MODELS[key]
        ax.plot(g["pred"], g["obs"], color=col, marker=mk, ms=3.0, mec="white", mew=0.3, lw=0.9)
        hs.append(Line2D([], [], color=col, marker=mk, ms=3.0, label=f"{lab} (slope {m.loc[key, 'cal_slope_raw']:.2f})"))
    ax.set_xlim(0, 0.8)
    ax.set_ylim(0, 0.8)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Predicted risk")
    ax.set_ylabel("Observed mortality")
    ax.set_aspect("equal")
    ax.legend(handles=hs, loc="upper left", fontsize=5.8, handlelength=1.5, borderaxespad=0.1, labelspacing=0.3)


def panel_d(fig):
    p = pd.read_csv(T / "compute_benchmark/process_features_4cohorts.csv")
    sh = pd.read_csv(T / "compute_benchmark/process_shap_breakdown.csv")
    letter_mm(fig, 66, 64, "D", "Measurement-process features: gains are system-specific")
    ax = ax_mm(fig, 79, 70, 58, 38)
    sel = [("MIMIC-IV_test (89-concept, 3-seed)", "mimic", "MIMIC-IV (internal)"),
           ("eICU-CRD_159_heldout (3-seed)", "eicu", "eICU-CRD 159 hospitals"),
           ("NWICU (3-seed)", "nwicu", "NWICU"),
           ("SICdb_all (3-seed)", "sicdb", "SICdb (Europe)")]
    hs = []
    for k, (name, ck, lab) in enumerate(sel):
        g = p[p.cohort_or_subgroup == name].set_index("landmark").reindex(LM)
        _, col, mk = COHORTS[ck]
        x = np.arange(6) + dodge(k, 4, 0.13)
        ax.errorbar(x, g["diff_plus_minus_summary"], yerr=[g["diff_plus_minus_summary"] - g["lo"],
                                                           g["hi"] - g["diff_plus_minus_summary"]],
                    color=col, marker=mk, ms=3.4, capsize=1.3, elinewidth=0.6, lw=1.0, mec="white", mew=0.3)
        hs.append(Line2D([], [], color=col, marker=mk, ms=3.4, label=lab))
    ax.axhline(0, color=INK2, lw=0.6)
    lm_axis(ax)
    ax.set_ylabel("ΔAUROC, with − without\nprocess features")
    ax.set_ylim(-0.016, 0.06)
    ax.legend(handles=hs, loc="upper left", fontsize=6.0, handlelength=1.8, borderaxespad=0.1)
    # SHAP share of process features (24 h) as a compact side bar
    ax2 = ax_mm(fig, 150, 70, 20, 38)
    groups = [("MIMIC-IV_test", "mimic", "MIMIC-IV"), ("eICU-CRD_159", "eicu", "eICU-CRD"),
              ("NWICU", "nwicu", "NWICU"), ("SICdb_all", "sicdb", "SICdb")]
    vals = [sh[(sh.group == g) & (sh.landmark == 24)]["pct_process_total"].iloc[0] for g, _, _ in groups]
    ax2.barh(range(4)[::-1], vals, color=[COHORTS[c][1] for _, c, _ in groups], height=0.58)
    for i, v in enumerate(vals):
        ax2.text(v + 0.7, 3 - i, f"{v:.0f}%", va="center", fontsize=6.0)
    ax2.set_yticks(range(4)[::-1])
    ax2.set_yticklabels([lab for _, _, lab in groups], fontsize=6.0)
    ax2.set_xlim(0, 26)
    ax2.set_xticks([0, 10, 20])
    ax2.set_xlabel("Process share of\n|SHAP|, 24 h (%)")


def main():
    fig = plt.figure(figsize=(FULL_W, H * MM))
    panel_a(fig)
    panel_b(fig)
    panel_c(fig)
    panel_d(fig)
    save(fig, "Figure2")


if __name__ == "__main__":
    main()
