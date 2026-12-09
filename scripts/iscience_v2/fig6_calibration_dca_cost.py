"""Figure 6. Cross-continental calibration, clinical net benefit (DCA), and compute–performance Pareto frontier.

A  Cross-continental calibration at 24 h across eICU-CRD (159 hospitals), NWICU, and European SICdb: raw zero-shot
   (open markers) vs 5-fold OOF logistic recalibration (filled markers at 1.00) for calibration slope (left) and
   observed-to-expected (O/E) mortality ratio (right).
B  Decision curve analysis at 24 h across all three external systems: logistic-recalibrated net benefit (solid) vs
   raw zero-shot net benefit (thin dashed) against treat-all and treat-none strategies.
C  Compute and deployment cost Pareto frontier: mean external 24 h AUROC across the 3 health systems (open = zero-shot,
   filled = after source-subset retrain on NWICU/SICdb) vs per-seed training time (log scale), bubble size proportional
   to single-patient CPU forward latency (ms), annotated with GPU VRAM requirements.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import (DER, FAMILIES, FULL_W, INK, INK2, LIGHT, LM, MM, MODELS, MUTED, OI, T, ax_mm, dodge, letter_mm,  # noqa
                    model_handles, save, text_mm)

H = 136


def panel_a(fig):
    cal = pd.read_csv(DER / "ext_calibration.csv").query("landmark == 24")
    letter_mm(fig, 3, 12.5, "A", "Cross-continental calibration at 24 h: raw zero-shot (open) vs logistic recalibration (filled)")

    cohorts = [("eicu", "eICU-CRD\n(159 hosp.)"), ("nwicu", "NWICU\n(US)"), ("sicdb", "SICdb\n(Europe)")]
    ax1 = ax_mm(fig, 21, 19.5, 65, 40)
    ax2 = ax_mm(fig, 106, 19.5, 65, 40)

    for ax, col_raw, col_rec, xlab, xlim, ticks, band in [
        (ax1, "slope_raw", "slope_recal", "Calibration slope (ideal = 1.0)", (0.36, 1.58),
         [0.5, 0.75, 1.0, 1.25, 1.5], (0.85, 1.15)),
        (ax2, "oe_raw", "oe_recal", "Observed / expected mortality ratio (ideal = 1.0)", (0.38, 3.30),
         [0.5, 1.0, 1.5, 2.0, 2.5, 3.0], (0.90, 1.10)),
    ]:
        ax.axvspan(band[0], band[1], color=LIGHT, alpha=0.6, lw=0, zorder=0)
        ax.axvline(1.0, color=INK2, ls="--", lw=0.7, zorder=1)
        for ci, (ck, clab) in enumerate(cohorts):
            yc = len(cohorts) - 1 - ci
            if ci > 0:
                ax.axhline(yc + 0.5, color=LIGHT, lw=0.7, zorder=0)
            for mi, mkey in enumerate(FAMILIES):
                row = cal[(cal.cohort == ck) & (cal.model == mkey)].iloc[0]
                yv = yc + dodge(len(FAMILIES) - 1 - mi, 4, 0.19)
                _, col, mk = MODELS[mkey]
                vraw, vrec = row[col_raw], row[col_rec]
                ax.plot([vraw, vrec], [yv, yv], color=col, lw=0.9, alpha=0.65, zorder=2)
                ax.plot(vraw, yv, marker=mk, ms=4.2, mfc="white", mec=col, mew=0.95, zorder=4)
                ax.plot(vrec, yv, marker=mk, ms=3.5, mfc=col, mec="white", mew=0.35, zorder=5)
                if col_raw == "slope_raw" and (mkey == "lgbm_plus" or (ck == "nwicu" and mkey == "strats")):
                    off = 0.03 if vraw > 1 else -0.03
                    ha = "left" if vraw > 1 else "right"
                    ax.text(vraw + off, yv, f"{vraw:.2f}", va="center", ha=ha, fontsize=5.3, color=INK)
                if col_raw == "oe_raw" and (vraw > 1.65 or vraw < 0.72 or (ck == "sicdb" and mkey == "lgbm_plus")):
                    off = 0.07 if vraw >= 1 else -0.06
                    ha = "left" if vraw >= 1 else "right"
                    ax.text(vraw + off, yv, f"{vraw:.2f}", va="center", ha=ha, fontsize=5.3, color=INK)
        ax.set_yticks(range(len(cohorts)))
        ax.set_yticklabels([c[1] for c in cohorts[::-1]], fontsize=6.1)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.set_xlim(*xlim)
        ax.set_xticks(ticks)
        ax.set_ylim(-0.52, 2.52)
        ax.set_xlabel(xlab)

    hs = [
        Line2D([], [], color=INK, marker="o", ms=3.8, mfc="white", mec=INK, mew=0.9, ls="-", lw=0.8, label="Raw zero-shot"),
        Line2D([], [], color=INK, marker="o", ms=3.5, mfc=INK, mec="white", mew=0.3, ls="none", label="Logistic recal."),
    ]
    ax2.legend(handles=hs, loc="upper right", fontsize=5.6, handlelength=1.4, borderaxespad=0.15)


def panel_b(fig):
    dca = pd.read_csv(DER / "ext_dca.csv").query("landmark == 24 and threshold >= 0.04 and threshold <= 0.50")
    letter_mm(fig, 3, 74, "B", "Clinical net benefit at 24 h (solid: recalibrated; dashed: raw)")
    specs = [
        ("eicu", "eICU-CRD (159)", 14, (0.0, 0.14), [0.00, 0.04, 0.08, 0.12]),
        ("nwicu", "NWICU (US)", 47, (0.0, 0.175), [0.00, 0.05, 0.10, 0.15]),
        ("sicdb", "SICdb (Europe)", 80, (0.0, 0.102), [0.00, 0.03, 0.06, 0.09]),
    ]
    for idx, (ck, title, left, ylim, yticks) in enumerate(specs):
        ax = ax_mm(fig, left, 84, 24.5, 40)
        sub = dca[dca.cohort == ck]
        ta = sub[sub.model == "lgbm_plus"].sort_values("threshold")
        ax.plot(ta["threshold"], ta["treat_all"], color=MUTED, ls=":", lw=0.85, zorder=1)
        ax.axhline(0, color=INK2, lw=0.5, zorder=1)
        for mkey in FAMILIES:
            g = sub[sub.model == mkey].sort_values("threshold")
            _, col, _ = MODELS[mkey]
            ax.plot(g["threshold"], g["nb_raw"], color=col, ls="--", lw=0.65, alpha=0.55, zorder=2)
            ax.plot(g["threshold"], g["nb_recal"], color=col, ls="-", lw=1.05, zorder=3)
        ax.set_title(title, fontsize=6.3, fontweight="bold", loc="left", pad=3)
        ax.set_xlim(0.04, 0.50)
        ax.set_xticks([0.1, 0.3, 0.5])
        ax.set_xticklabels(["0.1", "0.3", "0.5"], fontsize=5.8)
        ax.set_ylim(-0.008, ylim[1])
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{v:.2f}" for v in yticks], fontsize=5.7)
        ax.set_xlabel("Risk threshold")
        if idx == 0:
            ax.set_ylabel("Net benefit")
            hs = [
                Line2D([], [], color=INK, ls="-", lw=1.0, label="Recalibrated"),
                Line2D([], [], color=INK, ls="--", lw=0.65, alpha=0.6, label="Raw"),
                Line2D([], [], color=MUTED, ls=":", lw=0.85, label="Treat all"),
            ]
            ax.legend(handles=hs, loc="upper right", fontsize=5.0, handlelength=1.2, labelspacing=0.22, borderaxespad=0.1)
        if ck == "nwicu":
            ax.annotate("Raw STraTS\n< treat all", xy=(0.10, 0.065), xytext=(0.20, 0.135),
                        fontsize=5.2, color=MODELS["strats"][1], ha="left", va="center",
                        arrowprops=dict(arrowstyle="->", lw=0.5, color=MODELS["strats"][1]))
        if ck == "sicdb":
            ax.annotate("Raw\nObsGNN", xy=(0.28, 0.006), xytext=(0.26, 0.068),
                        fontsize=5.2, color=MODELS["gnn"][1], ha="left", va="center",
                        arrowprops=dict(arrowstyle="->", lw=0.5, color=MODELS["gnn"][1]))


def panel_c(fig):
    mc = pd.read_csv(T / "compute_benchmark/model_costs.csv")
    eicu = pd.read_csv(T / "transport_3seed/pooled.csv").query("strategy == 'zero_shot' and landmark == 24").set_index("model")["auroc"]
    sym = pd.read_csv(T / "symmetric_retrain/metrics.csv").query("landmark == 24")

    name_map = {"lgbm_plus": "LightGBM-plus", "gnn": "ObsGNN", "grud": "GRU-D", "strats": "STraTS"}
    letter_mm(fig, 114, 74, "C", "Compute & deployment Pareto frontier")
    ax = ax_mm(fig, 128, 84, 43, 40)

    rows = []
    for mkey in FAMILIES:
        mr = mc[mc.model == name_map[mkey]].iloc[0]
        t_min = float(mr["train_time_per_seed_min"])
        vram = float(mr["train_peak_vram_gb"])
        fwd_ms = float(mr["b1_fwd_cpu_ms_median"])
        nw89 = sym[(sym.target == "NWICU") & (sym.model == mkey) & (sym.schema == "89_direct")]["auroc"].iloc[0]
        nw73 = sym[(sym.target == "NWICU") & (sym.model == mkey) & (sym.schema == "73_retrained")]["auroc"].iloc[0]
        sc89 = sym[(sym.target == "SICdb_all") & (sym.model == mkey) & (sym.schema == "89_direct")]["auroc"].iloc[0]
        sc83 = sym[(sym.target == "SICdb_all") & (sym.model == mkey) & (sym.schema == "83_retrained")]["auroc"].iloc[0]
        ei = float(eicu.loc[mkey])
        rows.append((mkey, t_min, vram, fwd_ms, (ei + nw89 + sc89) / 3.0, (ei + nw73 + sc83) / 3.0))

    label_pos = {
        "lgbm_plus": (2.7, 0.826, "left", "center", "LightGBM-plus (Pareto optimal)\n2.0 ms · CPU only (0 GB)"),
        "grud": (5.5, 0.8085, "center", "bottom", "GRU-D\n9.1 ms\n0.3 GB GPU"),
        "strats": (38.2, 0.8100, "center", "bottom", "STraTS\n7.2 ms\n1.6 GB GPU"),
        "gnn": (19.0, 0.7792, "center", "top", "ObsGNN\n44.7 ms · 5.4 GB GPU"),
    }
    for mkey, t_min, vram, fwd_ms, m_raw, m_ret in rows:
        _, col, mk = MODELS[mkey]
        sz = 20 + fwd_ms * 2.8
        ax.annotate("", xy=(t_min, m_ret - 0.0014), xytext=(t_min, m_raw + 0.0014),
                    arrowprops=dict(arrowstyle="->", lw=0.75, color=col, alpha=0.85))
        ax.scatter(t_min, m_raw, s=sz * 0.72, fc="white", ec=col, lw=0.95, marker=mk, zorder=3)
        ax.scatter(t_min, m_ret, s=sz, fc=col, ec="white", lw=0.55, marker=mk, zorder=4)
        tx, ty, ha, va, txt = label_pos[mkey]
        ax.text(tx, ty, txt, ha=ha, va=va, fontsize=5.0, color=INK, linespacing=1.08,
                fontweight="bold" if mkey == "lgbm_plus" else "normal")

    ax.set_xscale("log")
    ax.set_xlim(1.2, 72)
    ax.set_xticks([2, 5, 10, 20, 40])
    ax.set_xticklabels(["2", "5", "10", "20", "40"])
    ax.minorticks_off()
    ax.set_ylim(0.766, 0.838)
    ax.set_yticks([0.77, 0.79, 0.81, 0.83])
    ax.set_xlabel("Training time per seed (min, log)")
    ax.set_ylabel("Mean external 24 h AUROC\n(eICU, NWICU, SICdb)")
    hs = [
        Line2D([], [], color=INK, marker="o", ms=3.4, mfc="white", mec=INK, mew=0.8, ls="none", label="Zero-shot"),
        Line2D([], [], color=INK, marker="o", ms=3.7, mfc=INK, mec="white", mew=0.3, ls="none", label="Post-retrain"),
    ]
    ax.legend(handles=hs, loc="lower left", fontsize=5.0, handlelength=0.8, labelspacing=0.2, borderaxespad=0.15)
    ax.text(0.99, 0.99, "Marker area ~ CPU ms", transform=ax.transAxes, ha="right", va="top",
            fontsize=4.8, color=INK2, style="italic")


def main():
    fig = plt.figure(figsize=(FULL_W, H * MM))
    fig.legend(handles=model_handles(FAMILIES), loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=4,
               fontsize=6.3, handlelength=1.8, columnspacing=1.5, borderaxespad=0.1)
    panel_a(fig)
    panel_b(fig)
    panel_c(fig)
    save(fig, "Figure6")


if __name__ == "__main__":
    main()
