"""Graphical Abstract (landscape vector, Cell Press / iScience style, 180 x 88 mm).

Three-act visual narrative grounded in real study numbers:
  Act 1: Two-continent natural experiment (89,365 Sepsis-3 ICU patients across 4 databases)
  Act 2: Quantitative EHR schema-gap audit law (real scatter from law_validation.csv, r=0.940 / rho=0.916)
  Act 3: Zero-target-data source-subset retraining across 4 model families (real recovery bars + Pareto takeaway)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import COHORTS, FAMILIES, INK, INK2, LIGHT, MM, MODELS, MUTED, OI, T, ax_mm, save  # noqa

W, H = 180, 88


def rbox(ax, x, y, w, h, fc="white", ec=LIGHT, lw=0.8, r=1.8, zorder=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=zorder))


def col_header(ax, x, y, w, h, col, num, title):
    dark = col in (OI["skyblue"], OI["orange"])
    rbox(ax, x, y, w, h, fc=col, ec=col, lw=0.6, r=1.6, zorder=3)
    ax.add_patch(Rectangle((x, y), w, h * 0.42, fc=col, ec="none", zorder=3))
    tc = INK if dark else "white"
    ax.text(x + 2.5, y + h / 2, f"{num}  {title}", ha="left", va="center",
            fontsize=6.8, fontweight="bold", color=tc, zorder=4)


def main():
    fig = plt.figure(figsize=(W * MM, H * MM))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, W)
    bg.set_ylim(0, H)
    bg.axis("off")

    # Top title strip
    rbox(bg, 2.5, H - 10.5, W - 5, 8.2, fc="#1B2A38", ec="none", r=1.8, zorder=1)
    bg.text(W / 2, H - 5.1, "Cross-continental dynamic sepsis mortality prediction (n = 89,365)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="white", zorder=2)
    bg.text(W / 2, H - 8.4, "Quantifying EHR schema gaps and recovering performance with zero target-site data",
            ha="center", va="center", fontsize=6.4, color="#D6E6F2", zorder=2)

    # Three-column cards
    cy, ch = 12.2, 62.0
    xs = [2.5, 62.8, 123.1]
    cw = 54.4
    for x, col in zip(xs, [OI["blue"], OI["orange"], OI["green"]]):
        rbox(bg, x, cy, cw, ch, fc="#FAFBFC", ec=col, lw=0.9, r=1.8, zorder=1)

    col_header(bg, xs[0], cy + ch - 7.0, cw, 7.0, OI["blue"], "1", "Four-cohort natural experiment")
    col_header(bg, xs[1], cy + ch - 7.0, cw, 7.0, OI["orange"], "2", "Schema-gap audit law (0 target data)")
    col_header(bg, xs[2], cy + ch - 7.0, cw, 7.0, OI["green"], "3", "Cross-architecture retrain remedy")

    # Connecting arrows between columns
    for x0, x1 in [(xs[0] + cw + 0.5, xs[1] - 0.5), (xs[1] + cw + 0.5, xs[2] - 0.5)]:
        bg.add_patch(FancyArrowPatch((x0, cy + ch / 2), (x1, cy + ch / 2),
                                     arrowstyle="-|>", mutation_scale=11, lw=1.4, color=INK2, zorder=5))

    # --- Column 1 content: 4 cohort tiles + fair-window key finding
    tiles = [
        ("MIMIC-IV (USA)", "31,910 · 89/89", "Development & internal test", COHORTS["mimic"][1]),
        ("eICU-CRD (159 US hosp.)", "39,395 (32.7k test)", "89/89 · Zero-shot > APACHE IVa (+0.047)", COHORTS["eicu"][1]),
        ("NWICU (USA)", "6,599 · 73/89", "16 absent (GCS, ABG, FiO2...)", COHORTS["nwicu"][1]),
        ("SICdb (Austria, Europe)", "11,461 · 83/89", "6 absent (GCS) · > SAPS 3 (+0.045)", COHORTS["sicdb"][1]),
    ]
    ty = cy + ch - 18.2
    for name, sz, desc, col in tiles:
        rbox(bg, xs[0] + 2.2, ty, cw - 4.4, 9.6, fc="white", ec=LIGHT, lw=0.7, r=1.3, zorder=2)
        bg.add_patch(Rectangle((xs[0] + 2.2, ty + 1.0), 1.4, 7.6, fc=col, ec="none", zorder=3))
        bg.text(xs[0] + 5.0, ty + 6.7, name, ha="left", va="center", fontsize=6.0, fontweight="bold", color=INK, zorder=3)
        bg.text(xs[0] + cw - 3.4, ty + 6.7, sz, ha="right", va="center", fontsize=5.6, fontweight="bold", color=col, zorder=3)
        bg.text(xs[0] + 5.0, ty + 2.9, desc, ha="left", va="center", fontsize=5.4, color=INK2, zorder=3)
        ty -= 10.6
    rbox(bg, xs[0] + 2.2, cy + 2.0, cw - 4.4, 9.2, fc="#EEF5FA", ec=OI["blue"], lw=0.5, r=1.3, zorder=2)
    bg.text(xs[0] + cw / 2, cy + 8.3, "Fair −24 h window removes +0.038 artefact",
            ha="center", va="center", fontsize=5.5, fontweight="bold", color=OI["blue"], zorder=3)
    bg.text(xs[0] + cw / 2, cy + 4.4, "LightGBM-plus leads GNN, GRU-D & STraTS\nacross all 3 external health systems",
            ha="center", va="center", fontsize=5.2, color=INK, linespacing=1.1, zorder=3)

    # --- Column 2 content: real mini scatter of law_validation + mechanism bullets
    lv = pd.read_csv(T / "stress_test/law_validation.csv")
    ax2 = ax_mm(fig, xs[1] + 10.5, H - (cy + ch - 8.5), cw - 13.5, 27.5)
    ax2.set_facecolor("white")
    ax2.plot([0, 0.085], [0, 0.085], color=MUTED, ls="--", lw=0.6)
    sim = lv[lv.source_type == "eICU_simulated_3seed"]
    rnw = lv[lv.target == "NWICU_real_16absent"]
    rsc = lv[lv.target == "SICdb_real_all_6absent"]
    ax2.scatter(sim["source_pred_drop"], sim["target_obs_drop"], s=11, color=OI["skyblue"], ec=OI["blue"], lw=0.45, zorder=3)
    ax2.scatter(rnw["source_pred_drop"], rnw["target_obs_drop"], s=15, marker="D", color=OI["orange"], ec=INK, lw=0.35, zorder=4)
    ax2.scatter(rsc["source_pred_drop"], rsc["target_obs_drop"], s=16, marker="^", color=OI["green"], ec=INK, lw=0.35, zorder=4)
    m, b = np.polyfit(sim["source_pred_drop"], sim["target_obs_drop"], 1)
    xx = np.linspace(0, 0.08, 20)
    ax2.plot(xx, m * xx + b, color=OI["blue"], lw=0.75)
    ax2.set_xlim(-0.003, 0.085)
    ax2.set_ylim(-0.006, 0.142)
    ax2.set_xticks([0, 0.04, 0.08])
    ax2.set_yticks([0, 0.06, 0.12])
    ax2.tick_params(labelsize=5.1, length=2, pad=1.5)
    ax2.set_xlabel("Source-predicted drop (MIMIC)", fontsize=5.3, labelpad=1.5)
    ax2.set_ylabel("Target observed drop", fontsize=5.3, labelpad=1.5)
    ax2.text(0.04, 0.95, "eICU sim. r = 0.940\n+ real ρ = 0.916", transform=ax2.transAxes,
             fontsize=5.3, fontweight="bold", va="top", color=INK)

    rbox(bg, xs[1] + 2.2, cy + 2.0, cw - 4.4, 15.8, fc="#FFF8ED", ec=OI["orange"], lw=0.5, r=1.3, zorder=2)
    bg.text(xs[1] + 4.0, cy + 14.4, "• NWICU: 16 absent explain 58–76% of drop", ha="left", va="center", fontsize=5.3, color=INK, zorder=3)
    bg.text(xs[1] + 4.0, cy + 10.6, "• SICdb: ~100% of 6-concept drop is GCS", ha="left", va="center", fontsize=5.3, color=INK, zorder=3)
    bg.text(xs[1] + 4.0, cy + 6.8, "• Deep models lose ~2× tree AUROC under", ha="left", va="center", fontsize=5.3, fontweight="bold", color=OI["vermillion"], zorder=3)
    bg.text(xs[1] + 5.6, cy + 3.8, "unrecorded-variable masking", ha="left", va="center", fontsize=5.3, fontweight="bold", color=OI["vermillion"], zorder=3)

    # --- Column 3 content: real recovery bar chart (4 models, NWICU 24h & SICdb 96h) + workflow pill
    rp = pd.read_csv(T / "symmetric_retrain/recovery_paired.csv")
    rbox(bg, xs[2] + 2.2, cy + ch - 15.0, cw - 4.4, 6.4, fc="#EBF7F2", ec=OI["green"], lw=0.5, r=1.2, zorder=2)
    bg.text(xs[2] + cw / 2, cy + ch - 11.8, "Audit target schema  →  Retrain on MIMIC subset",
            ha="center", va="center", fontsize=5.5, fontweight="bold", color=OI["green"], zorder=3)

    ax3 = ax_mm(fig, xs[2] + 10.5, H - (cy + ch - 16.5), cw - 13.5, 24.5)
    ax3.set_facecolor("white")
    nw_vals = [rp[(rp.target == "NWICU") & (rp.model == m) & (rp.landmark == 48)]["diff"].iloc[0] for m in FAMILIES]
    sc_vals = [rp[(rp.target == "SICdb_all") & (rp.model == m) & (rp.landmark == 96)]["diff"].iloc[0] for m in FAMILIES]
    ix = np.arange(4)
    w_bar = 0.35
    cols_m = [MODELS[m][1] for m in FAMILIES]
    ax3.bar(ix - w_bar / 2 - 0.02, nw_vals, width=w_bar, color=cols_m, alpha=0.95, ec="white", lw=0.4)
    ax3.bar(ix + w_bar / 2 + 0.02, sc_vals, width=w_bar, color=cols_m, alpha=0.42, ec=cols_m, lw=0.7, hatch="///")
    for i, (v1, v2) in enumerate(zip(nw_vals, sc_vals)):
        ax3.text(i - w_bar / 2 - 0.03, v1 + 0.002, f"+{v1:.2f}", ha="center", va="bottom", fontsize=4.3, color=INK)
        ax3.text(i + w_bar / 2 + 0.03, v2 + 0.002, f"+{v2:.2f}", ha="center", va="bottom", fontsize=4.3, color=INK)
    ax3.set_xticks(ix)
    ax3.set_xticklabels(["LGBM+", "ObsGNN", "GRU-D", "STraTS"], fontsize=5.2)
    ax3.set_ylim(0, 0.092)
    ax3.set_yticks([0, 0.03, 0.06])
    ax3.tick_params(axis="y", labelsize=5.1, length=2, pad=1.5)
    ax3.tick_params(axis="x", length=0, pad=2)
    ax3.set_ylabel("ΔAUROC recovery", fontsize=5.3, labelpad=1.5)
    from matplotlib.patches import Patch
    hs = [Patch(fc=INK2, alpha=0.9, label="NWICU 48 h (73v)"),
          Patch(fc=INK2, alpha=0.35, ec=INK2, hatch="///", label="SICdb 96 h (83v)")]
    ax3.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2, fontsize=4.6,
               handlelength=1.0, columnspacing=0.8, borderaxespad=0.05)

    rbox(bg, xs[2] + 2.2, cy + 2.0, cw - 4.4, 11.8, fc="#EBF7F2", ec=OI["green"], lw=0.5, r=1.3, zorder=2)
    bg.text(xs[2] + 4.0, cy + 10.7, "• NWICU: 24/24 model–landmarks recover", ha="left", va="center", fontsize=5.2, color=INK, zorder=3)
    bg.text(xs[2] + 4.0, cy + 7.2, "• SICdb: up to +0.064 at 96 h (0 local pts)", ha="left", va="center", fontsize=5.2, color=INK, zorder=3)
    bg.text(xs[2] + 4.0, cy + 3.7, "• LGBM-plus stays #1 (0.798 NW / 0.865 EU)", ha="left", va="center", fontsize=5.2, fontweight="bold", color=OI["green"], zorder=3)

    # Bottom takeaway ribbon
    rbox(bg, 2.5, 2.2, W - 5, 7.6, fc="#FDF1EA", ec=OI["vermillion"], lw=0.8, r=1.6, zorder=1)
    bg.text(W / 2, 6.0,
            "Pareto frontier: LightGBM-plus + pre-deployment schema retraining  |  CPU-only (1.9 min/seed, 2.0 ms/pt)  |  Best calibrated across US & Europe",
            ha="center", va="center", fontsize=6.1, fontweight="bold", color=OI["vermillion"], zorder=2)

    save(fig, "Graphical_Abstract")


if __name__ == "__main__":
    main()
