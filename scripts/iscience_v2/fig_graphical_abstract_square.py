"""Graphical Abstract — Cell Press / iScience 1:1 square format (101.6 x 101.6 mm = 4.0 x 4.0 in; 1200 x 1200 px at 300 dpi).

Preserves the exact three-act visual narrative and verified study data of Graphical_Abstract.py
in the square 1:1 aspect ratio required for Cell Press / iScience final publication:
  Top band    : Act 1 — Two-continent natural experiment (89,365 Sepsis-3 ICU patients, 4 databases)
  Bottom-left : Act 2 — Quantitative EHR schema-gap audit law (real scatter, eICU r = 0.940; + real ρ = 0.916)
  Bottom-right: Act 3 — Zero-target-data cross-architecture source-subset retraining (4 model families)
  Footer strip: Pareto frontier takeaway (LightGBM-plus + pre-deployment schema retraining, CPU-only)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import COHORTS, FAMILIES, FIG, INK, INK2, LIGHT, MM, MODELS, MUTED, OI, T, ax_mm  # noqa

W = H = 101.6  # exact 4.0 x 4.0 inches -> 1200 x 1200 px at 300 dpi


def rbox(ax, x, y, w, h, fc="white", ec=LIGHT, lw=0.75, r=1.5, zorder=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=zorder))


def band_header(ax, x, y, w, h, col, num, title):
    dark = col in (OI["skyblue"], OI["orange"])
    rbox(ax, x, y, w, h, fc=col, ec=col, lw=0.5, r=1.3, zorder=3)
    ax.add_patch(Rectangle((x, y), w, h * 0.42, fc=col, ec="none", zorder=3))
    tc = INK if dark else "white"
    ax.text(x + 2.0, y + h / 2, f"{num}  {title}", ha="left", va="center",
            fontsize=5.8, fontweight="bold", color=tc, zorder=4)


def main():
    fig = plt.figure(figsize=(W * MM, H * MM))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, W)
    bg.set_ylim(0, H)
    bg.axis("off")

    # ---- Top title banner (y: 91.5 .. 99.6)
    rbox(bg, 2.0, 91.5, W - 4.0, 8.1, fc="#1B2A38", ec="none", r=1.6, zorder=1)
    bg.text(W / 2, 96.8, "Cross-continental dynamic sepsis mortality prediction (n = 89,365)",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="white", zorder=2)
    bg.text(W / 2, 93.5, "Quantifying EHR schema gaps & zero-target-data mitigation across North America and Europe",
            ha="center", va="center", fontsize=5.15, color="#D6E6F2", zorder=2)

    # ---- Act 1: Top horizontal card (y: 62.5 .. 89.8)
    a1y, a1h = 62.5, 27.3
    rbox(bg, 2.0, a1y, W - 4.0, a1h, fc="#FAFBFC", ec=OI["blue"], lw=0.85, r=1.6, zorder=1)
    band_header(bg, 2.0, a1y + a1h - 5.4, W - 4.0, 5.4, OI["blue"],
                "1", "Two-continent natural experiment (fair −24 h window removes +0.038 artefact)")

    tiles = [
        ("MIMIC-IV", "USA · 31,910", "89/89 concepts\nTrain & internal test", COHORTS["mimic"][1]),
        ("eICU-CRD", "159 US hosp.", "89/89 · 32.7k test\n> APACHE IVa (+0.047)", COHORTS["eicu"][1]),
        ("NWICU", "USA · 6,599", "73/89 (16 absent)\nNo GCS, ABG, FiO2", COHORTS["nwicu"][1]),
        ("SICdb", "Europe · 11,461", "83/89 (6 absent)\nNo GCS · > SAPS 3", COHORTS["sicdb"][1]),
    ]
    tw = 22.2
    gap = 1.6
    tx0 = 3.9
    ty = a1y + 2.0
    th = 18.2
    for i, (nm, sz, desc, col) in enumerate(tiles):
        tx = tx0 + i * (tw + gap)
        rbox(bg, tx, ty, tw, th, fc="white", ec=LIGHT, lw=0.65, r=1.2, zorder=2)
        bg.add_patch(Rectangle((tx, ty + th - 1.6), tw, 1.6, fc=col, ec="none", zorder=3))
        bg.text(tx + tw / 2, ty + th - 4.4, nm, ha="center", va="center",
                fontsize=5.8, fontweight="bold", color=INK, zorder=3)
        bg.text(tx + tw / 2, ty + th - 7.8, sz, ha="center", va="center",
                fontsize=5.1, fontweight="bold", color=col, zorder=3)
        bg.text(tx + tw / 2, ty + 4.4, desc, ha="center", va="center",
                fontsize=4.7, color=INK2, linespacing=1.18, zorder=3)

    # Downward arrows from Act 1 to Act 2 & Act 3
    for x_arr in [26.0, 75.6]:
        bg.add_patch(FancyArrowPatch((x_arr, a1y - 0.3), (x_arr, 58.6),
                                     arrowstyle="-|>", mutation_scale=9, lw=1.2, color=INK2, zorder=5))
    # Horizontal arrow from Act 2 to Act 3
    bg.add_patch(FancyArrowPatch((49.6, 34.5), (52.0, 34.5),
                                 arrowstyle="-|>", mutation_scale=9, lw=1.2, color=INK2, zorder=5))

    # ---- Act 2 (bottom-left) & Act 3 (bottom-right): y = 11.2 .. 58.3 (h = 47.1)
    by, bh = 11.2, 47.1
    bw = 47.3
    x2, x3 = 2.0, 52.3

    rbox(bg, x2, by, bw, bh, fc="#FAFBFC", ec=OI["orange"], lw=0.85, r=1.6, zorder=1)
    band_header(bg, x2, by + bh - 5.4, bw, 5.4, OI["orange"], "2", "Schema-gap audit law (0 target data)")

    rbox(bg, x3, by, bw, bh, fc="#FAFBFC", ec=OI["green"], lw=0.85, r=1.6, zorder=1)
    band_header(bg, x3, by + bh - 5.4, bw, 5.4, OI["green"], "3", "Cross-architecture retrain remedy")

    # ---- Act 2 scatter (top half of card 2)
    lv = pd.read_csv(T / "stress_test/law_validation.csv")
    ax2 = ax_mm(fig, x2 + 9.4, H - (by + bh - 6.4), bw - 11.6, 20.6)
    ax2.set_facecolor("white")
    ax2.plot([0, 0.085], [0, 0.085], color=MUTED, ls="--", lw=0.55)
    sim = lv[lv.source_type == "eICU_simulated_3seed"]
    rnw = lv[lv.target == "NWICU_real_16absent"]
    rsc = lv[lv.target == "SICdb_real_all_6absent"]
    ax2.scatter(sim["source_pred_drop"], sim["target_obs_drop"], s=10, color=OI["skyblue"], ec=OI["blue"], lw=0.45, zorder=3)
    ax2.scatter(rnw["source_pred_drop"], rnw["target_obs_drop"], s=14, marker="D", color=OI["orange"], ec=INK, lw=0.35, zorder=4)
    ax2.scatter(rsc["source_pred_drop"], rsc["target_obs_drop"], s=15, marker="^", color=OI["green"], ec=INK, lw=0.35, zorder=4)
    m, b = np.polyfit(sim["source_pred_drop"], sim["target_obs_drop"], 1)
    xx = np.linspace(0, 0.08, 20)
    ax2.plot(xx, m * xx + b, color=OI["blue"], lw=0.75)
    ax2.set_xlim(-0.003, 0.086)
    ax2.set_ylim(-0.006, 0.144)
    ax2.set_xticks([0, 0.04, 0.08])
    ax2.set_yticks([0, 0.06, 0.12])
    ax2.tick_params(labelsize=4.9, length=2, pad=1.2)
    ax2.set_xlabel("Source-predicted drop (MIMIC)", fontsize=4.95, labelpad=1.2)
    ax2.set_ylabel("Target observed drop", fontsize=4.95, labelpad=1.2)
    ax2.text(0.04, 0.95, "eICU sim. r = 0.940\n+ real ρ = 0.916", transform=ax2.transAxes,
             fontsize=4.9, fontweight="bold", va="top", color=INK)

    rbox(bg, x2 + 1.8, by + 1.4, bw - 3.6, 10.6, fc="#FFF8ED", ec=OI["orange"], lw=0.5, r=1.2, zorder=2)
    bg.text(x2 + 3.1, by + 9.7, "• NWICU: 16 absent explain 58–76% of loss", ha="left", va="center", fontsize=4.8, color=INK, zorder=3)
    bg.text(x2 + 3.1, by + 6.6, "• SICdb: ~100% of 6-concept loss is GCS", ha="left", va="center", fontsize=4.8, color=INK, zorder=3)
    bg.text(x2 + 3.1, by + 3.5, "• Deep models lose up to 2× tree AUROC", ha="left", va="center", fontsize=4.8, fontweight="bold", color=OI["vermillion"], zorder=3)

    # ---- Act 3 bars (top half of card 3)
    rp = pd.read_csv(T / "symmetric_retrain/recovery_paired.csv")
    ax3 = ax_mm(fig, x3 + 9.4, H - (by + bh - 6.4), bw - 11.6, 20.6)
    ax3.set_facecolor("white")
    nw_vals = [rp[(rp.target == "NWICU") & (rp.model == m) & (rp.landmark == 48)]["diff"].iloc[0] for m in FAMILIES]
    sc_vals = [rp[(rp.target == "SICdb_all") & (rp.model == m) & (rp.landmark == 96)]["diff"].iloc[0] for m in FAMILIES]
    ix = np.arange(4)
    w_bar = 0.34
    cols_m = [MODELS[m][1] for m in FAMILIES]
    ax3.bar(ix - w_bar / 2 - 0.03, nw_vals, width=w_bar, color=cols_m, alpha=0.95, ec="white", lw=0.4)
    ax3.bar(ix + w_bar / 2 + 0.03, sc_vals, width=w_bar, color=cols_m, alpha=0.42, ec=cols_m, lw=0.7, hatch="///")
    for i, (v1, v2) in enumerate(zip(nw_vals, sc_vals)):
        ax3.text(i - w_bar / 2 - 0.04, v1 + 0.0022, f"+{v1:.2f}", ha="center", va="bottom", fontsize=4.0, color=INK)
        ax3.text(i + w_bar / 2 + 0.04, v2 + 0.0022, f"+{v2:.2f}", ha="center", va="bottom", fontsize=4.0, color=INK)
    ax3.set_xticks(ix)
    ax3.set_xticklabels(["LGBM+", "ObsGNN", "GRU-D", "STraTS"], fontsize=4.8)
    ax3.set_ylim(0, 0.096)
    ax3.set_yticks([0, 0.03, 0.06])
    ax3.tick_params(axis="y", labelsize=4.9, length=2, pad=1.2)
    ax3.tick_params(axis="x", length=0, pad=1.8)
    ax3.set_ylabel("ΔAUROC recovery", fontsize=4.95, labelpad=1.2)
    hs = [Patch(fc=INK2, alpha=0.9, label="NWICU 48 h (73v)"),
          Patch(fc=INK2, alpha=0.35, ec=INK2, hatch="///", label="SICdb 96 h (83v)")]
    ax3.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, fontsize=4.3,
               handlelength=0.9, columnspacing=0.65, borderaxespad=0.04)

    rbox(bg, x3 + 1.8, by + 1.4, bw - 3.6, 10.6, fc="#EBF7F2", ec=OI["green"], lw=0.5, r=1.2, zorder=2)
    bg.text(x3 + 3.1, by + 9.7, "• NWICU: 24/24 model–landmarks recover", ha="left", va="center", fontsize=4.8, color=INK, zorder=3)
    bg.text(x3 + 3.1, by + 6.6, "• SICdb: up to +0.064 at 96 h (0 local pts)", ha="left", va="center", fontsize=4.8, color=INK, zorder=3)
    bg.text(x3 + 3.1, by + 3.5, "• LGBM-plus #1 (0.798 NW / 0.865 EU)", ha="left", va="center", fontsize=4.8, fontweight="bold", color=OI["green"], zorder=3)

    # ---- Bottom takeaway banner (y: 1.8 .. 9.3)
    rbox(bg, 2.0, 1.8, W - 4.0, 7.5, fc="#FDF1EA", ec=OI["vermillion"], lw=0.8, r=1.5, zorder=1)
    bg.text(W / 2, 6.9, "Pareto frontier: LightGBM-plus + pre-deployment schema-subset retraining",
            ha="center", va="center", fontsize=5.55, fontweight="bold", color=OI["vermillion"], zorder=2)
    bg.text(W / 2, 3.8, "CPU-only (1.9 min/seed · 2.0 ms fwd)  |  Best calibrated across US & Europe  |  0 target-site patients",
            ha="center", va="center", fontsize=4.9, color=INK, zorder=2)

    # Export exact 1200 x 1200 px at 300 dpi (Cell Press / iScience spec) + vector PDF/SVG
    base = FIG / "Graphical_Abstract_square"
    (FIG / "_preview").mkdir(exist_ok=True)
    fig.savefig(FIG / "_preview" / "Graphical_Abstract_square.png", dpi=200)
    fig.savefig(f"{base}.pdf")
    fig.savefig(f"{base}.svg")
    fig.savefig(f"{base}.png", dpi=300)
    im = Image.open(f"{base}.png")
    if im.mode == "RGBA":
        bg_im = Image.new("RGB", im.size, (255, 255, 255))
        bg_im.paste(im, mask=im.split()[3])
        im = bg_im
    assert im.size == (1200, 1200), f"Expected 1200x1200, got {im.size}"
    im.save(f"{base}.tiff", compression="tiff_lzw", dpi=(300, 300))
    im.close()
    plt.close(fig)
    print(f"saved {base}.{{pdf,svg,png,tiff}} (exact 1200x1200 px @ 300 dpi)")


if __name__ == "__main__":
    main()
