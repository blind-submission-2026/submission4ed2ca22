"""Supplemental Figure S1. Patient selection and landmark eligibility across all four ICU databases (n = 89,365)."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import COHORTS, FULL_W, INK, INK2, LIGHT, MM, OI, ROOT, T, save  # noqa

H = 116


def box(ax, x, y, w, h, title, sub="", fc="white", ec=INK2, title_col=INK, bold=False, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc=fc, ec=ec, lw=lw))
    if sub:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=6.1,
                fontweight="bold" if bold else "normal", color=title_col)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=5.5, color=INK2)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=6.0,
                fontweight="bold" if bold else "normal", color=title_col)


def arrow(ax, x, y0, y1):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=7, lw=0.75, color=INK2))


def main():
    fl = json.loads((T / "flow.json").read_text())
    sc = json.loads((ROOT / "data/interim/sicdb_flow.json").read_text())

    fig = plt.figure(figsize=(FULL_W, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 174)
    ax.set_ylim(0, H)
    ax.axis("off")

    ax.text(3, H - 5.5, "Supplemental Figure S1. Patient selection across four ICU databases (total n = 89,365 Sepsis-3 adults)",
            fontsize=7.6, fontweight="bold", va="baseline", color=INK)

    cols = [
        ("MIMIC-IV v3.1 (USA)", COHORTS["mimic"][1], [
            ("All ICU stays", f"n = {fl['mimic']['all_icu_stays']:,}"),
            ("Adult Sepsis-3 stays", f"n = {fl['mimic']['sepsis3_stays']:,}"),
            ("First Sepsis-3 stay / patient", f"n = {fl['mimic']['analysed']:,} · 1 hospital"),
            ("In-hospital deaths", f"5,545 (17.4%)"),
            ("Patient-level split", "Train 22,337 · Val 3,191\nInternal test 6,382"),
        ]),
        ("eICU-CRD v2.0 (USA)", COHORTS["eicu"][1], [
            ("Adult stays w/ outcome", f"n = {fl['eicu']['outcome_available']:,} (of 200,859)"),
            ("Suspected infection stays", f"n = {fl['eicu']['suspected_infection_stays']:,}"),
            ("Sepsis-3 stays (SOFA ≥ 2)", f"n = {fl['eicu']['sepsis3_stays']:,}"),
            ("First stay / patient", f"n = {fl['eicu']['analysed']:,} · 199 hospitals\nDeaths 5,895 (15.0%)"),
            ("Hospital-cluster split", "159 held-out: 32,732 (4,957 deaths)\n40 adaptation: 6,663"),
        ]),
        ("NWICU v0.1.0 (USA)", COHORTS["nwicu"][1], [
            ("Adult ICU stays", f"n = {fl['nwicu']['adult_stays']:,}"),
            ("Suspected infection stays", f"n = {fl['nwicu']['suspected_infection_stays']:,}"),
            ("Modified Sepsis-3 stays", f"n = {fl['nwicu']['sepsis_stays']:,} (no GCS)"),
            ("First stay / patient", f"n = {fl['nwicu']['analysed']:,} · 1 system\nDeaths 1,224 (18.5%)"),
            ("Zero-shot external test", "All 6,599 patients\n73/89 concepts recorded"),
        ]),
        ("SICdb v1.0 (Europe)", COHORTS["sicdb"][1], [
            ("Adult stays w/ valid LOS", f"n = {sc['valid_icu_los_stays']:,} (of 27,350)"),
            ("Suspected infection stays", f"n = {sc['suspected_infection_stays']:,}"),
            ("Modified Sepsis-3 stays", f"n = {sc['sepsis3_stays']:,} (no GCS)"),
            ("First stay / patient", f"n = {sc['first_sepsis_stay_per_patient']:,} · Salzburg\nDeaths 1,246 (10.9%)"),
            ("Zero-shot external test", "All 11,461 (native SAPS 3)\n83/89 concepts · 5,749 ICU wards"),
        ]),
    ]

    w = 39.5
    xs = [3, 45.8, 88.6, 131.4]
    ys = [92, 74, 56, 36, 13]
    hs = [11.5, 11.5, 11.5, 13.5, 16.5]
    for ci, (hdr, col, steps) in enumerate(cols):
        x = xs[ci]
        dark_txt = col in (OI["skyblue"], OI["orange"])
        box(ax, x, 102.0, w, 6.5, hdr, fc=col, ec=col, title_col=INK if dark_txt else "white", bold=True, lw=0.8)
        for si, (t, s) in enumerate(steps):
            y, h = ys[si] - 6.0, hs[si]
            is_last = si == len(steps) - 1
            box(ax, x, y, w, h, t, s, fc="#F5F8FA" if is_last else "white", ec=col if is_last else "#CCCCCC",
                title_col=INK, bold=is_last, lw=1.0 if is_last else 0.65)
            if si == 0:
                arrow(ax, x + w / 2, 102.0, y + h + 0.3)
            else:
                prev_y = ys[si - 1] - 6.0
                arrow(ax, x + w / 2, prev_y, y + h + 0.3)

    save(fig, "FigureS1_cohort_flow")


if __name__ == "__main__":
    main()
