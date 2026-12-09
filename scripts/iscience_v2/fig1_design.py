"""Figure 1. Four-database, two-continent study design and 89-concept EHR schema coverage."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import (COHORTS, DER, FULL_W, GROUP_COLORS, GROUP_ORDER, INK, INK2, LIGHT, LM, MM, MUTED, OI,  # noqa
                    ax_mm, concept_group, letter_mm, lm_axis, save, text_mm)

H = 168
DBS = ["MIMIC-IV", "eICU-CRD", "NWICU", "SICdb"]


def card(ax, x, y, w, h, color, title, lines, badge):
    dark_txt = color in (OI["skyblue"], OI["orange"])
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc="white", ec=color, lw=1.0))
    ax.add_patch(FancyBboxPatch((x, y + h - 6.0), w, 6.0, boxstyle="round,pad=0,rounding_size=1.6", fc=color,
                                ec=color, lw=1.0))
    ax.add_patch(Rectangle((x, y + h - 6.0), w, 3.0, fc=color, ec="none"))
    ax.text(x + w / 2, y + h - 3.0, title, ha="center", va="center", fontsize=7.2, fontweight="bold",
            color=INK if dark_txt else "white")
    yy = y + h - 9.2
    for ln in lines:
        bold = ln.startswith("**")
        ax.text(x + 2.2, yy, ln.strip("*"), ha="left", va="center", fontsize=6.2,
                fontweight="bold" if bold else "normal", color=INK)
        yy -= 3.45
    txt, bc = badge
    ax.add_patch(FancyBboxPatch((x + 2.0, y + 1.5), w - 4.0, 4.4, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=bc, ec="none"))
    ax.text(x + w / 2, y + 3.7, txt, ha="center", va="center", fontsize=6.2, fontweight="bold", color="white")


def panel_a(fig):
    ax = ax_mm(fig, 0, 0, 174, 74)
    ax.set_xlim(0, 174)
    ax.set_ylim(0, 74)
    ax.axis("off")
    letter_mm(fig, 3, 5, "A", "Two-continent natural experiment: 89,365 adults with Sepsis-3 in four ICU databases")
    w, h, y = 39.5, 36.5, 19.0
    xs = [3, 46, 89, 131.5]
    card(ax, xs[0], y, w, h, COHORTS["mimic"][1], "MIMIC-IV v3.1",
         ["Boston, USA · 2008–2022", "1 hospital (development)", "**n = 31,910", "Deaths 5,545 (17.4%)",
          "Schema 89/89 recorded", "Scores: SOFA, SAPS II, OASIS"], ("Train · tune · internal test", OI["black"]))
    card(ax, xs[1], y, w, h, COHORTS["eicu"][1], "eICU-CRD v2.0",
         ["USA multicentre · 2014–2015", "159 held-out hospitals", "**n = 32,732 (of 39,395)",
          "Deaths 4,957 (15.1%)", "Schema 89/89 recorded", "Benchmark: APACHE IVa"],
         ("Zero-shot · hospital level", OI["blue"]))
    card(ax, xs[2], y, w, h, COHORTS["nwicu"][1], "NWICU v0.1.0",
         ["Chicago, USA · 2020–2022", "1 health system (COVID-19 era)", "**n = 6,599", "Deaths 1,224 (18.5%)",
          "Schema 73/89 · 16 never recorded", "GCS, ABG, FiO2, INR, CVP ..."],
         ("Zero-shot · broad schema gap", OI["vermillion"]))
    card(ax, xs[3], y, w, h, COHORTS["sicdb"][1], "SICdb (Europe)",
         ["Salzburg, Austria · 2013–2021", "1 university hospital", "**n = 11,461", "Deaths 1,246 (10.9%)",
          "Schema 83/89 · 6 never recorded", "GCS (3) + PT, cortisol, TIBC"],
         ("Zero-shot · native SAPS 3", OI["green"]))
    # bracket over the three external cohorts + arrow from the development cohort
    yb = y + h + 2.6
    ax.plot([xs[1] + 1, xs[1] + 1, xs[3] + w - 1, xs[3] + w - 1], [y + h + 0.8, yb, yb, y + h + 0.8], color=INK2,
            lw=0.7)
    ax.add_patch(FancyArrowPatch((xs[0] + w / 2, y + h + 0.6), (xs[1] + 1, yb), connectionstyle="angle,angleA=90,"
                                 "angleB=180,rad=0", arrowstyle="-|>", mutation_scale=7, lw=0.7, color=INK2))
    ax.plot([xs[0] + w / 2, xs[0] + w / 2], [y + h, y + h + 0.6], color=INK2, lw=0.7)
    ax.text((xs[1] + xs[3] + w) / 2, yb + 1.2,
            "External validation: frozen MIMIC-IV 3-seed ensembles, no target-site patients or outcomes",
            ha="center", va="bottom", fontsize=6.2, color=INK2, style="italic")
    # landmark timeline
    ty = 9.0
    x0, x1 = 30, 170
    ax.annotate("", xy=(x1, ty), xytext=(x0 - 4, ty),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK2, mutation_scale=7))
    t24, t0 = x0, x0 + 18
    lms = {L: t0 + (np.log1p(L) / np.log1p(96)) * 104 for L in LM}
    ax.add_patch(Rectangle((t24, ty - 1.4), lms[24] - t24, 2.8, fc=LIGHT, ec="none"))
    ax.text((t24 + lms[24]) / 2, ty + 2.3, "Input window [onset − 24 h, landmark], identical for every model",
            ha="center", va="bottom", fontsize=6.0, color=INK2)
    for xv, lab in [(t24, "−24 h"), (t0, "Sepsis onset")]:
        ax.plot([xv, xv], [ty - 1.8, ty + 1.8], color=INK, lw=0.8)
        ax.text(xv, ty - 2.8, lab, ha="center", va="top", fontsize=6.0, color=INK)
    for L, xv in lms.items():
        ax.plot(xv, ty, marker="v", ms=4.2, color=OI["vermillion"] if L == 24 else INK, ls="none")
        ax.text(xv, ty - 2.8, f"{L} h", ha="center", va="top", fontsize=6.0, color=INK)
    ax.text(3, ty, "Landmarks", ha="left", va="center", fontsize=6.4, fontweight="bold")
    ax.text(x1, ty + 2.3, "Outcome: in-hospital death", ha="right", va="bottom", fontsize=6.0, color=INK2)


def coverage_order(cv):
    cv = cv.copy()
    cv["group"] = [concept_group(c) for c in cv["concept"]]
    cv["mean"] = cv[DBS].mean(axis=1)
    cv["g"] = cv["group"].map({g: i for i, g in enumerate(GROUP_ORDER)})
    return cv.sort_values(["g", "mean"], ascending=[True, False]).reset_index(drop=True)


def panel_b(fig, cv):
    letter_mm(fig, 3, 80, "B", "89-concept transport schema: share of patients with ≥1 value by 24 h")
    ax = ax_mm(fig, 19, 84, 136, 22)
    M = cv[DBS].values.T
    cmap = LinearSegmentedColormap.from_list("cov", ["#F4F8FB", "#9ECAE1", "#2B6A9B", "#08306B"])
    cmap.set_bad(OI["vermillion"])
    im = ax.imshow(np.ma.masked_where(M == 0, M), aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(range(4))
    ax.set_yticklabels(DBS, fontsize=6.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(1, 4):
        ax.axhline(i - 0.5, color="white", lw=0.8)
    gs = cv["group"].values
    starts = [0] + [i for i in range(1, len(gs)) if gs[i] != gs[i - 1]] + [len(gs)]
    short = {"Glasgow Coma Scale": "GCS", "Arterial blood gas": "ABG", "Oxygen & ventilation": "O2/vent",
             "Vital signs & CVP": "Vitals/CVP", "Coagulation": "Coag", "Haematology": "Haematology",
             "Chemistry & other": "Chemistry, drug levels and other laboratory tests"}
    for a, b in zip(starts[:-1], starts[1:]):
        g = gs[a]
        ax.axvline(a - 0.5, color="white", lw=1.2)
        ax.add_patch(Rectangle((a - 0.5, 3.72), b - a, 0.36, fc=GROUP_COLORS[g], ec="white", lw=0.6, clip_on=False))
        ax.text((a + b - 1) / 2, 4.25, short[g], ha="center", va="top", fontsize=6.0, color=INK, clip_on=False)
    ax.set_ylim(3.5, -0.5)
    cax = ax_mm(fig, 159, 85.5, 2.2, 12.5)
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(["0", "0.5", "1"])
    cb.ax.tick_params(labelsize=6, length=2)
    cb.outline.set_linewidth(0.4)
    text_mm(fig, 157.6, 84.0, "Coverage", fontsize=6)
    sw = ax_mm(fig, 159, 101.0, 2.2, 2.2)
    sw.add_patch(Rectangle((0, 0), 1, 1, fc=OI["vermillion"], ec="none"))
    sw.axis("off")
    text_mm(fig, 162.5, 103.0, "never\nrecorded", fontsize=5.8, linespacing=0.95)


def panel_c(fig):
    ab = pd.read_csv(DER / "absent_concepts.csv")
    concepts = list(dict.fromkeys(ab.concept))
    order = []
    for g in GROUP_ORDER:
        order += [c for c in concepts if concept_group(c) == g]
    nwa = set(ab.query("cohort == 'NWICU'").concept)
    sca = set(ab.query("cohort == 'SICdb'").concept)
    letter_mm(fig, 3, 118, "C", "Concepts never recorded")
    ax = ax_mm(fig, 33, 128, 30, 36.5)
    n = len(order)
    for i, c in enumerate(order):
        yv = n - 1 - i
        ax.add_patch(Rectangle((-0.78, yv - 0.42), 0.2, 0.84, fc=GROUP_COLORS[concept_group(c)], ec="none",
                               clip_on=False))
        for j, (S, col) in enumerate([(nwa, COHORTS["nwicu"][1]), (sca, COHORTS["sicdb"][1])]):
            if c in S:
                ax.plot(j, yv, "o", ms=4.8, color=col, mec="white", mew=0.4)
            else:
                ax.plot(j, yv, "o", ms=3.0, mfc="white", mec=MUTED, mew=0.5)
    lab = {"Iron Binding Capacity, Total": "TIBC", "Peak inspiratory pressure": "Peak insp. pressure"}
    ax.set_yticks(range(n))
    ax.set_yticklabels([lab.get(c, c) for c in order[::-1]], fontsize=6.0)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["NWICU\n16 absent", "SICdb\n6 absent"], fontsize=6.2)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=1)
    ax.set_xlim(-0.6, 1.9)
    ax.set_ylim(-0.7, n - 0.3)
    for s in ax.spines.values():
        s.set_visible(False)
    shared = [c for c in order if c in nwa and c in sca]
    i0 = order.index(shared[0])
    ax.add_patch(Rectangle((-0.42, n - i0 - len(shared) - 0.5), 1.84, len(shared), fc="none", ec=INK, lw=0.6,
                           ls=(0, (2, 1.5))))
    ax.text(1.62, n - i0 - 1 - (len(shared) - 1) / 2, "shared", rotation=90, ha="center", va="center", fontsize=5.8,
            color=INK2)


def panel_d(fig):
    s = pd.read_csv(DER / "coverage_summary_4db.csv")
    letter_mm(fig, 76, 118, "D", "Recording density differs across health systems")
    ax = ax_mm(fig, 91, 129, 32, 27)
    ax2 = ax_mm(fig, 140, 129, 32, 27)
    key = {"MIMIC-IV": "mimic", "eICU-CRD": "eicu", "NWICU": "nwicu", "SICdb": "sicdb"}
    hs = []
    for db, ck in key.items():
        g = s[s.database == db].set_index("landmark").reindex(LM)
        lab, col, mk = COHORTS[ck]
        ax.plot(range(6), g["concepts_median"], marker=mk, color=col, mec="white", mew=0.3)
        ax2.plot(range(6), g["obs_median"], marker=mk, color=col, mec="white", mew=0.3)
        hs.append(Line2D([], [], color=col, marker=mk, label=db, mec="white", mew=0.3))
    lm_axis(ax)
    lm_axis(ax2)
    ax.set_ylabel("Concepts recorded per\npatient (median, of 89)")
    ax2.set_ylabel("Observations per\npatient (median)")
    ax2.set_yscale("log")
    ax2.set_yticks([100, 300, 1000])
    ax2.set_yticklabels(["100", "300", "1,000"])
    ax2.minorticks_off()
    ax.set_ylim(30, 60)
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(91 / 174, 1 - 121.5 / H), ncol=4, fontsize=6.2,
               handlelength=1.8, columnspacing=1.4, borderaxespad=0)


def main():
    cv = coverage_order(pd.read_csv(DER / "coverage_4db.csv"))
    fig = plt.figure(figsize=(FULL_W, H * MM))
    panel_a(fig)
    panel_b(fig, cv)
    panel_c(fig)
    panel_d(fig)
    save(fig, "Figure1")


if __name__ == "__main__":
    main()
