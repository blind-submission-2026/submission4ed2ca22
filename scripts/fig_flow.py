"""Supplementary figure: flow of ICU stays and patients in the three databases (TRIPOD+AI item 20a).

Input: results/tables/flow.json (counts from the cohort steps 01, 03 and 12 and the processed datasets).
Output: figures/fig_flow.{png,pdf}
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.plotstyle import INK, INK2, SLOTS, save, setup  # noqa: E402


def box(ax, x, y, text, color, w=2.9, h=0.62):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=color, lw=1.3))
    ax.text(x, y, text, ha="center", va="center", fontsize=7, color=INK)


def column(ax, x, title, steps, color, final):
    ax.text(x, 9.55, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color=INK)
    y = 8.8
    for k, t in enumerate(steps):
        box(ax, x, y, t, color)
        if k < len(steps) - 1:
            ax.annotate("", xy=(x, y - 0.95), xytext=(x, y - 0.33),
                        arrowprops=dict(arrowstyle="->", color=INK2, lw=0.9))
        y -= 1.28
    y += 1.28
    n = len(final)
    for k, t in enumerate(final):
        xx = x + (k - (n - 1) / 2) * (3.0 / n)
        ax.annotate("", xy=(xx, y - 0.98), xytext=(x, y - 0.33), arrowprops=dict(arrowstyle="->", color=INK2, lw=0.9))
        box(ax, xx, y - 1.38, t, color, w=3.0 / n - 0.08, h=0.8 if t.count("\n") > 1 else 0.62)


def main():
    setup()
    f = json.loads((ROOT / "results/tables/flow.json").read_text())
    m, e, w = f["mimic"], f["eicu"], f["nwicu"]
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(1.4, 10)
    ax.axis("off")
    c = lambda v: f"{v:,}"  # noqa: E731
    column(ax, 1.75, "MIMIC-IV (development)", [
        f"ICU stays\nn = {c(m['all_icu_stays'])}",
        f"Stays meeting Sepsis-3\nn = {c(m['sepsis3_stays'])}",
        f"First qualifying stay per adult patient\nn = {c(m['analysed'])}; {c(m['deaths'])} deaths "
        f"({100 * m['deaths'] / m['analysed']:.1f}%)"], SLOTS[0],
        [f"Training\n{c(m['split']['train'])}", f"Validation\n{c(m['split']['val'])}", f"Test\n{c(m['split']['test'])}"])
    column(ax, 5.25, "eICU-CRD (other hospitals)", [
        f"ICU stays\nn = {c(e['all_icu_stays'])}",
        f"Adults with outcome recorded\nn = {c(e['outcome_available'])}",
        f"Suspected infection\nn = {c(e['suspected_infection_stays'])}",
        f"Stays meeting Sepsis-3\nn = {c(e['sepsis3_stays'])}",
        f"First qualifying stay per patient, {e['hospitals']} hospitals\nn = {c(e['analysed'])}; "
        f"{c(e['deaths'])} deaths ({100 * e['deaths'] / e['analysed']:.1f}%)"], SLOTS[1],
        [f"Adaptation\n{e['adaptation_hospitals']} hospitals\n{c(e['adaptation_patients'])} patients",
         f"Held out\n{e['held_out_hospitals']} hospitals\n{c(e['held_out_patients'])} patients"])
    column(ax, 8.75, "NWICU (separate health system)", [
        f"ICU stays (adults)\nn = {c(w['adult_stays'])}",
        f"Suspected infection\nn = {c(w['suspected_infection_stays'])}",
        f"Stays meeting modified Sepsis-3\nn = {c(w['sepsis_stays'])}",
        f"First qualifying stay per patient\nn = {c(w['analysed'])}; {c(w['deaths'])} deaths "
        f"({100 * w['deaths'] / w['analysed']:.1f}%)"], SLOTS[3],
        ["Zero-shot evaluation only"])
    save(fig, ROOT / "figures/fig_flow")


if __name__ == "__main__":
    main()
