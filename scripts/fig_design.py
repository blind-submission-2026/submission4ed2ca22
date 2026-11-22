"""Figure 1: study design (landmark timeline and input windows, data sources, structure of the graph model ObsGNN)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.plotstyle import INK, INK2, SLOTS, save, setup  # noqa: E402


def bar(ax, x0, x1, y, color, text, h=0.32, tc="white"):
    ax.add_patch(FancyBboxPatch((x0, y - h / 2), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=color, ec="none"))
    ax.text((x0 + x1) / 2, y, text, ha="center", va="center", fontsize=7.5, color=tc)


ASPECT = [1.0]  # data-unit ratio y / x of panel C, so that nodes are drawn as circles


def node(ax, x, y, text, color, r=0.28, fs=6.5, tc="white"):
    ax.add_patch(Ellipse((x, y), 2 * r, 2 * r * ASPECT[0], fc=color, ec="white", lw=0.8, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc, zorder=4)


def arrow(ax, p, q, color, ls="-", rad=0.0, lw=0.9, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=7, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=9, shrinkB=9, zorder=2))


def graph_panel(c):
    c.set_xlim(0, 10)
    c.set_ylim(0, 4.3)
    c.axis("off")
    fw, fh = c.figure.get_size_inches()
    box = c.get_position()
    ASPECT[0] = (4.3 / (box.height * fh)) / (10 / (box.width * fw))
    # left: concept relation graph estimated in MIMIC-IV training patients
    pos = {"Lac": (0.7, 3.2), "MAP": (1.9, 3.5), "Cr": (2.6, 2.4), "BUN": (1.5, 1.6), "Plt": (0.5, 2.0)}
    for u, v in [("Lac", "MAP"), ("Cr", "BUN"), ("Lac", "Plt"), ("MAP", "Cr"), ("BUN", "Plt"), ("Lac", "Cr")]:
        c.plot(*zip(pos[u], pos[v]), color=INK2, lw=0.9, ls="--", zorder=1)
    for k, (x, y) in pos.items():
        node(c, x, y, k, "#d9d8d3", tc=INK)
    c.text(1.55, 0.75, "Relation graph between concepts\n(k most correlated, MIMIC-IV training data)",
           ha="center", va="center", fontsize=7, color=INK)
    c.plot([3.35, 3.35], [0.5, 4.1], color="#e4e3df", lw=1)
    # right: hourly states with observation nodes
    states = {"h − 2": 4.6, "h − 1": 6.2, "h": 8.0}
    for lab, x in states.items():
        c.add_patch(FancyBboxPatch((x - 0.38, 0.85), 0.76, 0.5, boxstyle="round,pad=0,rounding_size=0.08",
                                   fc=SLOTS[0], ec="none", zorder=3))
        c.text(x, 1.1, lab, ha="center", va="center", fontsize=7, color="white", zorder=4)
    arrow(c, (4.6, 1.1), (8.0, 1.1), SLOTS[0], rad=0.35)
    arrow(c, (6.2, 1.1), (8.0, 1.1), SLOTS[0], rad=0.3)
    c.text(6.1, 0.25, "history links from earlier hours", ha="center", fontsize=6.8, color=SLOTS[0])
    obs = [("Lac", 7.0, 3.3), ("Lac′", 7.0, 2.4), ("MAP", 8.0, 3.45), ("Cr", 9.0, 3.3), ("BUN", 9.0, 2.4)]
    for u, v in [("Lac", "MAP"), ("Lac′", "MAP"), ("MAP", "Cr"), ("Cr", "BUN"), ("Lac", "Cr")]:
        pu = next((x, y) for k, x, y in obs if k == u)
        pv = next((x, y) for k, x, y in obs if k == v)
        c.plot(*zip(pu, pv), color=INK2, lw=0.9, ls="--", zorder=1)
    for k, x, y in obs:
        node(c, x, y, k, SLOTS[1])
        arrow(c, (x, y), (8.0, 1.1), SLOTS[1], lw=0.7)
    for x in (4.6, 6.2):
        for dx, y in [(-0.35, 2.6), (0.35, 2.9)]:
            node(c, x + dx, y, "", SLOTS[1], r=0.16)
            arrow(c, (x + dx, y), (x, 1.1), SLOTS[1], lw=0.5)
    c.text(8.0, 4.05, "Observation nodes at hour h (Lac′: previous lactate value)", ha="center", va="center",
           fontsize=6.8, color=INK)
    c.text(9.75, 1.1, "risk\nat h", ha="center", va="center", fontsize=7, color=INK)
    arrow(c, (8.4, 1.1), (9.45, 1.1), INK2, lw=0.9)


JAMIA = "--jamia" in sys.argv


def main():
    setup()
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(7.4, 7.6), gridspec_kw={"height_ratios": [1.25, 1, 1.3]})
    # --- A: timeline (hours relative to onset; compressed display scale) ---
    a.set_xlim(-50, 42)
    a.set_ylim(-0.2, 4.4)
    a.axis("off")
    a.annotate("", xy=(39, 0.3), xytext=(-27, 0.3), arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
    for x, lab in [(-24, "t₀ − 24 h"), (0, "t₀ (Sepsis-3 onset)"), (22, "Landmark L"), (38, "Discharge\nor death")]:
        a.plot([x, x], [0.22, 0.38], color=INK2, lw=1)
        a.text(x, 0.0, lab, ha="center", va="top", fontsize=7.5, color=INK)
    a.axvline(22, ymin=0.08, ymax=0.95, color=INK2, lw=0.8, ls=":")
    bar(a, -24, 22, 1.0, SLOTS[0], "Shared input window [t₀ − 24 h, L] for all models")
    bar(a, 22, 38, 1.0, "#d9d8d3", "Death after L", tc=INK)
    bar(a, -24, 22, 2.1, SLOTS[0], "Graph model: [t₀ − 24 h, L]")
    bar(a, 0, 22, 2.6, SLOTS[1], "Comparators: [t₀, L]")
    a.text(-49, 2.35, "Asymmetric\ncomparison", fontsize=7.5, va="center", color=INK)
    a.text(-49, 1.0, "Information\nparity", fontsize=7.5, va="center", color=INK)
    a.text(-49, 3.6, "Eligibility at L: alive and still in the ICU at t₀ + L (no information after L)\n"
                     "Landmarks L = 3, 6, 12, 24, 48, 96 h", fontsize=7.5, va="center", color=INK)
    a.set_title("A  Landmark design and information windows", loc="left", fontweight="bold", fontsize=9)
    # --- B: data sources and evaluation ---
    b.set_xlim(0, 10)
    b.set_ylim(0, 3.6)
    b.axis("off")
    boxes = [
        (0.0, "MIMIC-IV (development)\n31,910 patients\npatient-level split\n70/10/20", SLOTS[0]),
        (2.55, "eICU-CRD adaptation\n40 hospitals\n(recalibration, fine-\ntuning, training)", SLOTS[2]),
        (5.1, "eICU-CRD held-out\n159 hospitals\nnever used for\nadaptation", SLOTS[1]),
        (7.65, ("NWICU\n6,599 patients\nseparate health system,\nno local data" if JAMIA else "NWICU\n6,599 patients\nthird health system,\nno local data"), SLOTS[3]),
    ]
    for x, t, col in boxes:
        b.add_patch(FancyBboxPatch((x + 0.05, 0.95), 2.25, 1.5, boxstyle="round,pad=0.02,rounding_size=0.1",
                                   fc="white", ec=col, lw=1.6))
        b.text(x + 1.175, 1.7, t, ha="center", va="center", fontsize=7.2, color=INK)
    for x1 in (6.275, 8.825):
        b.annotate("", xy=(x1, 2.5), xytext=(1.175, 2.5), arrowprops=dict(arrowstyle="->", color=INK2, lw=1,
                                                                          connectionstyle="arc3,rad=-0.15"))
    b.text(5.0, 3.35, "zero-shot transport (no data from the target hospitals)", fontsize=7.3, ha="center", color=INK2)
    b.annotate("", xy=(5.1, 1.7), xytext=(4.85, 1.7), arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
    b.text(5.0, 0.4, "Models (identical patients, landmarks, concepts and window): LightGBM-plus/-summary · ObsGNN · "
                     "GRU-D · LSTM · STraTS · SOFA", ha="center", fontsize=7.2, color=INK)
    b.set_title("B  Data sources and evaluation", loc="left", fontweight="bold", fontsize=9)
    c.set_title("C  Structure of the graph model (ObsGNN)", loc="left", fontweight="bold", fontsize=9)
    c.axis("off")
    fig.tight_layout()
    graph_panel(c)  # after the layout, so that the node aspect ratio matches the final axes size
    out = ROOT / ("figures/jamia/fig_design" if JAMIA else "figures/fig_design")
    out.parent.mkdir(parents=True, exist_ok=True)
    save(fig, out)


if __name__ == "__main__":
    main()
