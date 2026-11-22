"""Main figures as native PowerPoint slides (every element editable), drawn from the result tables.

  python scripts/fig_pptx.py [1 2 ...]        -> figures/pptx/Figure<n>.pptx
  python scripts/export_pptx.py figures/pptx/Figure*.pptx --out manuscript/jamia/build/figures
Slide size = printed size (180 mm wide unless noted). Fonts: Arial. Colours and markers: src/hgnn/pptfig.py.
One colour and one marker per model in every figure: LightGBM-plus orange squares, ObsGNN blue circles, STraTS aqua
diamonds, GRU-D grey triangles. Magnitudes of LightGBM-plus use an orange ramp. NWICU is drawn in black.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn import pptfig as pf  # noqa: E402
from hgnn.pptfig import (AQUA, BLUE, GREY, INK, INK2, MODELS, MUTED, ORANGE, ORANGE_RAMP, TINT, VIOLET, WHITE,  # noqa
                         Axes, Fig, text_width)

T = ROOT / "results/tables"
OUT = ROOT / "figures/pptx"
LM = [3, 6, 12, 24, 48, 96]
LABS = [f"{h}" for h in LM]
XLAB = "Hours after sepsis onset"
ORDER = ["lgbm_plus", "gnn", "strats", "grud"]
IDX = np.arange(6)


def lm_axis(ax, label=True):
    ax.xticks(range(6), LABS)
    if label:
        ax.xlabel(XLAB)


def dodge(k, n, step=0.13):
    return (k - (n - 1) / 2) * step


def model_legend(f, x, y, keys, **kw):
    return f.legend(x, y, [(MODELS[k][2], dict(color=MODELS[k][0], marker=MODELS[k][1])) for k in keys], cols=len(keys),
                    **kw)


# ------------------------------------------------------------------------------------------------ Figure 1
def fig1():
    f = Fig(180, 123)
    # ---------------- A: landmark design
    f.label(3.0, 2.5, "A", "Landmark design")
    ya, xm, x0, xe = 22.5, 30.0, 70.0, 164.0
    lms = [80.0 + 8.0 * k for k in range(6)]
    xl = lms[3]                                                   # example landmark: 24 hours
    f.rect(xm, 11.5, xl - xm, 5.2, fill=INK2)
    f.text((xm + xl) / 2, 14.1, "Input window, identical for all models", size=6.5, color=WHITE)
    f.rect(xl + 0.6, 11.5, xe - xl - 0.6, 5.2, fill="e4e3df")
    f.text((xl + xe) / 2, 14.1, "Outcome: in-hospital death after the landmark", size=6.5, color=INK)
    for x in (xm, xl, xe):
        f.line(x, 16.7, x, ya, MUTED, 0.4, cap_round=False)
    f.line(18.0, ya, 173.0, ya, INK2, 0.75, arrow=True)
    for x in (xm, x0):
        f.line(x, ya - 1.0, x, ya + 1.0, INK2, 0.75, cap_round=False)
    for k, x in enumerate(lms):
        f.marker(x, ya, "circle", INK if k == 3 else MUTED, 6.0 if k == 3 else 4.4)
        f.text(x, ya + 2.0, LABS[k], size=6.5, color=INK if k == 3 else INK2, bold=(k == 3), ha="c", va="t")
    f.text(xm, ya + 2.0, "24 hours before\nsepsis onset", size=6.5, ha="c", va="t")
    f.text(x0, ya + 2.0, "Sepsis\nonset", size=6.5, ha="c", va="t")
    f.text(xe, ya + 2.0, "Hospital discharge\nor death", size=6.5, ha="c", va="t")
    f.text(100.0, ya + 5.6, "Landmarks (hours after onset)", size=6.5, ha="c", va="t")
    f.text(xm, 8.6, "At each landmark, patients who are alive and still in the ICU are eligible. Example: landmark at 24 hours.",
           size=6.5, color=MUTED, ha="l", va="m")

    # ---------------- B: data sources and evaluation
    f.label(3.0, 37.0, "B", "Data sources and evaluation")
    bw, bh, by = 39.0, 18.0, 51.5
    bx = [5.0, 49.3, 93.6, 137.9]
    boxes = [("MIMIC-IV", "31,910 patients, 1 hospital", "Development and internal test", None),
             ("eICU-CRD adaptation hospitals", "6,663 patients, 40 hospitals", "Recalibration, fine-tuning, training",
              None),
             ("eICU-CRD held-out hospitals", "32,732 patients, 159 hospitals", "Evaluation only", "f4f3f0"),
             ("NWICU", "6,599 patients, 1 health system", "Evaluation only", "f4f3f0")]
    for x, (t, l1, l2, fill) in zip(bx, boxes):
        f.rect(x, by, bw, bh, fill=fill or WHITE, line=pf.AXIS, lw=0.75, radius=1.6)
        f.text(x + bw / 2, by + 4.4, t, size=7, color=INK, bold=True)
        f.text(x + bw / 2, by + 9.6, l1, size=6.3)
        f.text(x + bw / 2, by + 13.6, l2, size=6.3)
    bus = 46.3
    cx = [x + bw / 2 for x in bx]
    f.polyline([(cx[0], by), (cx[0], bus), (cx[3], bus)], INK2, 0.75)
    f.line(cx[2], bus, cx[2], by - 0.3, INK2, 0.75, arrow=True)
    f.line(cx[3], bus, cx[3], by - 0.3, INK2, 0.75, arrow=True)
    f.text((cx[0] + cx[3]) / 2, bus - 1.6, "Models applied without any local data (zero-shot)", size=6.5, ha="c", va="b")
    f.line(bx[0] + bw, by + bh / 2, bx[1] - 0.3, by + bh / 2, INK2, 0.75, arrow=True)
    f.line(bx[1] + bw, by + bh / 2, bx[2] - 0.3, by + bh / 2, INK2, 0.75, arrow=True)

    # ---------------- C: graph model
    cy = 75.0                                                     # top of the lower row
    f.label(3.0, cy, "C", "Graph model (ObsGNN)")
    g = f.group()
    nodes = {"Lac": (10.5, cy + 14.5), "MAP": (23.5, cy + 10.5), "Cr": (33.0, cy + 20.0), "Plt": (8.5, cy + 27.5),
             "BUN": (21.5, cy + 31.0)}
    for a_, b_ in [("Lac", "MAP"), ("Lac", "Cr"), ("MAP", "Cr"), ("Lac", "Plt"), ("Plt", "BUN"), ("BUN", "Cr")]:
        f.line(*nodes[a_], *nodes[b_], MUTED, 0.6, "sysdash", shapes=g)
    for n, (x, y) in nodes.items():
        f.ellipse(x, y, 7.0, 7.0, fill="e4e3df", shapes=g)
        f.text(x, y, n, size=6.3, color=INK, shapes=g)
    f.text(21.0, cy + 37.5, "Relation graph between variables\n(strongest correlations in\nMIMIC-IV training data)",
           size=6.3, ha="c", va="t", shapes=g)
    g = f.group()
    sy = cy + 32.5
    st = {"h−2": (56.0, sy), "h−1": (70.5, sy), "h": (87.5, sy)}
    obs = {"Lac": (77.5, cy + 12.5), "MAP": (87.5, cy + 9.5), "Cr": (97.5, cy + 12.5), "Lac′": (80.0, cy + 21.0),
           "BUN": (95.0, cy + 21.0)}
    for a_, b_ in [("Lac", "MAP"), ("MAP", "Cr"), ("Cr", "BUN"), ("Lac′", "MAP")]:
        f.line(*obs[a_], *obs[b_], BLUE, 0.6, "sysdash", shapes=g)
    hx, hy = st["h"]
    for n, (x, y) in obs.items():
        f.line(x, y, hx + (x - hx) * 0.22, hy - 3.2, BLUE, 0.6, shapes=g, arrow=True)
    for n, (x, y) in obs.items():
        f.ellipse(x, y, 7.0, 7.0, fill=TINT[BLUE], line=BLUE, lw=0.75, shapes=g)
        f.text(x, y, n, size=6.3, color=INK, shapes=g)
    for key in ("h−2", "h−1"):
        sx, _ = st[key]
        for dx, dy in ((-3.2, -9.5), (3.2, -12.0)):
            f.line(sx + dx, sy + dy, sx + dx * 0.3, sy - 3.2, BLUE, 0.6, shapes=g, arrow=True)
            f.ellipse(sx + dx, sy + dy, 4.2, 4.2, fill=TINT[BLUE], line=BLUE, lw=0.75, shapes=g)
    f.bezier((st["h−2"][0], hy + 3.0), (71.0, hy + 11.0), (hx - 2.0, hy + 3.2), BLUE, 0.75, shapes=g, arrow=True)
    f.bezier((st["h−1"][0], hy + 3.0), (79.0, hy + 6.5), (hx - 0.5, hy + 3.2), BLUE, 0.75, shapes=g, arrow=True)
    for n, (x, y) in st.items():
        f.rect(x - 5.0, y - 3.0, 10.0, 6.0, fill=BLUE, radius=1.0, shapes=g)
        f.text(x, y, n, size=6.5, color=WHITE, bold=True, shapes=g)
    f.line(hx + 5.0, hy, hx + 9.5, hy, INK2, 0.75, shapes=g, arrow=True)
    f.text(hx + 10.3, hy, "Risk at\nhour h", size=6.5, color=INK, ha="l", va="m", shapes=g)
    f.text(87.5, cy + 4.3, "Observation nodes at hour h", size=6.3, color=MUTED, shapes=g)
    f.text(63.0, sy + 10.5, "Links from earlier hours", size=6.3, color=MUTED, shapes=g)
    f.text(49.5, sy, "Hourly\npatient states", size=6.3, color=MUTED, ha="r", va="m", shapes=g)

    # ---------------- D: variables that NWICU does not record
    dx0 = 110.5
    f.label(dx0 - 2.5, cy, "D", "Variables that NWICU does not record")
    g = f.group()
    pitch, cell = 2.18, 1.86
    for k in range(89):
        x, y = dx0 + (k % 30) * pitch, cy + 8.0 + (k // 30) * pitch
        if k < 73:
            f.rect(x, y, cell, cell, fill="c9c8c4", shapes=g)
        else:
            f.rect(x + 0.12, y + 0.12, cell - 0.24, cell - 0.24, fill=WHITE, line=INK, lw=0.6, shapes=g)
    ly = cy + 17.2
    f.rect(dx0, ly - cell / 2, cell, cell, fill="c9c8c4", shapes=g)
    f.text(dx0 + 3.2, ly, "73 variables recorded in NWICU", size=6.3, ha="l", va="m", shapes=g)
    f.rect(dx0 + 0.12, ly + 3.6 - cell / 2 + 0.12, cell - 0.24, cell - 0.24, fill=WHITE, line=INK, lw=0.6, shapes=g)
    f.text(dx0 + 3.2, ly + 3.6 - 1.35, "16 not recorded: Glasgow Coma Scale, FiO_{2},\narterial blood gases, INR and others",
           size=6.3, ha="l", va="t", shapes=g)
    g = f.group()
    steps = ["The 16 variables are removed from MIMIC-IV test data:\nhow much AUROC is lost?",
             "A model is trained on the 73 recorded variables\nand tested in NWICU.",
             "Both steps are repeated in the held-out eICU-CRD hospitals."]
    y = cy + 27.5
    for k, t in enumerate(steps):
        f.ellipse(dx0 + 1.5, y + 1.35, 3.0, 3.0, fill=INK2, shapes=g)
        f.text(dx0 + 1.5, y + 1.35, str(k + 1), size=6.0, color=WHITE, bold=True, shapes=g)
        f.text(dx0 + 4.4, y, t, size=6.3, color=INK, ha="l", va="t", shapes=g)
        y += 2.67 * (t.count("\n") + 1) + 1.5
    return f


# ------------------------------------------------------------------------------------------------ Figure 2
def fig2():
    m = pd.read_csv(T / "main/metrics.csv").set_index(["model", "landmark"])
    pd_ = pd.read_csv(T / "main/paired_diff.csv")
    pd_ = pd_[pd_["metric"] == "auroc"].set_index(["vs", "landmark"])
    ct = pd.read_csv(T / "controls/paired_diff.csv")
    ct = ct[ct["metric"] == "auroc"].set_index(["vs", "landmark"])
    f = Fig(180, 66)
    top, h, w = 8.5, 40.0, 46.0
    xs = [13.5, 74.5, 135.0]

    a = Axes(f, xs[0], top, w, h, ylim=(0.82, 0.89), n=6)
    a.grid_y([0.82, 0.84, 0.86, 0.88])
    a.spines()
    a.yticks([0.82, 0.84, 0.86, 0.88])
    lm_axis(a)
    a.ylabel("AUROC")
    for k in reversed(ORDER):                                             # drawn back to front
        c, mk, _ = MODELS[k]
        g = m.loc[k].loc[LM]
        a.series(IDX + dodge(ORDER.index(k), 4), g["auroc"].values, c, mk, g["auroc_lo"].values, g["auroc_hi"].values)
    a.title("A", "Discrimination in the MIMIC-IV test set")

    b = Axes(f, xs[1], top, w, h, ylim=(-0.03, 0.02), n=6)
    b.grid_y([-0.03, -0.02, -0.01, 0.01, 0.02])
    b.spines()
    b.yticks([-0.03, -0.02, -0.01, 0.0, 0.01, 0.02])
    b.hline(0, INK2, 0.6)
    lm_axis(b)
    b.ylabel("Difference in AUROC", dx=10.5)
    comp = ["gnn", "strats", "grud"]
    for k in reversed(comp):
        c, mk, _ = MODELS[k]
        g = pd_.loc[k].loc[LM]
        b.series(IDX + dodge(comp.index(k), 3, 0.2), -g["diff"].values, c, mk, -g["hi"].values, -g["lo"].values,
                 line=False)
    b.text(-0.42, 0.0172, "Higher than LightGBM-plus", size=6, color=MUTED, ha="l", va="m")
    b.text(-0.42, -0.0272, "Lower than LightGBM-plus", size=6, color=MUTED, ha="l", va="m")
    b.title("B", "Paired difference from LightGBM-plus", dx=10.5)

    c_ = Axes(f, xs[2], top, w - 4.0, h, ylim=(-0.006, 0.021), n=6)
    c_.grid_y([-0.006, 0.006, 0.012, 0.018])
    c_.spines()
    c_.yticks([-0.006, 0.0, 0.006, 0.012, 0.018], fmt="{:.3f}")
    c_.hline(0, INK2, 0.6)
    lm_axis(c_)
    c_.ylabel("Difference in AUROC", dx=11.5)
    for j, (k, hollow) in enumerate([("ctrl_random", False), ("ctrl_novar", True)]):
        g = ct.loc[k].loc[LM]
        c_.series(IDX + dodge(j, 2, 0.2), g["diff"].values, BLUE, "circle", g["lo"].values, g["hi"].values,
                  hollow=hollow, line=False)
    f.legend(xs[2] + 6.5, top + 2.0, [("Random relation graph", dict(color=BLUE, marker="circle", line=False)),
                                     ("No links between observations",
                                      dict(color=BLUE, marker="circle", hollow=True, line=False))],
             shapes=c_.s, dy=3.5, key=3.0)
    c_.title("C", "ObsGNN minus structure control", dx=11.5)

    model_legend(f, 20.0, 61.5, ORDER)
    return f


# ------------------------------------------------------------------------------------------------ Figure 3
def fig3():
    p = pd.read_csv(T / "transport/pooled.csv")
    p["key"] = p["model"].str.replace(r"_v5_s0$", "", regex=True)
    p = p.set_index(["key", "strategy", "landmark"])
    meta = pd.read_csv(T / "transport/meta_reml.csv")
    meta["key"] = meta["model"].str.replace(r"_v5_s0$", "", regex=True)
    meta = meta[meta["landmark"] == 24].set_index(["key", "strategy"])
    nw = pd.read_csv(T / "nwicu/metrics.csv").set_index(["model", "landmark"])
    f = Fig(180, 70)
    top, h = 8.5, 44.0
    yl, yt = (0.64, 0.89), [0.65, 0.70, 0.75, 0.80, 0.85]

    a = Axes(f, 13.5, top, 45.0, h, ylim=yl, n=6)
    a.grid_y(yt)
    a.spines()
    a.yticks(yt)
    lm_axis(a)
    a.ylabel("AUROC")
    for k in reversed(ORDER):
        c, mk, _ = MODELS[k]
        x = IDX + dodge(ORDER.index(k), 4)
        gi = p.loc[(k, "internal_mimic")].loc[LM]
        a.plot(x, gi["auroc"].values, c, 1.0, "sysdash")
        a.markers(x, gi["auroc"].values, mk, c, 4.2, hollow=True)
    for k in reversed(ORDER):
        c, mk, _ = MODELS[k]
        x = IDX + dodge(ORDER.index(k), 4)
        gz = p.loc[(k, "zero_shot")].loc[LM]
        a.series(x, gz["auroc"].values, c, mk, gz["auroc_lo"].values, gz["auroc_hi"].values)
    a.text(-0.4, 0.882, "MIMIC-IV test set (open markers)", size=6, color=MUTED, ha="l", va="m")
    a.text(-0.4, 0.675, "159 held-out eICU-CRD hospitals,\nno local data (filled markers)", size=6, color=MUTED, ha="l",
           va="m")
    a.title("A", "Development data and held-out hospitals")

    rows = [("zero_shot", "No local data\n(zero-shot)"), ("fine_tuned", "Fine-tuned on\n40 hospitals"),
            ("scratch", "Trained only on\n40 hospitals")]
    b = Axes(f, 84.0, top, 37.0, h, ylim=(13.3, -0.9), xlim=(0.68, 0.875))
    xt = [0.70, 0.75, 0.80, 0.85]
    b.grid_x(xt)
    b.spines(left=False)
    b.xticks(xt, [f"{t:.2f}" for t in xt])
    b.xlabel("Pooled AUROC at 24 hours")
    for gi_, (st, lab) in enumerate(rows):
        base = gi_ * 4.7
        b.f.text(b.x0 - 1.8, b.Y(base + 1.5), lab, size=6.5, ha="r", va="m", shapes=b.s)
        for j, k in enumerate(ORDER):
            c, mk, _ = MODELS[k]
            r = meta.loc[(k, st)]
            y = base + j
            b.f.line(b.X(r["pi_lo"]), b.Y(y), b.X(r["pi_hi"]), b.Y(y), c, 0.7, shapes=b.s)
            b.f.line(b.X(r["ci_lo"]), b.Y(y), b.X(r["ci_hi"]), b.Y(y), c, 2.6, shapes=b.s)
            b.f.marker(b.X(r["pooled"]), b.Y(y), mk, c, 4.6, shapes=b.s)
    b.title("B", "Hospital-level meta-analysis", dx=19.5)

    c_ = Axes(f, 135.0, top, 42.0, h, ylim=yl, n=6)
    c_.grid_y(yt)
    c_.spines()
    c_.yticks(yt)
    lm_axis(c_)
    c_.ylabel("AUROC")
    for k in reversed(ORDER):
        c, mk, _ = MODELS[k]
        g = nw.loc[k].loc[LM]
        c_.series(IDX + dodge(ORDER.index(k), 4), g["auroc"].values, c, mk, g["auroc_lo"].values, g["auroc_hi"].values)
    c_.text(-0.4, 0.882, "NWICU, no local data", size=6, color=MUTED, ha="l", va="m")
    c_.title("C", "Separate health system")

    model_legend(f, 13.5, 65.5, ORDER)
    note = "95% CI (thick) and 95% prediction interval (thin)"
    kx = 177.0 - text_width(note, 6.5) - 10.5
    f.line(kx, 65.5, kx + 9.0, 65.5, GREY, 0.7)
    f.line(kx + 2.5, 65.5, kx + 6.5, 65.5, GREY, 2.6)
    f.text(kx + 10.2, 65.5, note, size=6.5, ha="l", va="m")
    return f


# ------------------------------------------------------------------------------------------------ Figure 4
GROUP_ROWS = [("Glasgow Coma Scale", "Glasgow Coma Scale (3)"), ("Oxygen and ventilation", "Oxygen and ventilation (3)"),
              ("Arterial blood gases", "Arterial blood gases (5)"), ("Other", "Other variables (5)"),
              ("All 16 concepts", "All 16 variables")]


def fig4():
    au = pd.read_csv(T / "missing/auroc.csv").set_index(["setting", "landmark"])
    sh = pd.read_csv(T / "missing/share.csv").set_index(["model", "landmark"])
    gr = pd.read_csv(T / "missing/groups.csv").set_index(["group", "landmark"])
    gn = pd.read_csv(T / "missing/gain.csv").set_index(["setting", "landmark"])
    f = Fig(180, 119)
    top, h = 8.5, 40.0
    yl, yt = (0.64, 0.89), [0.65, 0.70, 0.75, 0.80, 0.85]
    # A, B: AUROC in MIMIC-IV with all variables, with the 16 removed, and in NWICU
    for key, mkey, x0, letter in [("lgbm", "lgbm_plus", 13.5, "A"), ("gnn", "gnn", 74.0, "B")]:
        c, mk, name = MODELS[mkey]
        ax = Axes(f, x0, top, 34.0, h, ylim=yl, n=6)
        ax.grid_y(yt)
        ax.spines()
        ax.yticks(yt)
        lm_axis(ax)
        ax.ylabel("AUROC")
        nw = "nwicu_lgbm89" if key == "lgbm" else "nwicu_gnn89"
        for setting, col, hollow, dash, dx, lab in [
                (nw, INK, False, None, 0.14, "NWICU"),
                (f"mimic_{key}_masked", c, True, "sysdash", 0.0, "MIMIC-IV,\n16 variables\nremoved"),
                (f"mimic_{key}_full", c, False, None, -0.14, "MIMIC-IV,\nall variables")]:
            g = au.loc[setting].loc[LM]
            ax.series(IDX + dx, g["auroc"].values, col, mk, g["lo"].values, g["hi"].values, dash=dash, hollow=hollow)
            f.text(x0 + 34.0 + 1.8, ax.Y(g["auroc"].values[-1]), lab, size=6.3, ha="l", va="m", shapes=ax.s)
        ax.title(letter, name)
    # C: share of the loss reproduced by removal
    cax = Axes(f, 137.5, top, 39.5, h, ylim=(0, 125), n=6)
    cax.grid_y([25, 50, 75, 100])
    cax.spines()
    cax.yticks([0, 25, 50, 75, 100], fmt="{:.0f}")
    lm_axis(cax)
    cax.ylabel("Share of the loss in NWICU (%)", dx=8.5)
    for j, (key, mkey) in enumerate([("gnn", "gnn"), ("lgbm", "lgbm_plus")]):
        c, mk, _ = MODELS[mkey]
        g = sh.loc[key].loc[LM] * 100
        cax.series(IDX + dodge(1 - j, 2, 0.18), g["share"].values, c, mk, g["lo"].values, g["hi"].values)
    f.legend(137.5 + 2.5, cax.Y(17.0), [(MODELS[k][2], dict(color=MODELS[k][0], marker=MODELS[k][1]))
                                        for k in ("lgbm_plus", "gnn")], dy=3.4, shapes=cax.s)
    cax.title("C", "Loss reproduced by removal", dx=8.5)

    # D: loss by group of removed variables (orange ramp = LightGBM-plus)
    ty = 72.5
    f.label(4.5, ty - 6.2, "D", "Loss of AUROC by group of removed variables")
    g_ = f.group()
    x0, cw, ch, vmax = 46.0, 8.4, 5.0, 0.08
    y = ty
    for r, (key, lab) in enumerate(GROUP_ROWS):
        if r == 4:
            y += 1.2
        f.text(x0 - 1.8, y + ch / 2, lab, size=6.5, color=INK if r == 4 else INK2, bold=(r == 4), ha="r", va="m",
               shapes=g_)
        for j, L in enumerate(LM):
            v = gr.loc[(key, L), "loss"]
            q = min(len(ORANGE_RAMP) - 1, max(0, int(v / vmax * len(ORANGE_RAMP))))
            f.rect(x0 + j * cw + 0.15, y + 0.15, cw - 0.3, ch - 0.3, fill=ORANGE_RAMP[q], shapes=g_)
            f.text(x0 + (j + 0.5) * cw, y + ch / 2, f"{v:.3f}", size=6.2, color=WHITE if q >= 5 else INK, shapes=g_)
        y += ch
    for j, L in enumerate(LM):
        f.text(x0 + (j + 0.5) * cw, y + 1.2, f"{L}", size=6.5, ha="c", va="t", shapes=g_)
    f.text(x0 + 3 * cw, y + 5.0, XLAB, size=7, color=INK, ha="c", va="t", shapes=g_)
    f.text(x0 + 6 * cw, y + 10.0, "LightGBM-plus, MIMIC-IV test set; number of variables in brackets", size=6, color=MUTED,
           ha="r", va="t", shapes=g_)

    # E: gain from training on the recorded variables, three settings
    ey, eh = 78.0, 27.5
    f.label(104.5, ty - 6.2, "E", "Gain from training on recorded variables")
    sets = [("MIMIC-IV test set, 16 concepts removed", "MIMIC-IV,\n16 removed"),
            ("Held-out eICU-CRD hospitals, 16 concepts removed", "eICU-CRD,\n16 removed"),
            ("NWICU, 16 concepts not recorded", "NWICU,\n16 not recorded")]
    xs = [117.0, 138.0, 159.0]
    for k, (key, lab) in enumerate(sets):
        ax = Axes(f, xs[k], ey, 18.5, eh, ylim=(-0.01, 0.08), n=6)
        ax.grid_y([0.02, 0.04, 0.06, 0.08])
        ax.spines(left=(k == 0))
        if k == 0:
            ax.yticks([0, 0.02, 0.04, 0.06, 0.08])
            ax.ylabel("Gain in AUROC", dx=10.0)
        ax.hline(0, INK2, 0.6)
        ax.xticks(range(6), LABS, size=5.8)
        g = gn.loc[key].loc[LM]
        ax.series(IDX, g["diff"].values, ORANGE, "square", g["lo"].values, g["hi"].values, lw=0.9, size=4.0)
        f.text(xs[k] + 9.25, ey - 1.0, lab, size=6.0, color=INK2, ha="c", va="b", shapes=ax.s)
    f.text(xs[1] + 9.25, ey + eh + 5.4, XLAB, size=7, color=INK, ha="c", va="t")
    return f


# ------------------------------------------------------------------------------------------------ Figure 5
LABEL = {"age": "Age", "RDW": "Red cell distribution width", "PTT": "Partial thromboplastin time",
         "SpO2": "SpO_{2}", "FiO2": "FiO_{2}", "RASS": "RASS", "LDH": "Lactate dehydrogenase", "WBC": "White cell count"}


def fig5():
    s = pd.read_csv(T / "shap_concepts.csv")
    top = s.groupby("concept")["share"].mean().sort_values(ascending=False).head(15).index.tolist()
    sh = s.pivot(index="concept", columns="landmark", values="share").loc[top, LM] * 100
    rk = s.pivot(index="concept", columns="landmark", values="rank").loc[top, LM]
    f = Fig(180, 82)
    # A: heat map (orange ramp = LightGBM-plus)
    x0, y0, cw, ch = 45.0, 9.5, 9.0, 4.1
    g = f.group()
    vmax = 8.5
    for i, c in enumerate(top):
        f.text(x0 - 1.8, y0 + (i + 0.5) * ch, LABEL.get(c, c), size=6.5, ha="r", va="m", shapes=g)
        for j, L in enumerate(LM):
            v = sh.loc[c, L]
            q = min(len(ORANGE_RAMP) - 1, int(v / vmax * len(ORANGE_RAMP)))
            f.rect(x0 + j * cw + 0.15, y0 + i * ch + 0.15, cw - 0.3, ch - 0.3, fill=ORANGE_RAMP[q], shapes=g)
            f.text(x0 + (j + 0.5) * cw, y0 + (i + 0.5) * ch, f"{int(rk.loc[c, L])}", size=6.2,
                   color=WHITE if q >= 5 else INK, ha="c", va="m", shapes=g)
    for j, L in enumerate(LM):
        f.text(x0 + (j + 0.5) * cw, y0 + 15 * ch + 1.2, f"{L}", size=6.5, ha="c", va="t", shapes=g)
    f.text(x0 + 3 * cw, y0 + 15 * ch + 5.0, XLAB, size=7, color=INK, ha="c", va="t", shapes=g)
    # colour key
    kx, ky, kw = x0 + 6 * cw + 3.0, y0, 2.6
    kh = 15 * ch / len(ORANGE_RAMP)
    for q, col in enumerate(ORANGE_RAMP):
        f.rect(kx, ky + (len(ORANGE_RAMP) - 1 - q) * kh, kw, kh, fill=col, shapes=g)
    for v in [0, 2, 4, 6, 8]:
        yy = ky + 15 * ch * (1 - v / vmax)
        f.line(kx + kw, yy, kx + kw + 0.8, yy, pf.AXIS, 0.5, shapes=g, cap_round=False)
        f.text(kx + kw + 1.5, yy, f"{v}", size=6.5, ha="l", va="m", shapes=g)
    f.text(kx + kw + 6.5, ky + 7.5 * ch, "Share of total importance (%)", size=7, color=INK, rot=90, shapes=g)
    f.label(4.0, 3.3, "A", "LightGBM-plus: importance by variable (number = rank)", shapes=g)

    # B: scatter, ObsGNN occlusion vs LightGBM-plus SHAP share at 24 h
    occ = pd.read_csv(T / "gnn_occlusion.csv")
    j = occ[occ["landmark"] == 24].merge(s[s["landmark"] == 24], on="concept")
    rho = pd.read_csv(T / "importance_agreement.csv").set_index("landmark").loc[24, "spearman"]
    b = Axes(f, 132.0, 9.5, 44.0, 61.5, ylim=(0.0004, 0.7), xlim=(0.003, 12), xlog=True, ylog=True)
    b.grid_y([0.001, 0.01, 0.1])
    b.grid_x([0.01, 0.1, 1, 10])
    b.spines()
    b.yticks([0.001, 0.01, 0.1], fmt=lambda t: f"{t:g}")
    b.xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    b.xlabel("LightGBM-plus: share of importance (%)", dy=5.0)
    b.ylabel("ObsGNN: change in log-odds when removed", dx=10.5)
    # labelled concepts: label anchor in data coordinates (x, y) and alignment; a thin leader joins label and point
    lab = {"Temperature": (0.16, 0.43, "r"), "Heart rate": (0.16, 0.27, "r"), "WBC": (0.16, 0.168, "r"),
           "Blood urea nitrogen": (6.0, 0.0058, "r"), "GCS motor": (10.5, 0.0021, "r")}
    names = {"Blood urea nitrogen": "Blood urea\nnitrogen"}
    for _, r in j.iterrows():
        if r["concept"] not in lab:
            f.marker(b.X(r["share"] * 100), b.Y(r["mean_abs_dlogit"]), "circle", MUTED, 3.6, shapes=b.s, ring=0.5)
    for _, r in j.iterrows():
        if r["concept"] in lab:
            px, py = b.X(r["share"] * 100), b.Y(r["mean_abs_dlogit"])
            lx, ly, ha = lab[r["concept"]]
            tx, ty = b.X(lx), b.Y(ly)
            if ly > 0.05:                                   # label to the left of the point
                f.line(tx + 0.8, ty, px, py, MUTED, 0.4, shapes=b.s)
            else:                                           # label below the point
                nl = names.get(r["concept"], "").count("\n") + 1
                f.line(px, py, px, ty - 1.5 * nl - 0.3, MUTED, 0.4, shapes=b.s)
            f.marker(px, py, "circle", INK, 4.2, shapes=b.s)
            f.text(tx, ty, names.get(r["concept"], LABEL.get(r["concept"], r["concept"])), size=6.5, ha=ha, va="m",
                   shapes=b.s)
    b.text(10.5, 0.00058, f"Spearman \u03c1 = {rho:.2f}", size=6.5, color=INK2, ha="r", va="m")
    b.title("B", "ObsGNN and LightGBM-plus at 24 hours", dx=10.5, dy=6.2)
    return f


# ------------------------------------------------------------------------------------------------ Figure 6
def fig6():
    d = pd.read_csv(T / "secondary/parity.csv").set_index(["protocol", "landmark"])
    f = Fig(88, 56)
    a = Axes(f, 16.0, 4.0, 69.0, 38.0, ylim=(-0.02, 0.05), n=6)
    a.grid_y([-0.02, -0.01, 0.01, 0.02, 0.03, 0.04, 0.05])
    a.spines()
    a.yticks([-0.02, 0.0, 0.02, 0.04])
    a.hline(0, INK2, 0.6)
    lm_axis(a)
    a.ylabel("Difference in AUROC\n(ObsGNN minus LightGBM-summary)", dx=11.0)
    for j, (k, col, hollow) in enumerate([("information parity", GREY, True), ("asymmetric comparison", VIOLET, False)]):
        g = d.loc[k].loc[LM]
        a.series(IDX + dodge(1 - j, 2, 0.16), g["diff"].values, col, "circle", g["lo"].values, g["hi"].values,
                 hollow=hollow)
    f.legend(a.X(1.55), a.Y(0.0455), [("Unequal input windows", dict(color=VIOLET, marker="circle")),
                                      ("Same input window", dict(color=GREY, marker="circle", hollow=True))],
             dy=3.5, shapes=a.s)
    return f


FIGS = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    which = [int(a) for a in sys.argv[1:]] or sorted(FIGS)
    for n in which:
        FIGS[n]().save(OUT / f"Figure{n}.pptx")
        print("wrote", OUT / f"Figure{n}.pptx")


if __name__ == "__main__":
    main()
