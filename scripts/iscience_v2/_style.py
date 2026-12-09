"""Shared Cell Press / iScience figure style for the Phase 4 (iscience_v2) figures.

- Arial (loaded from the Windows font folder when running under WSL; falls back to Liberation Sans / DejaVu Sans)
- Okabe-Ito colour-blind-safe palette; one colour + one marker per model family and per cohort, used in every figure
- Upper-case bold panel letters (A, B, C ...), 7-pt body text, 174-mm full-width figures
- save(): vector PDF (TrueType fonts embedded), SVG (live text, for the editable PPTX), 600-dpi PNG and LZW TIFF
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
import os  # noqa: E402
PREVIEW = os.environ.get("PREVIEW", "0") == "1"
T = ROOT / "results/tables"
TV2 = ROOT / "results/tables/iscience_v2"
DER = TV2 / "derived"
FIG = ROOT / "figures/iscience_v2"
for d in (TV2, DER, FIG):
    d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ fonts
for f in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
    p = Path("/mnt/c/Windows/Fonts") / f
    if p.exists():
        font_manager.fontManager.addfont(str(p))

MM = 1 / 25.4
FULL_W = 174 * MM       # Cell Press full width
ONEHALF_W = 114 * MM
SINGLE_W = 85 * MM

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.3,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.1,
    "lines.markersize": 3.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "figure.dpi": 150,
    "axes.titlelocation": "left",
    "axes.titleweight": "bold",
    "mathtext.default": "regular",
})

# ------------------------------------------------------------------ Okabe-Ito palette
OI = {
    "black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#7A7A7A",
}
INK = "#222222"
INK2 = "#555555"
MUTED = "#9A9A9A"
LIGHT = "#E9E9E9"

# model families: key -> (label, colour, marker)
MODELS = {
    "lgbm_plus": ("LightGBM-plus", OI["vermillion"], "s"),
    "gnn": ("ObsGNN", OI["blue"], "o"),
    "grud": ("GRU-D", OI["grey"], "^"),
    "strats": ("STraTS", OI["purple"], "D"),
    "lgbm_summary": ("LightGBM-summary", OI["orange"], "v"),
    "lstm": ("LSTM", "#B0B0B0", "x"),
    "gnn_state": ("State-node GNN", OI["skyblue"], "p"),
    "sofa": ("SOFA", OI["black"], "o"),
}
FAMILIES = ["lgbm_plus", "gnn", "grud", "strats"]

# cohorts: key -> (label, colour, marker)
COHORTS = {
    "mimic": ("MIMIC-IV", OI["black"], "o"),
    "eicu": ("eICU-CRD (159 hospitals)", OI["skyblue"], "s"),
    "nwicu": ("NWICU", OI["orange"], "D"),
    "sicdb": ("SICdb (Europe)", OI["green"], "^"),
}
SCORE_C = OI["black"]

LM = [3, 6, 12, 24, 48, 96]
XLAB = "Hours after sepsis onset"

# concept groups for the 89-concept transport schema (display order)
CONCEPT_GROUPS = {
    "Glasgow Coma Scale": ["GCS eye", "GCS motor", "GCS verbal"],
    "Arterial blood gas": ["pH arterial", "PaO2", "PaCO2", "Base excess", "SaO2", "Carboxyhemoglobin",
                           "Methemoglobin", "Total CO2"],
    "Oxygen & ventilation": ["FiO2", "PEEP", "Peak inspiratory pressure", "Tidal volume", "O2 flow"],
    "Vital signs & CVP": ["Heart rate", "Systolic BP", "Diastolic BP", "Mean arterial pressure", "Respiratory rate",
                          "SpO2", "Temperature", "Central venous pressure"],
    "Coagulation": ["INR", "PT", "PTT", "Fibrinogen"],
    "Haematology": ["Hematocrit", "Hemoglobin", "Platelets", "WBC", "RBC", "RDW", "MCH", "MCHC", "MCV",
                    "Neutrophils %", "Lymphocytes %", "Monocytes %", "Eosinophils %", "Basophils %", "Bands %"],
}
GROUP_ORDER = list(CONCEPT_GROUPS) + ["Chemistry & other"]
GROUP_COLORS = {"Glasgow Coma Scale": OI["vermillion"], "Arterial blood gas": OI["blue"],
                "Oxygen & ventilation": OI["skyblue"], "Vital signs & CVP": OI["green"], "Coagulation": OI["purple"],
                "Haematology": OI["orange"], "Chemistry & other": OI["grey"]}


def concept_group(c):
    for g, cs in CONCEPT_GROUPS.items():
        if c in cs:
            return g
    return "Chemistry & other"


def lm_axis(ax, label=True, ticks=True):
    ax.set_xticks(range(len(LM)))
    ax.set_xticklabels([str(h) for h in LM] if ticks else [])
    ax.set_xlim(-0.45, len(LM) - 0.55)
    if label:
        ax.set_xlabel(XLAB)


def dodge(k, n, step=0.12):
    return (k - (n - 1) / 2) * step


def panel(ax, letter, title=None, x=-0.16, y=1.04, size=9, title_pad=0.0):
    """Cell Press style: upper-case bold panel letter at the top-left of the axes, short title to its right.
    title is placed with an offset in points so that it never collides with the letter."""
    from matplotlib.transforms import offset_copy
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=size, fontweight="bold", va="baseline", ha="left",
            color=INK)
    if title:
        tr = offset_copy(ax.transAxes, fig=ax.figure, x=size * 0.95 + title_pad, y=0, units="points")
        ax.text(x, y, title, transform=tr, fontsize=7.2, fontweight="bold", va="baseline", ha="left", color=INK)


def fig_letter(fig, x, y, letter, title=None, size=9):
    """Panel letter placed in figure coordinates (for schematic panels)."""
    fig.text(x, y, letter, fontsize=size, fontweight="bold", va="top", ha="left", color=INK)
    if title:
        fig.text(x + 0.018, y - 0.002, title, fontsize=7.2, fontweight="bold", va="top", ha="left", color=INK)


def model_handles(keys, lw=1.1, ms=3.6, ls="-"):
    from matplotlib.lines import Line2D
    return [Line2D([], [], color=MODELS[k][1], marker=MODELS[k][2], lw=lw, ms=ms, ls=ls, label=MODELS[k][0])
            for k in keys]


def ax_mm(fig, left, top, width, height, **kw):
    """Add axes positioned in millimetres from the top-left corner of the figure."""
    W, H = fig.get_size_inches() / MM
    return fig.add_axes([left / W, 1 - (top + height) / H, width / W, height / H], **kw)


def text_mm(fig, x, y, s, **kw):
    W, H = fig.get_size_inches() / MM
    kw.setdefault("va", "baseline")
    return fig.text(x / W, 1 - y / H, s, **kw)


def letter_mm(fig, x, y, letter, title=None):
    text_mm(fig, x, y, letter, fontsize=9, fontweight="bold")
    if title:
        text_mm(fig, x + 4.2, y, title, fontsize=7.2, fontweight="bold")


def save(fig, name, out=FIG, preview_only=False):
    out.mkdir(parents=True, exist_ok=True)
    base = out / name
    (out / "_preview").mkdir(exist_ok=True)
    fig.savefig(out / "_preview" / f"{name}.png", dpi=200)
    if preview_only or PREVIEW:
        plt.close(fig)
        return
    fig.savefig(f"{base}.pdf")
    fig.savefig(f"{base}.svg")
    fig.savefig(f"{base}.png", dpi=600)
    im = Image.open(f"{base}.png")
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        im = bg
    im.save(f"{base}.tiff", compression="tiff_lzw", dpi=(600, 600))
    im.close()
    plt.close(fig)
    print(f"saved {base}.{{pdf,svg,png,tiff}}")


def fmt_ci(v, lo, hi, d=3):
    return f"{v:.{d}f} ({lo:.{d}f}–{hi:.{d}f})"


def fmt_p(p):
    if p is None or p != p:
        return ""
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"
