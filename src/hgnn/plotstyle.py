"""Shared figure style for the manuscript (validated categorical palette, fixed model -> slot mapping)."""
import matplotlib as mpl
import matplotlib.pyplot as plt

# validated categorical order (dataviz reference palette, light mode); identity never by colour alone
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

# fixed model -> (colour, marker, label); colour follows the entity, never its rank
MODELS = {
    "gnn": (SLOTS[0], "o", "ObsGNN"),
    "lgbm_plus": (SLOTS[1], "s", "LightGBM-plus"),
    "strats": (SLOTS[2], "D", "STraTS"),
    "grud": (SLOTS[3], "^", "GRU-D"),
    "lstm": (SLOTS[4], "v", "LSTM"),
    "lgbm_summary": (SLOTS[5], "P", "LightGBM-summary"),
    "sofa": (SLOTS[6], "X", "SOFA"),
    "gnn_state": (INK2, "h", "State-node GNN"),
}
LANDMARKS = [3, 6, 12, 24, 48, 96]


def _font():
    """Arial when HGNN_FONT=Arial and the Windows fonts are reachable (same face as the PowerPoint figures)."""
    import os
    from matplotlib import font_manager
    if os.environ.get("HGNN_FONT", "").lower() == "arial":
        files = [f"/mnt/c/Windows/Fonts/{n}.ttf" for n in ("arial", "arialbd", "ariali", "arialbi")]
        if all(os.path.exists(f) for f in files):
            for f in files:
                font_manager.fontManager.addfont(f)
            return "Arial"
    return "DejaVu Sans"


def setup():
    mpl.rcParams.update({
        "font.family": _font(), "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 6,
        "legend.frameon": False, "savefig.dpi": 600, "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def landmark_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(LANDMARKS)
    ax.set_xticklabels([f"{h} h" for h in LANDMARKS])
    ax.minorticks_off()
    ax.set_xlabel("Landmark (hours after sepsis onset)")


def save(fig, path):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(f"{path}.{ext}", bbox_inches="tight")
    fig.savefig(f"{path}.tiff", bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
