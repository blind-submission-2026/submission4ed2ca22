"""Figure: transport to eICU-CRD hospitals held out from all adaptation.

A  Internal MIMIC-IV AUROC (open markers, dashed) vs zero-shot pooled AUROC in held-out hospitals (filled).
B  Hospital-level random-effects pooled AUROC at a chosen landmark by adaptation strategy: thick bar = 95% CI,
   thin bar = 95% prediction interval for a new hospital.
Inputs: results/tables/transport/{pooled,meta}.csv (or meta_reml.csv with --meta meta_reml.csv)
  python scripts/fig_transport.py [--meta meta_reml.csv --out figures/jamia/fig_transport --jamia]
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.plotstyle import INK2, MODELS, landmark_axis, save, setup  # noqa: E402

KEYS = {"gnn": "gnn", "lgbm_plus": "lgbm_plus", "grud": "grud", "strats": "strats"}
STRATS = [("zero_shot", "Zero-shot"), ("fine_tuned", "Fine-tuned"), ("scratch", "De novo")]


def model_key(name):
    return next(k for k in KEYS if name.startswith(k))


def main(landmark=24, meta_file="meta.csv", out="figures/fig_transport", jamia=False):
    setup()
    strats = [(s, "Trained on target" if (jamia and s == "scratch") else lab) for s, lab in STRATS]
    t = ROOT / "results/tables/transport"
    pooled, meta = pd.read_csv(t / "pooled.csv"), pd.read_csv(t / meta_file)
    pooled["key"], meta["key"] = pooled["model"].map(model_key), meta["model"].map(model_key)
    order = [k for k in MODELS if k in set(pooled["key"])]
    fig, (a, b, cax) = plt.subplots(1, 3, figsize=(11.2, 3.8), gridspec_kw={"width_ratios": [1.15, 1, 0.95]})
    off = np.linspace(0.95, 1.05, len(order))
    for k, m in enumerate(order):
        c, mk, lab = MODELS[m]
        g = pooled[pooled["key"] == m]
        i = g[g["strategy"] == "internal_mimic"].sort_values("landmark")
        z = g[g["strategy"] == "zero_shot"].sort_values("landmark")
        a.plot(i["landmark"] * off[k], i["auroc"], color=c, ls="--", lw=1.2, marker=mk, mfc="white", mec=c)
        a.errorbar(z["landmark"] * off[k], z["auroc"], yerr=[z["auroc"] - z["auroc_lo"], z["auroc_hi"] - z["auroc"]],
                   fmt="none", ecolor=c, elinewidth=1)
        a.plot(z["landmark"] * off[k], z["auroc"], color=c, marker=mk, mec="white", mew=0.8, label=lab)
    landmark_axis(a)
    a.set_ylabel("AUROC")
    a.set_title("A  MIMIC-IV internal (open) vs eICU-CRD zero-shot" if jamia else "A  MIMIC internal (open) vs eICU zero-shot", loc="left", fontweight="bold", fontsize=9)
    a.legend(fontsize=7.5, loc="lower left")

    y = 0
    yt, yl = [], []
    for s, slab in strats:
        for m in order:
            r = meta[(meta["key"] == m) & (meta["strategy"] == s) & (meta["landmark"] == landmark)]
            if r.empty:
                continue
            r = r.iloc[0]
            c, mk, lab = MODELS[m]
            b.plot([r["pi_lo"], r["pi_hi"]], [y, y], color=c, lw=1)
            b.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=c, lw=4, solid_capstyle="round")
            b.plot(r["pooled"], y, marker=mk, color=c, mec="white", mew=0.8, ms=7)
            yt.append(y), yl.append(f"{slab} · {lab}")
            y -= 1
        y -= 0.6
    b.set_yticks(yt)
    b.set_yticklabels(yl, fontsize=7.5)
    b.grid(axis="y", visible=False)
    b.set_xlabel(f"Pooled hospital AUROC at {landmark} h")
    b.set_title(f"B  Held-out hospitals, {landmark} h", loc="left", fontweight="bold", fontsize=9)
    b.annotate("thick: 95% CI; thin: 95% prediction interval", xy=(0.0, -0.2), xycoords="axes fraction",
               fontsize=7, color=INK2)
    nf = t.parent / "nwicu/metrics.csv"
    if nf.exists():
        nw = pd.read_csv(nf)
        for k, m in enumerate(order):
            g = nw[nw["model"] == m].sort_values("landmark")
            if g.empty:
                continue
            c, mk, lab = MODELS[m]
            cax.errorbar(g["landmark"] * off[k], g["auroc"], yerr=[g["auroc"] - g["auroc_lo"], g["auroc_hi"] - g["auroc"]],
                         fmt="none", ecolor=c, elinewidth=1)
            cax.plot(g["landmark"] * off[k], g["auroc"], color=c, marker=mk, mec="white", mew=0.8, label=lab)
        landmark_axis(cax)
        cax.set_ylabel("AUROC")
        cax.set_title("C  NWICU, zero-shot" if jamia else "C  NWICU, zero-shot (third system)", loc="left", fontweight="bold", fontsize=9)
    else:
        cax.axis("off")
    fig.tight_layout()
    (ROOT / out).parent.mkdir(parents=True, exist_ok=True)
    save(fig, ROOT / out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="meta.csv")
    ap.add_argument("--out", default="figures/fig_transport")
    ap.add_argument("--jamia", action="store_true", help="JAMIA labels (no 'third system', 'Trained on target')")
    a_ = ap.parse_args()
    main(meta_file=a_.meta, out=a_.out, jamia=a_.jamia)
