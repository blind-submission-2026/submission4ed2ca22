"""Calibration curves and decision curves for the landmark LightGBM model in the three settings.

Settings: MIMIC-IV test (internal model), eICU-CRD held-out hospitals and NWICU (transport-schema model, zero-shot).
Seed runs are averaged on the logit scale.
  python scripts/eval_dca.py --internal "lgbm_plus_s?" --transport "tr_lgbm_plus_s?" --nwicu "nw_lgbm_plus_s?"
Outputs: results/tables/dca.csv, results/tables/calibration_bins.csv, figures/fig_final_model.*
"""
import argparse
import glob
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.plotstyle import INK2, SLOTS, save, setup  # noqa: E402

THRESHOLDS = np.round(np.arange(0.02, 0.61, 0.01), 2)


def ensemble(pattern, split):
    files = sorted(glob.glob(str(ROOT / "results/runs" / pattern / f"pred_{split}.parquet")))
    dfs = [pd.read_parquet(f) for f in files]
    base = dfs[0][["stay_id", "landmark", "y"]].copy()
    lg = 0
    for d in dfs:
        lg = lg + logit(base[["stay_id", "landmark"]].merge(d, on=["stay_id", "landmark"])["prob"]
                        .clip(1e-6, 1 - 1e-6).values)
    base["prob"] = expit(lg / len(dfs))
    return base


def net_benefit(y, p, t):
    n = len(y)
    pred = p >= t
    tp = np.sum(pred & (y == 1)) / n
    fp = np.sum(pred & (y == 0)) / n
    return tp - fp * t / (1 - t)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--internal", default="lgbm_plus_s?")
    a.add_argument("--transport", default="tr_lgbm_plus_s?")
    a.add_argument("--nwicu", default="nw_lgbm_plus_s?")
    a.add_argument("--landmarks", nargs="+", type=int, default=[3, 24])
    args = a.parse_args()
    eicu_pts = pd.read_parquet(ROOT / "data/processed/eicu/patients.parquet")[["stay_id", "split"]]
    ext = ensemble(args.transport, "ext").merge(eicu_pts, on="stay_id")
    settings = {
        "MIMIC-IV test": ensemble(args.internal, "test"),
        "eICU-CRD held-out hospitals": ext[ext["split"] == "test"].drop(columns="split"),
        "NWICU": ensemble(args.nwicu, "ext"),
    }
    colors = dict(zip(settings, SLOTS[:3]))
    markers = dict(zip(settings, ["o", "s", "D"]))
    dca, cal = [], []
    for name, d in settings.items():
        for L in args.landmarks:
            g = d[d["landmark"] == L]
            y, p = g["y"].values, g["prob"].values
            prev = y.mean()
            for t in THRESHOLDS:
                dca.append({"setting": name, "landmark": L, "threshold": t, "model": net_benefit(y, p, t),
                            "treat_all": prev - (1 - prev) * t / (1 - t)})
            q = pd.qcut(p, 10, labels=False, duplicates="drop")
            for b in np.unique(q):
                m = q == b
                cal.append({"setting": name, "landmark": L, "bin": int(b), "pred": p[m].mean(), "obs": y[m].mean(),
                            "n": int(m.sum())})
    dca, cal = pd.DataFrame(dca), pd.DataFrame(cal)
    dca.to_csv(ROOT / "results/tables/dca.csv", index=False)
    cal.to_csv(ROOT / "results/tables/calibration_bins.csv", index=False)

    setup()
    nL = len(args.landmarks)
    fig, axes = plt.subplots(2, nL, figsize=(3.6 * nL, 6.6))
    axes = np.atleast_2d(axes).reshape(2, nL)
    for j, L in enumerate(args.landmarks):
        ax = axes[0, j]
        ax.plot([0, 0.8], [0, 0.8], color=INK2, lw=1, ls=":")
        for name in settings:
            c = cal[(cal["setting"] == name) & (cal["landmark"] == L)]
            ax.plot(c["pred"], c["obs"], color=colors[name], marker=markers[name], mec="white", ms=6, label=name)
        ax.set_xlim(0, 0.8)
        ax.set_ylim(0, 0.8)
        ax.set_xlabel("Predicted risk")
        ax.set_ylabel("Observed mortality")
        ax.set_title(f"{'AB'[j]}  Calibration, {L} h", loc="left", fontweight="bold", fontsize=9)
        ax = axes[1, j]
        ax.axhline(0, color=INK2, lw=1, label="Treat none")
        for name in settings:
            g = dca[(dca["setting"] == name) & (dca["landmark"] == L)]
            ax.plot(g["threshold"], g["model"], color=colors[name], lw=2, label=f"Model, {name}")
            ax.plot(g["threshold"], g["treat_all"], color=colors[name], lw=1, ls="--")
        ax.set_ylim(-0.02, max(0.2, dca["model"].max() * 1.1))
        ax.set_xlabel("Threshold probability")
        ax.set_ylabel("Net benefit")
        ax.set_title(f"{'CD'[j]}  Decision curve, {L} h", loc="left", fontweight="bold", fontsize=9)
    axes[0, 0].legend(fontsize=7.5, loc="upper left")
    axes[1, 0].annotate("dashed: treat all", xy=(0.55, 0.92), xycoords="axes fraction", fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, ROOT / "figures/fig_final_model")
    s = dca[dca["threshold"].isin([0.1, 0.2, 0.3])]
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
