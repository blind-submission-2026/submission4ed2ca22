"""Compute paired inter-model comparisons before (89_direct) and after (73/83_retrained) symmetric retraining,
plus 83_retrained vs native SAPS 3 on SICdb.
Output: results/tables/symmetric_retrain/model_ranking_after_retrain.csv
"""
from concurrent.futures import ProcessPoolExecutor
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.metrics import paired_bootstrap_diff  # noqa: E402

KEY = ["stay_id", "landmark"]
RUNS = ROOT / "results/runs"
OUT = ROOT / "results/tables/symmetric_retrain"

SPECS = {
    "lgbm_plus": ("nw_lgbm72_s{s}", "tr73_lgbm72_s{s}", "tr83_lgbm72_s{s}"),
    "gnn": ("nw_s1_s{s}", "tr73_s1_s{s}", "tr83_s1_s{s}"),
    "grud": ("nw_grud_tuned_s{s}", "tr73_grud_s{s}", "tr83_grud_s{s}"),
    "strats": ("nw_strats_tuned_s{s}", "tr73_strats_s{s}", "tr83_strats_s{s}"),
}


def ens(dfs):
    base = dfs[0][KEY + ["y"]].copy()
    for k, d in enumerate(dfs):
        base = base.merge(d[KEY + ["prob"]].rename(columns={"prob": f"p{k}"}), on=KEY)
    cols = [f"p{k}" for k in range(len(dfs))]
    base["prob"] = expit(logit(base[cols].clip(1e-6, 1.0 - 1e-6)).mean(axis=1))
    return base[KEY + ["y", "prob"]]


def _run_pair(task):
    target, schema, a_name, b_name, L, y, pa, pb = task
    pt, lo, hi, pv = paired_bootstrap_diff(y, pa, pb, roc_auc_score, 2000)
    return {
        "target": target, "schema": schema, "a": a_name, "b": b_name, "landmark": int(L),
        "n": int(len(y)), "deaths": int(y.sum()),
        "auroc_a": float(roc_auc_score(y, pa)), "auroc_b": float(roc_auc_score(y, pb)),
        "diff": pt, "lo": lo, "hi": hi, "p": pv,
    }


def main():
    sic_pts = pd.read_parquet(ROOT / "data/processed/sicdb/patients.parquet")[
        ["stay_id", "is_icu_ward", "is_non_surgical", "saps3"]
    ]
    nw89, nw73, sic89, sic83 = {}, {}, {}, {}
    for m, (p_nw89, p_nw73, p_sic83) in SPECS.items():
        nw89[m] = ens([pd.read_parquet(RUNS / p_nw89.format(s=s) / "pred_ext.parquet") for s in range(3)])
        nw73[m] = ens([pd.read_parquet(RUNS / p_nw73.format(s=s) / "pred_ext.parquet") for s in range(3)])
        sic89[m] = ens([pd.read_parquet(ROOT / f"results/tables/sicdb/preds/{m}_s{s}.parquet") for s in range(3)])
        sic83[m] = ens([pd.read_parquet(RUNS / p_sic83.format(s=s) / "pred_ext.parquet") for s in range(3)])

    tasks = []
    # NWICU: lgbm_plus vs each deep model (89_direct and 73_retrained)
    for schema, dmap in [("89_direct", nw89), ("73_retrained", nw73)]:
        for dm in ["gnn", "grud", "strats"]:
            j = dmap["lgbm_plus"].merge(dmap[dm][KEY + ["prob"]], on=KEY, suffixes=("_a", "_b"))
            for L, g in j.groupby("landmark"):
                tasks.append(("NWICU", schema, "lgbm_plus", dm, int(L), g["y"].values, g["prob_a"].values, g["prob_b"].values))

    # SICdb (all, ICU_wards, medical): lgbm_plus vs each deep model (89_direct and 83_retrained)
    for schema, dmap in [("89_direct", sic89), ("83_retrained", sic83)]:
        for dm in ["gnn", "grud", "strats"]:
            j = dmap["lgbm_plus"].merge(dmap[dm][KEY + ["prob"]], on=KEY, suffixes=("_a", "_b")).merge(sic_pts, on="stay_id")
            for tname, filt in [
                ("SICdb_all", np.ones(len(j), dtype=bool)),
                ("SICdb_ICU_wards", j["is_icu_ward"].values == 1),
                ("SICdb_medical", j["is_non_surgical"].values == 1),
            ]:
                sub = j[filt]
                for L, g in sub.groupby("landmark"):
                    tasks.append((tname, schema, "lgbm_plus", dm, int(L), g["y"].values, g["prob_a"].values, g["prob_b"].values))

    # SICdb 83_retrained vs native SAPS 3 at 24/48/96 h
    for m in ["lgbm_plus", "gnn", "grud", "strats"]:
        j = sic83[m].merge(sic_pts, on="stay_id").dropna(subset=["saps3"])
        for tname, filt in [("SICdb_all", np.ones(len(j), dtype=bool)), ("SICdb_ICU_wards", j["is_icu_ward"].values == 1)]:
            sub = j[filt]
            for L in [24, 48, 96]:
                g = sub[sub["landmark"] == L]
                tasks.append((tname, "83_retrained_vs_SAPS3", m, "SAPS3", int(L), g["y"].values, g["prob"].values, g["saps3"].values))

    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
        df = pd.DataFrame(list(ex.map(_run_pair, tasks)))
    df.to_csv(OUT / "model_ranking_after_retrain.csv", index=False)
    print("=== lgbm_plus - deep_model BEFORE (89) vs AFTER (73/83) Symmetric Retraining ===")
    sub = df[df["schema"].isin(["89_direct", "73_retrained", "83_retrained"])]
    print(sub.pivot_table(index=["target", "b", "schema"], columns="landmark", values="diff").round(4).to_string())
    print("\n=== 83_retrained vs Native SAPS 3 (SICdb) ===")
    s3 = df[df["schema"] == "83_retrained_vs_SAPS3"]
    print(s3[["target", "a", "landmark", "auroc_a", "auroc_b", "diff", "lo", "hi", "p"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
