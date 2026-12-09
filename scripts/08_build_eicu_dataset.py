"""Step 08: processed eICU-CRD dataset in the MIMIC-IV concept space.

  - concepts / cid numbering copied from MIMIC-IV; eICU labels mapped by hgnn.eicu_map with unit conversion
  - outlier bounds and standardization use MIMIC-IV training statistics only (no target-domain information)
  - landmark eligibility as in MIMIC-IV (alive and in the ICU at t0 + L)
  - hospital-level split for target-domain adaptation: ADAPT_FRAC of hospitals are adaptation hospitals
    (patients split 80/20 into train/val); all other hospitals are held out (split = 'test')
Outputs (data/processed/eicu/): patients.parquet, events.parquet, concepts.csv, concept_bert.pt,
  alignment_audit.csv (per-label mapping decision + converted distribution vs MIMIC)
"""
import shutil
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hgnn.eicu_map import MAP  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MIMIC = ROOT / "data/processed/mimic"
OUT = ROOT / "data/processed/eicu"
LANDMARKS = [3, 6, 12, 24, 48, 96]
ADAPT_FRAC = 0.2
SEED = 42


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    concepts = pd.read_csv(MIMIC / "concepts.csv")
    shutil.copy(MIMIC / "concepts.csv", OUT / "concepts.csv")
    if (MIMIC / "concept_bert.pt").exists():
        shutil.copy(MIMIC / "concept_bert.pt", OUT / "concept_bert.pt")
    cmap = concepts.set_index("concept")

    c = pd.read_parquet(ROOT / "data/interim/eicu_cohort.parquet")
    t0 = c["sofa_time_min"] / 60.0
    p = pd.DataFrame({"stay_id": c["stay_id"].astype(int), "subject_id": c["uniquepid"],
                      "hospitalid": c["hospitalid"].astype(int), "y": c["death"].astype(int),
                      "age": c["age_num"].astype(float), "male": (c["gender"] == "Male").astype(int),
                      "si_mode": c["si_mode"], "t0_from_intime_h": t0.values})
    p["icu_out_h"] = (c["unitdischargeoffset"] / 60.0 - t0).values
    p["death_h"] = np.where(c["death"] == 1, c["hospitaldischargeoffset"] / 60.0 - t0, np.nan)
    p["disch_h"] = (c["hospitaldischargeoffset"] / 60.0 - t0).values
    for L in LANDMARKS:
        alive = p["death_h"].isna() | (p["death_h"] > L)
        p[f"elig_{L}"] = (alive & (p["icu_out_h"] > L)).astype(int)
        p[f"y7d_{L}"] = (p["death_h"].notna() & (p["death_h"] <= L + 168)).astype(int)
    rng = np.random.default_rng(SEED)
    hosp = np.array(sorted(p["hospitalid"].unique()))
    adapt = set(rng.choice(hosp, int(round(ADAPT_FRAC * len(hosp))), replace=False))
    p["hosp_group"] = np.where(p["hospitalid"].isin(adapt), "adapt", "heldout")
    u = rng.random(len(p))
    p["split"] = np.where(p["hosp_group"] == "heldout", "test", np.where(u < 0.8, "train", "val"))

    ev = duckdb.sql(f"SELECT * FROM '{ROOT}/data/raw/eicu_events/*.parquet'").df()
    ev = ev.merge(p[["stay_id", "t0_from_intime_h"]], on="stay_id")
    ev["t_h"] = ev["t_min"] / 60.0 - ev["t0_from_intime_h"]
    ev = ev[(ev["t_h"] >= -24) & (ev["t_h"] <= 96)]

    audit, parts = [], []
    mimic_ev = pd.read_parquet(MIMIC / "events.parquet", columns=["cid", "value"])
    mimic_q = mimic_ev.groupby("cid")["value"].quantile([0.25, 0.5, 0.75]).unstack()
    for (src, label), g in ev.groupby(["src", "label"]):
        entry = MAP.get((src, label))
        rec = {"src": src, "eicu_label": label, "n_obs": len(g), "n_patients": g["stay_id"].nunique()}
        if entry is None:
            audit.append({**rec, "decision": "unmapped"})
            continue
        concept, fn = entry
        if concept not in cmap.index:
            audit.append({**rec, "concept": concept, "decision": "concept_not_in_mimic_schema"})
            continue
        v = g["value"].values.astype(float)
        if fn is not None:
            v = fn(v)
        cid = int(cmap.loc[concept, "cid"])
        lo, hi = cmap.loc[concept, "lo"], cmap.loc[concept, "hi"]
        ok = ~np.isnan(v) & (v >= lo) & (v <= hi)
        z = np.clip((v - cmap.loc[concept, "median"]) / cmap.loc[concept, "robust_sd"], -10, 10)
        parts.append(pd.DataFrame({"stay_id": g["stay_id"].values[ok], "cid": cid, "t_h": g["t_h"].values[ok],
                                   "value": v[ok], "z": z[ok]}))
        q = np.nanpercentile(v[ok], [25, 50, 75]) if ok.any() else [np.nan] * 3
        mq = mimic_q.loc[cid]
        audit.append({**rec, "concept": concept, "decision": "mapped", "converted": fn is not None,
                      "frac_out_of_mimic_range": 1 - ok.mean(),
                      "eicu_q25": q[0], "eicu_median": q[1], "eicu_q75": q[2],
                      "mimic_q25": mq[0.25], "mimic_median": mq[0.5], "mimic_q75": mq[0.75],
                      "median_shift_in_mimic_iqr": (q[1] - mq[0.5]) / max(mq[0.75] - mq[0.25], 1e-6)})
    out = pd.concat(parts).astype({"cid": "int16", "t_h": "float32", "value": "float32", "z": "float32"})
    out = out.sort_values(["stay_id", "t_h", "cid"]).reset_index(drop=True)
    out.to_parquet(OUT / "events.parquet", index=False)
    p.to_parquet(OUT / "patients.parquet", index=False)
    a = pd.DataFrame(audit).sort_values("n_patients", ascending=False)
    a.to_csv(OUT / "alignment_audit.csv", index=False)
    npat = out.groupby("cid")["stay_id"].nunique()
    tc = concepts.set_index("cid").loc[npat[npat >= 0.01 * len(p)].index, ["concept"]].reset_index()
    tc["eicu_n_patients"] = tc["cid"].map(npat).values
    tc.to_csv(ROOT / "data/processed/transport_concepts.csv", index=False)
    print("transport concepts (>=1% of eICU patients):", len(tc))
    print(a["decision"].value_counts().to_dict())
    print("mapped concepts:", out["cid"].nunique(), "events:", len(out))
    print(p["hosp_group"].value_counts().to_dict(), p.groupby("hosp_group")["hospitalid"].nunique().to_dict())
    for L in LANDMARKS:
        e = p[p[f"elig_{L}"] == 1]
        print(f"L={L}h eligible {len(e)} deaths {e['y'].sum()} ({e['y'].mean():.3f})")


if __name__ == "__main__":
    main()
