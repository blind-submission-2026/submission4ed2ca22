"""Step 06: build the processed MIMIC-IV dataset shared by every model.

Outputs (data/processed/mimic/):
  patients.parquet   one row per patient: split, label, timings (hours relative to onset t0), demographics,
                     landmark eligibility elig_L / labels y7d_L for L in LANDMARKS
  events.parquet     stay_id, cid (concept index), t_h (hours from t0), value (canonical units), z (standardized)
  concepts.csv       cid, concept, n_patients_train, median, robust_sd, lo, hi, items
  item_map.csv       src, itemid, label, concept (audit of the item -> concept mapping)
Design:
  - t0 = sofa_time (mimiciv_derived.sepsis3); input window for every model = [t0 - 24 h, L]
  - landmark L eligibility: alive and still in the ICU at t0 + L
  - patient-level 70/10/20 split stratified by outcome (one stay per patient by construction)
  - outlier bounds (0.1 / 99.9 percentiles) and standardization (median, IQR/1.349) from training patients only
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hgnn.concepts import UNIT_FIX, concept_for  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/mimic"
LANDMARKS = [3, 6, 12, 24, 48, 96]
WINDOW_START_H = -24.0
MIN_PATIENT_FRAC = 0.01
SEED = 42


def hours(a, b):
    return (a - b).dt.total_seconds() / 3600.0


def build_patients():
    c = pd.read_parquet(ROOT / "data/interim/mimic_cohort.parquet")
    p = pd.DataFrame({"stay_id": c["stay_id"].astype(int), "subject_id": c["subject_id"].astype(int),
                      "y": c["hospital_expire_flag"].astype(int), "age": c["age"].astype(float),
                      "male": (c["gender"] == "M").astype(int)})
    t0 = c["sofa_time"]
    p["t0_from_intime_h"] = hours(t0, c["intime"]).values
    p["icu_out_h"] = hours(c["outtime"], t0).values
    death = c["deathtime"].where(c["deathtime"].notna(),
                                 c["dischtime"].where(c["hospital_expire_flag"] == 1))
    p["death_h"] = hours(death, t0).values
    p["disch_h"] = hours(c["dischtime"], t0).values
    realtime = c[["sofa_time", "antibiotic_time", "culture_time"]].max(axis=1)
    p["realtime_onset_h"] = hours(realtime, t0).values
    for L in LANDMARKS:
        alive = p["death_h"].isna() | (p["death_h"] > L)
        p[f"elig_{L}"] = (alive & (p["icu_out_h"] > L)).astype(int)
        p[f"y7d_{L}"] = (p["death_h"].notna() & (p["death_h"] <= L + 168)).astype(int)
    tr, te = train_test_split(p["subject_id"], test_size=0.2, stratify=p["y"], random_state=SEED)
    tr, va = train_test_split(tr, test_size=0.125, stratify=p.set_index("subject_id").loc[tr, "y"],
                              random_state=SEED)
    split = pd.Series("train", index=p["subject_id"])
    split[va.values] = "val"
    split[te.values] = "test"
    p["split"] = split.loc[p["subject_id"]].values
    return p


def build_item_map(train_stays):
    di = pd.read_parquet(ROOT / "data/raw/mimic_d_items.parquet")
    dl = pd.read_parquet(ROOT / "data/raw/mimic_d_labitems.parquet")
    items = pd.concat([
        pd.DataFrame({"src": "chart", "itemid": di["itemid"], "label": di["label"], "category": di["category"],
                      "fluid": None}),
        pd.DataFrame({"src": "lab", "itemid": dl["itemid"], "label": dl["label"], "category": dl["category"],
                      "fluid": dl["fluid"]}),
    ])
    items["concept"] = [concept_for(lb, s, cat, fl) for lb, s, cat, fl in
                        zip(items["label"], items["src"], items["category"], items["fluid"])]
    con = duckdb.connect()
    con.register("tr", pd.DataFrame({"stay_id": train_stays}))
    stats = con.execute(f"""
        SELECT src, itemid, COUNT(*) n_obs, COUNT(DISTINCT e.stay_id) n_pat
        FROM '{ROOT}/data/raw/mimic_events/*.parquet' e JOIN tr USING (stay_id)
        GROUP BY 1, 2""").df()
    items = items.merge(stats, on=["src", "itemid"], how="inner")
    return items


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = build_patients()
    train_stays = p.loc[p["split"] == "train", "stay_id"].tolist()
    items = build_item_map(train_stays)
    items.to_csv(OUT / "item_map_all.csv", index=False)

    # concept-level patient counts in training data decide which concepts are kept
    con = duckdb.connect()
    im = items[items["concept"].notna()][["src", "itemid", "label", "concept"]]
    con.register("im", im)
    con.register("tr", pd.DataFrame({"stay_id": train_stays}))
    cstats = con.execute(f"""
        SELECT im.concept, COUNT(DISTINCT e.stay_id) n_pat
        FROM '{ROOT}/data/raw/mimic_events/*.parquet' e JOIN im USING (src, itemid) JOIN tr USING (stay_id)
        GROUP BY 1""").df()
    keep = set(cstats.loc[cstats["n_pat"] >= MIN_PATIENT_FRAC * len(train_stays), "concept"])
    im = im[im["concept"].isin(keep)]
    im.to_csv(OUT / "item_map.csv", index=False)

    # events restricted to kept items, all windows relative to t0
    con.register("im", im)
    con.register("pt", p[["stay_id", "t0_from_intime_h"]])
    ev = con.execute(f"""
        SELECT e.stay_id, im.concept, lower(im.label) AS lab, e.t_min / 60.0 - pt.t0_from_intime_h AS t_h, e.value
        FROM '{ROOT}/data/raw/mimic_events/*.parquet' e JOIN im USING (src, itemid) JOIN pt USING (stay_id)
        WHERE e.t_min / 60.0 - pt.t0_from_intime_h BETWEEN {WINDOW_START_H} AND {max(LANDMARKS)}""").df()
    for lab, fn in UNIT_FIX.items():
        m = ev["lab"] == lab
        ev.loc[m, "value"] = fn(ev.loc[m, "value"])
    ev = ev.drop(columns="lab")

    is_train = ev["stay_id"].isin(set(train_stays))
    g = ev[is_train].groupby("concept")["value"]
    q = pd.DataFrame({"lo": g.quantile(0.001), "hi": g.quantile(0.999), "median": g.median(),
                      "q25": g.quantile(0.25), "q75": g.quantile(0.75)})
    q["robust_sd"] = (q["q75"] - q["q25"]) / 1.349
    sd_fallback = g.std()
    q["robust_sd"] = q["robust_sd"].where(q["robust_sd"] > 1e-6, sd_fallback).clip(lower=1e-6)
    ev = ev.merge(q[["lo", "hi", "median", "robust_sd"]], left_on="concept", right_index=True)
    ev = ev[(ev["value"] >= ev["lo"]) & (ev["value"] <= ev["hi"])]
    ev["z"] = ((ev["value"] - ev["median"]) / ev["robust_sd"]).clip(-10, 10)

    concepts = sorted(keep)
    cid = {c: i for i, c in enumerate(concepts)}
    ev["cid"] = ev["concept"].map(cid).astype("int16")
    ev = ev[["stay_id", "cid", "t_h", "value", "z"]].astype({"t_h": "float32", "value": "float32",
                                                              "z": "float32"})
    ev = ev.sort_values(["stay_id", "t_h", "cid"]).reset_index(drop=True)
    ev.to_parquet(OUT / "events.parquet", index=False)

    npat = ev[ev["stay_id"].isin(set(train_stays))].groupby("cid")["stay_id"].nunique()
    cdf = pd.DataFrame({"cid": range(len(concepts)), "concept": concepts})
    cdf = cdf.join(q, on="concept")
    cdf["n_patients_train"] = cdf["cid"].map(npat).fillna(0).astype(int)
    cdf["items"] = cdf["concept"].map(im.groupby("concept")["label"].apply(lambda s: " | ".join(sorted(set(s)))))
    cdf.to_csv(OUT / "concepts.csv", index=False)
    p.to_parquet(OUT / "patients.parquet", index=False)

    print("patients", len(p), p["split"].value_counts().to_dict())
    print("concepts", len(concepts), "events", len(ev))
    for L in LANDMARKS:
        e = p[p[f"elig_{L}"] == 1]
        print(f"L={L:>2}h eligible {len(e)} deaths {e['y'].sum()} ({e['y'].mean():.3f})")


if __name__ == "__main__":
    main()
