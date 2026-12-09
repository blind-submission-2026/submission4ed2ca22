"""Step 09: quantify observation sparsity per landmark (eligible patients, shared window [t0 - 24 h, L]).

Output: results/tables/sparsity.csv  (database, landmark, statistic, median, q25, q75)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.data import LANDMARKS, load_cohort  # noqa: E402

KEY = ["Heart rate", "Mean arterial pressure", "Lactate", "Creatinine", "Platelets", "Total bilirubin"]


def stats(cohort, db, schema_size, subset_names=None):
    rows = []
    p = cohort.patients
    names = cohort.concepts.set_index("cid")["concept"]
    key_cid = {names[c]: c for c in names.index if names[c] in KEY}
    for L in LANDMARKS:
        idx = np.flatnonzero(p[f"elig_{L}"].values == 1)
        n_obs, n_var, since = [], [], {k: [] for k in key_cid}
        for i in idx:
            cid, t, _ = cohort.events(i)
            m = t <= L
            n_obs.append(m.sum())
            n_var.append(len(np.unique(cid[m])))
            for k, c in key_cid.items():
                tt = t[m & (cid == c)]
                since[k].append(L - tt.max() if len(tt) else np.nan)
        n_obs, n_var = np.array(n_obs), np.array(n_var)
        rec = {"n_obs": n_obs, "n_obs_per_hour": n_obs / (L + 24), "n_variables": n_var,
               "frac_schema_never_measured": 1 - n_var / schema_size}
        rec.update({f"hours_since_last__{k}": np.array(v) for k, v in since.items()})
        for k, v in rec.items():
            rows.append({"database": db, "landmark": L, "n_patients": len(idx), "statistic": k,
                         "median": np.nanmedian(v), "q25": np.nanpercentile(v, 25), "q75": np.nanpercentile(v, 75),
                         "frac_missing": float(np.mean(np.isnan(v)))})
    return rows


def main():
    out = ROOT / "results/tables"
    out.mkdir(parents=True, exist_ok=True)
    mimic = load_cohort(ROOT / "data/processed/mimic")
    rows = stats(mimic, "MIMIC-IV (full schema)", mimic.n_concepts)
    tset = ROOT / "data/processed/transport_concepts.csv"
    if tset.exists():
        names = pd.read_csv(tset)["concept"].tolist()
        m2 = load_cohort(ROOT / "data/processed/mimic", names)
        e2 = load_cohort(ROOT / "data/processed/eicu", names)
        rows += stats(m2, "MIMIC-IV (transport schema)", m2.n_concepts)
        rows += stats(e2, "eICU-CRD (transport schema)", e2.n_concepts)
        if (ROOT / "data/processed/nwicu/patients.parquet").exists():
            n2 = load_cohort(ROOT / "data/processed/nwicu", names)
            rows += stats(n2, "NWICU (transport schema)", n2.n_concepts)
    df = pd.DataFrame(rows)
    df.to_csv(out / "sparsity.csv", index=False)
    pd.set_option("display.width", 200)
    print(df[df["statistic"].isin(["n_obs", "n_variables", "frac_schema_never_measured",
                                   "hours_since_last__Lactate"])].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
