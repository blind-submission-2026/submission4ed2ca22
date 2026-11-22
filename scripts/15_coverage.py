"""Step 15: coverage of the 89 transport concepts in MIMIC-IV, eICU-CRD and NWICU (window [t0 - 24 h, L]).

Patients: MIMIC-IV test patients, eICU-CRD held-out hospitals, all NWICU patients, eligible at each landmark.
Outputs: results/tables/coverage_summary.csv (per database and landmark: patients, deaths, observations and concepts
         per patient, concepts never recorded or recorded in <10% of patients)
         results/tables/coverage_concepts.csv (per concept: share of patients with at least one value at 24 h)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.data import LANDMARKS, WINDOW_START_H, load_cohort  # noqa: E402

DBS = {"MIMIC-IV": "mimic", "eICU-CRD": "eicu", "NWICU": "nwicu"}


def main():
    names = pd.read_csv(ROOT / "data/processed/transport_concepts.csv")["concept"].tolist()
    rows, cov = [], {}
    for label, d in DBS.items():
        c = load_cohort(ROOT / "data/processed" / d, names)
        p = c.patients
        for L in LANDMARKS:
            ix = np.flatnonzero(p[f"elig_{L}"].values == 1)
            if d in ("mimic", "eicu"):
                ix = ix[p["split"].values[ix] == "test"]
            seen = np.zeros((len(ix), c.n_concepts), bool)
            nobs = np.zeros(len(ix))
            for r, i in enumerate(ix):
                cid, t, _ = c.events(i)
                m = (t >= WINDOW_START_H) & (t <= L)
                seen[r, np.unique(cid[m])] = True
                nobs[r] = m.sum()
            frac = seen.mean(0)
            rows.append({"database": label, "landmark": L, "patients": len(ix), "deaths": int(p["y"].values[ix].sum()),
                         "obs_median": np.median(nobs), "concepts_median": np.median(seen.sum(1)),
                         "concepts_never": int((frac == 0).sum()), "concepts_lt10pct": int((frac < 0.1).sum())})
            if L == 24:
                cov[label] = pd.Series(frac, index=c.concepts["concept"].values)
    out = ROOT / "results/tables"
    pd.DataFrame(rows).to_csv(out / "coverage_summary.csv", index=False)
    cv = pd.DataFrame(cov).rename_axis("concept").reset_index()
    cv.sort_values("NWICU").to_csv(out / "coverage_concepts.csv", index=False)
    print(pd.DataFrame(rows).query("landmark in [3, 24, 96]").to_string(index=False))


if __name__ == "__main__":
    main()
