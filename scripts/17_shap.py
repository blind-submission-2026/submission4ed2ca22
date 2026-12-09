"""Step 17: TreeSHAP explanations of the landmark LightGBM-plus model (MIMIC-IV test patients).

For each landmark, contributions (log-odds) of every feature are computed with each of the three seed models and
averaged. Feature contributions are summed per concept (mean, min, max, SD, last value, count, time since last), so
each concept gets one contribution per patient; importance = mean absolute contribution.
Also reported: the share of importance carried by measured values (mean, min, max, SD, last) versus the measurement
process (count, time since last), and, for the transport-schema model, the share carried by the concepts that NWICU
never records (results/tables/coverage_concepts.csv).
Outputs: results/tables/shap_concepts.csv, results/tables/shap_feature_types.csv, results/tables/shap_transport.csv
"""
import re
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from hgnn.data import LANDMARKS, load_cohort  # noqa: E402
from hgnn.features import landmark_features  # noqa: E402
from train_lgbm import eligible  # noqa: E402

PROCESS = {"count", "since_last"}


def contributions(cohort, runs, L):
    ix = eligible(cohort, "test", L)
    X = landmark_features(cohort, ix, L, "plus")
    names = list(X.columns)
    X.columns = [re.sub(r"[^0-9A-Za-z_]", "_", c) for c in names]
    phi = np.mean([lgb.Booster(model_file=str(ROOT / "results/runs" / r / "models" / f"lgbm_{L}h.txt"))
                   .predict(X, pred_contrib=True)[:, :-1] for r in runs], axis=0)  # drop the bias column
    return names, phi


def group(names, phi):
    concept = [n.split("__")[0] if "__" in n else n for n in names]
    kind = ["process" if n.split("__")[-1] in PROCESS else ("value" if "__" in n else "static") for n in names]
    by_c = pd.DataFrame(phi, columns=names).T.groupby(concept).sum().T        # patients x concepts
    imp = by_c.abs().mean().rename("mean_abs_shap")
    by_k = pd.DataFrame(np.abs(phi), columns=names).T.groupby(kind).sum().T.mean()
    return imp, by_k


def main():
    runs = [f"lgbm72_s{s}" for s in range(3)]
    cohort = load_cohort(ROOT / "data/processed/mimic")
    rows, kinds = [], []
    for L in LANDMARKS:
        names, phi = contributions(cohort, runs, L)
        imp, by_k = group(names, phi)
        share = imp / imp.sum()
        for c in imp.index:
            rows.append({"landmark": L, "concept": c, "mean_abs_shap": imp[c], "share": share[c]})
        kinds.append({"landmark": L, **(by_k / by_k.sum()).to_dict()})
        print(f"L={L}h top: " + ", ".join(f"{c} {share[c]:.3f}" for c in share.sort_values(ascending=False).index[:6]),
              flush=True)
    out = ROOT / "results/tables"
    d = pd.DataFrame(rows)
    d["rank"] = d.groupby("landmark")["mean_abs_shap"].rank(ascending=False).astype(int)
    d.sort_values(["landmark", "rank"]).to_csv(out / "shap_concepts.csv", index=False)
    pd.DataFrame(kinds).to_csv(out / "shap_feature_types.csv", index=False)

    # transport-schema model: share of importance on concepts never recorded in NWICU
    names89 = pd.read_csv(ROOT / "data/processed/transport_concepts.csv")["concept"].tolist()
    cov = pd.read_csv(out / "coverage_concepts.csv").set_index("concept")
    absent = set(cov.index[cov["NWICU"] == 0])
    c89 = load_cohort(ROOT / "data/processed/mimic", names89)
    trows = []
    for L in LANDMARKS:
        names, phi = contributions(c89, [f"tr_lgbm72_s{s}" for s in range(3)], L)
        imp, _ = group(names, phi)
        trows.append({"landmark": L, "share_absent_in_nwicu": imp[imp.index.isin(absent)].sum() / imp.sum(),
                      "n_absent_concepts": len(absent),
                      "top_absent": ", ".join(imp[imp.index.isin(absent)].sort_values(ascending=False).index[:4])})
    t = pd.DataFrame(trows)
    t.to_csv(out / "shap_transport.csv", index=False)
    print(pd.DataFrame(kinds).round(3).to_string(index=False))
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
