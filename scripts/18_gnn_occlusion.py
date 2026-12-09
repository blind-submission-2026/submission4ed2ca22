"""Step 18: concept occlusion for ObsGNN (MIMIC-IV test patients).

For each concept, all its observations are removed from the input and the selected ObsGNN models (final_s1_s*, three
seeds, logits averaged) predict again. Importance = mean absolute change in the logit at each landmark; the change
in ensemble AUROC is also reported. Concepts measured in fewer than --min_share of test patients by 96 h are skipped.
The ranking is compared with the TreeSHAP ranking of LightGBM-plus (results/tables/shap_concepts.csv).
Resumable: finished concepts are kept in results/tables/gnn_occlusion_raw.csv.
Outputs: results/tables/gnn_occlusion.csv, results/tables/importance_agreement.csv

  python scripts/18_gnn_occlusion.py [--seeds 0 1 2] [--max_patients 0]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from hgnn.data import load_cohort  # noqa: E402
from hgnn.graph import GraphDataset, build_graph, make_loader  # noqa: E402
from hgnn.models.gnn import ObsGraphNet  # noqa: E402
from train_gnn import predict  # noqa: E402


class OccludedDataset(GraphDataset):
    drop = None  # concept index whose observations are removed

    def __getitem__(self, k):
        i = self.idx[k]
        cid, t, z = self.c.events(i)
        if self.drop is not None:
            m = cid != self.drop
            cid, t, z = cid[m], t[m], z[m]
        g = build_graph(cid, t, z, self.n_states[k], self.age[i], self.male[i], self.lookback, self.elig[i],
                        self.event_k, self.hist_all, self.knn)
        return g, self.y[i], i


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a.add_argument("--max_patients", type=int, default=0, help="test subsample (0 = all)")
    a.add_argument("--min_share", type=float, default=0.05)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--batch", type=int, default=0, help="inference batch size (0 = as trained)")
    args = a.parse_args()
    out = ROOT / "results/tables"
    cohort = load_cohort(ROOT / "data/processed/mimic")
    te = cohort.index_of("test")
    if args.max_patients:
        te = np.random.default_rng(0).choice(te, args.max_patients, replace=False)
    device = torch.device("cuda")
    models, ds = [], None
    for s in args.seeds:
        run = ROOT / "results/runs" / f"final_s1_s{s}"
        cfg = json.loads((run / "args.json").read_text())
        emb = torch.load(ROOT / "data/processed/mimic/concept_bert.pt")
        m = ObsGraphNet(cohort.n_concepts, emb, cfg["hidden"], cfg["heads"], cfg["var_layers"], cfg["layers"],
                        cfg["dropout"], jk=cfg["jk"], dropedge=cfg["dropedge"]).to(device)
        m.load_state_dict(torch.load(run / "model.pt"))
        models.append(m)
        if ds is None:
            knn = np.load(ROOT / "data/processed/mimic" / cfg["knn_file"])
            ds = OccludedDataset(cohort, te, lookback=cfg["lookback"], event_k=cfg["event_k"], knn=knn)
            batch = args.batch or cfg["batch"]

    def run_all():
        dl = make_loader(ds, batch, False, args.workers)
        preds = [predict(m, dl, device, cohort) for m in models]
        torch.cuda.empty_cache()
        base = preds[0][["stay_id", "landmark", "y"]].copy()
        base["logit"] = np.mean([logit(p["prob"].values) for p in preds], axis=0)
        return base

    t0 = time.time()
    ref = run_all()
    print(f"reference pass: {time.time() - t0:.0f} s", flush=True)
    # concepts measured in at least min_share of test patients within the window up to 96 h
    seen = np.zeros(cohort.n_concepts)
    for i in te:
        cid, t, _ = cohort.events(i)
        seen[np.unique(cid[(t >= -24) & (t <= 96)])] += 1
    cands = np.flatnonzero(seen / len(te) >= args.min_share)
    raw_f = out / "gnn_occlusion_raw.csv"
    done = pd.read_csv(raw_f) if raw_f.exists() else pd.DataFrame()
    names = cohort.concepts.set_index("cid")["concept"]
    print(f"{len(cands)} concepts to occlude, {done['concept'].nunique() if len(done) else 0} done", flush=True)
    for c in cands:
        if len(done) and names[c] in set(done["concept"]):
            continue
        ds.drop = int(c)
        t0 = time.time()
        r = run_all().merge(ref[["stay_id", "landmark", "logit"]], on=["stay_id", "landmark"], suffixes=("", "_ref"))
        rows = []
        for L, g in r.groupby("landmark"):
            rows.append({"concept": names[c], "landmark": L, "mean_abs_dlogit": np.abs(g["logit"] - g["logit_ref"]).mean(),
                         "d_auroc": roc_auc_score(g["y"], g["logit_ref"]) - roc_auc_score(g["y"], g["logit"])})
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(raw_f, index=False)
        print(f"{names[c]}: {time.time() - t0:.0f} s, mean |dlogit| {np.mean([x['mean_abs_dlogit'] for x in rows]):.3f}",
              flush=True)
    ds.drop = None
    d = done.copy()
    d["rank"] = d.groupby("landmark")["mean_abs_dlogit"].rank(ascending=False).astype(int)
    d.sort_values(["landmark", "rank"]).to_csv(out / "gnn_occlusion.csv", index=False)
    shap = pd.read_csv(out / "shap_concepts.csv")
    agree = []
    for L, g in d.groupby("landmark"):
        j = g.merge(shap[shap["landmark"] == L], on="concept")
        rho = spearmanr(j["mean_abs_dlogit"], j["mean_abs_shap"]).correlation
        top_g = set(j.nlargest(10, "mean_abs_dlogit")["concept"])
        top_s = set(j.nlargest(10, "mean_abs_shap")["concept"])
        agree.append({"landmark": L, "n_concepts": len(j), "spearman": rho, "top10_overlap": len(top_g & top_s)})
    pd.DataFrame(agree).to_csv(out / "importance_agreement.csv", index=False)
    print(pd.DataFrame(agree).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
