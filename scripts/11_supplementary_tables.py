"""Step 11: supplementary tables.

  S_concepts.csv     concept dictionary (MIMIC-IV items merged, training statistics, transport-schema membership)
  S_alignment.csv    eICU-CRD label alignment audit (decision, conversion, distribution comparison)
  S_hyperparams.csv  selected model configurations as run (seed 0; from each run's args.json)
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT / "results/tables/supp"
    out.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(ROOT / "data/processed/mimic/concepts.csv")
    tc = set(pd.read_csv(ROOT / "data/processed/transport_concepts.csv")["concept"])
    c["in_transport_schema"] = c["concept"].isin(tc)
    c[["concept", "items", "n_patients_train", "median", "q25", "q75", "lo", "hi", "in_transport_schema"]] \
        .round(3).to_csv(out / "S_concepts.csv", index=False)
    a = pd.read_csv(ROOT / "data/processed/eicu/alignment_audit.csv")
    a.round(3).to_csv(out / "S_alignment.csv", index=False)
    print("alignment decisions:", a["decision"].value_counts().to_dict(),
          "| converted labels:", int(a.get("converted", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()))
    rows = []
    for run in ["gnn_v5_s0", "hp_gnn_c5_s0", "hp_grud_c1_s0", "hp_lstm_c7_s0", "hp_strats_c2_s0", "lgbm_plus_v5_s0",
                "sum_lgbm72_s0" if (ROOT / "results/runs/sum_lgbm72_s0").exists() else "lgbm_summary_s0"]:
        f = ROOT / "results/runs" / run / "args.json"
        if f.exists():
            d = json.loads(f.read_text())
            d = {k: v for k, v in d.items() if k not in ("run", "data", "workers", "eval_data", "init_from")}
            rows.append({"run": run, "config": json.dumps(d)})
    pd.DataFrame(rows).to_csv(out / "S_hyperparams.csv", index=False)
    print(f"{len(c)} concepts ({c['in_transport_schema'].sum()} in transport schema)")


if __name__ == "__main__":
    main()
