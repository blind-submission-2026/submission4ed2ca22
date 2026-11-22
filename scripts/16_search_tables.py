"""Step 16: tables of the two 72-trial searches (ObsGNN study s1, LightGBM-plus study lgbm72).

Outputs: results/tables/search_gnn.csv, results/tables/search_lgbm.csv (all completed trials, best first) and
         results/tables/search_summary.csv (trials by state, best and median validation AUROC).
"""
from pathlib import Path

import optuna
import pandas as pd
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "results/search"


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    summ = []
    for study, label, out in [("s1", "ObsGNN", "search_gnn.csv"), ("lgbm72", "LightGBM-plus", "search_lgbm.csv")]:
        st = optuna.load_study(study_name=study, storage=JournalStorage(JournalFileBackend(str(S / f"{study}.journal"))))
        df = st.trials_dataframe()
        c = df[df["state"] == "COMPLETE"].sort_values("value", ascending=False)
        keep = ["number", "value"] + [x for x in c.columns if x.startswith("params_")]
        c[keep].rename(columns=lambda x: x.replace("params_", "")).round(4).to_csv(ROOT / "results/tables" / out,
                                                                                    index=False)
        summ.append({"model": label, "trials": len(df), **df["state"].value_counts().to_dict(),
                     "best_val_auroc": c["value"].max(), "median_val_auroc_complete": c["value"].median()})
    pd.DataFrame(summ).fillna(0).round(4).to_csv(ROOT / "results/tables/search_summary.csv", index=False)
    print(pd.DataFrame(summ).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
