"""Step 25: hospital-level meta-analysis with REML and Hartung-Knapp-Sidik-Jonkman intervals (sensitivity analysis).

Re-pools the hospital AUROCs of scripts/eval_transport.py (results/tables/transport/hospital_auroc.csv; hospitals
with at least 50 eligible patients, five deaths and five survivors) and puts the result next to the
DerSimonian-Laird estimates of results/tables/transport/meta.csv.
Output: results/tables/transport/meta_reml.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.meta import random_effects_reml  # noqa: E402


def main():
    t = ROOT / "results/tables/transport"
    h = pd.read_csv(t / "hospital_auroc.csv")
    rows = [{"model": m, "strategy": s, "landmark": L, **random_effects_reml(g["auroc"].values, g["var"].values)}
            for (m, s, L), g in h.groupby(["model", "strategy", "landmark"]) if len(g) >= 3]
    reml = pd.DataFrame(rows)
    dl = pd.read_csv(t / "meta.csv")[["model", "strategy", "landmark", "pooled", "pi_lo", "pi_hi", "i2"]]
    out = reml.merge(dl, on=["model", "strategy", "landmark"], suffixes=("", "_dl"))
    out.to_csv(t / "meta_reml.csv", index=False)
    show = out[out["landmark"] == 24][["model", "strategy", "k", "pooled", "ci_lo", "ci_hi", "pi_lo", "pi_hi", "i2",
                                       "pooled_dl", "pi_lo_dl", "pi_hi_dl", "i2_dl"]]
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
