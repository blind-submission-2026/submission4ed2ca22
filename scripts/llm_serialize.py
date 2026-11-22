"""Serialise patient data at a landmark as a text state for a decision LLM (StartLux-Decision baseline).

For each sampled patient and landmark, the state holds age, sex, the hours since sepsis onset and, for every concept
measured in the input window [t0 - 24 h, L] (the same window as all other models), the unit, the last value, the hours
since that value, the minimum, the maximum and the number of values. Values are raw clinical values (MIMIC-IV units;
eICU-CRD and NWICU values were converted to these units when the datasets were built). The question is a yes/no
question about in-hospital death. No outcome information enters the state.
Samples: --n random eligible patients per setting and landmark (MIMIC-IV test set, eICU-CRD held-out hospitals,
NWICU), fixed seed.
Output: results/llm/prompts.jsonl (one request per line: id, setting, stay_id, landmark, y, state, question)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {"mimic": ("MIMIC-IV test", "test"), "eicu": ("eICU-CRD held-out hospitals", "test"),
            "nwicu": ("NWICU", None)}
QUESTION = {"type": "noul",
            "instructions": "This adult ICU patient has sepsis. Will the patient die before discharge from the "
                            "hospital?"}


def sig(v):
    return float(f"{v:.3g}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=1000)
    a.add_argument("--landmarks", type=int, nargs="+", default=[3, 24, 96])
    a.add_argument("--seed", type=int, default=0)
    args = a.parse_args()
    concepts = pd.read_csv(ROOT / "data/processed/mimic/concepts.csv").set_index("cid")["concept"]
    units = pd.read_csv(ROOT / "data/processed/mimic/concept_units.csv").set_index("concept")["uom"]
    out = ROOT / "results/llm"
    out.mkdir(parents=True, exist_ok=True)
    n_written = 0
    with open(out / "prompts.jsonl", "w") as f:
        for db, (label, split) in SETTINGS.items():
            p = pd.read_parquet(ROOT / f"data/processed/{db}/patients.parquet")
            ev = pd.read_parquet(ROOT / f"data/processed/{db}/events.parquet", columns=["stay_id", "cid", "t_h", "value"])
            for L in args.landmarks:
                elig = p[(p[f"elig_{L}"] == 1) & ((p["split"] == split) if split else True)]
                s = elig.sample(n=min(args.n, len(elig)), random_state=args.seed)
                e = ev[ev["stay_id"].isin(s["stay_id"]) & (ev["t_h"] >= -24) & (ev["t_h"] <= L)]
                e = e.sort_values(["stay_id", "cid", "t_h"])
                g = e.groupby(["stay_id", "cid"])
                summ = pd.DataFrame({"last": g["value"].last(), "t_last": g["t_h"].last(), "min": g["value"].min(),
                                     "max": g["value"].max(), "n": g["value"].size()}).reset_index()
                by_stay = {k: v for k, v in summ.groupby("stay_id")}
                for _, r in s.iterrows():
                    meas = []
                    for _, m in by_stay.get(r["stay_id"], pd.DataFrame()).iterrows():
                        c = concepts[int(m["cid"])]
                        item = {"variable": c}
                        if isinstance(units.get(c), str):
                            item["unit"] = units[c]
                        item.update({"last": sig(m["last"]), "hours_since_last": round(L - m["t_last"], 1),
                                     "min": sig(m["min"]), "max": sig(m["max"]), "count": int(m["n"])})
                        meas.append(item)
                    meas.sort(key=lambda x: x["variable"].lower())
                    state = {"patient": {"age": int(round(r["age"])), "sex": "male" if r["male"] == 1 else "female"},
                             "hours_since_sepsis_onset": L,
                             "data_window": "from 24 hours before sepsis onset until now",
                             "measurements": meas}
                    f.write(json.dumps({"id": f"{db}_{L}_{r['stay_id']}", "setting": label, "stay_id": int(r["stay_id"]),
                                        "landmark": L, "y": int(r["y"]), "state": state, "question": QUESTION}) + "\n")
                    n_written += 1
                print(f"{label} L={L}h: {len(s)} patients, {int(s['y'].sum())} deaths", flush=True)
    print(f"{n_written} requests written to {out / 'prompts.jsonl'}")


if __name__ == "__main__":
    main()
