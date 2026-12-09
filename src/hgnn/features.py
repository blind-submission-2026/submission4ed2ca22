"""Landmark summary features for tree models.

For landmark L and each concept, over the shared input window [t0 - 24 h, L]:
  summary: mean, min, max, std, last              (standardized values; NaN when never measured)
  plus   : summary + count, hours since last measurement
Static: age, sex.
"""
import numpy as np
import pandas as pd

SUMMARY = ["mean", "min", "max", "std", "last"]
PLUS = SUMMARY + ["count", "since_last"]


def landmark_features(cohort, idx, L, kind="summary", window_start=-24.0):
    p = cohort.patients.iloc[idx]
    frames = []
    for k, i in enumerate(idx):
        cid, t, z = cohort.events(i)
        m = (t <= L) & (t >= window_start)
        if m.any():
            frames.append(pd.DataFrame({"row": k, "cid": cid[m], "t": t[m], "z": z[m]}))
    ev = pd.concat(frames, ignore_index=True)
    g = ev.groupby(["row", "cid"])
    agg = pd.DataFrame({"mean": g["z"].mean(), "min": g["z"].min(), "max": g["z"].max(), "std": g["z"].std(),
                        "last": g["z"].last()})
    if kind == "plus":
        agg["count"] = g["z"].size().astype(float)
        agg["since_last"] = L - g["t"].max()
    wide = agg.unstack("cid")
    names = cohort.concepts.set_index("cid")["concept"]
    wide.columns = [f"{names[c]}__{s}" for s, c in wide.columns]
    X = pd.DataFrame(index=range(len(idx)))
    X = X.join(wide)
    feats = PLUS if kind == "plus" else SUMMARY
    cols = [f"{c}__{s}" for c in cohort.concepts["concept"] for s in feats]
    X = X.reindex(columns=cols)
    if kind == "plus":
        cnt = [c for c in cols if c.endswith("__count")]
        X[cnt] = X[cnt].fillna(0.0)
    X["age"] = p["age"].values
    X["male"] = p["male"].values
    return X.astype(np.float32)
