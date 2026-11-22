"""Shared data access: per-patient event arrays and landmark tables built by the dataset steps."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LANDMARKS = [3, 6, 12, 24, 48, 96]
WINDOW_START_H = -24.0
MAX_H = 96


@dataclass
class Cohort:
    patients: pd.DataFrame          # one row per patient, sorted by stay_id
    concepts: pd.DataFrame
    starts: np.ndarray              # events of patient i are rows starts[i]:ends[i]
    ends: np.ndarray
    cid: np.ndarray
    t: np.ndarray
    z: np.ndarray

    @property
    def n_concepts(self):
        return len(self.concepts)

    def events(self, i):
        a, b = self.starts[i], self.ends[i]
        return self.cid[a:b], self.t[a:b], self.z[a:b]

    def index_of(self, split):
        return np.flatnonzero(self.patients["split"].values == split)

    def n_states(self, i):
        """Hourly states after onset at which the patient is alive and in the ICU (capped at MAX_H)."""
        r = self.patients.iloc[i]
        end = r["icu_out_h"] if np.isnan(r["death_h"]) else min(r["icu_out_h"], r["death_h"])
        return int(max(0, min(MAX_H, np.floor(end))))


def load_cohort(proc_dir, concept_subset=None):
    proc_dir = Path(proc_dir)
    pts = pd.read_parquet(proc_dir / "patients.parquet").sort_values("stay_id").reset_index(drop=True)
    concepts = pd.read_csv(proc_dir / "concepts.csv")
    ev = pd.read_parquet(proc_dir / "events.parquet", columns=["stay_id", "cid", "t_h", "z"])
    if concept_subset is not None:
        keep = concepts[concepts["concept"].isin(concept_subset)].copy()
        remap = -np.ones(len(concepts), dtype=np.int64)
        remap[keep["cid"].values] = np.arange(len(keep))
        ev = ev[remap[ev["cid"].values] >= 0].copy()
        ev["cid"] = remap[ev["cid"].values]
        keep["cid"] = np.arange(len(keep))
        concepts = keep.reset_index(drop=True)
    ev = ev.sort_values(["stay_id", "t_h"], kind="stable")
    sid = ev["stay_id"].values
    order = pts["stay_id"].values
    starts = np.searchsorted(sid, order, side="left")
    ends = np.searchsorted(sid, order, side="right")
    return Cohort(pts, concepts, starts, ends, ev["cid"].values.astype(np.int64),
                  ev["t_h"].values.astype(np.float32), ev["z"].values.astype(np.float32))
