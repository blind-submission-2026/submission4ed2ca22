"""Leakage and causality checks on the processed MIMIC-IV dataset.

Run: pytest -q tests/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.data import LANDMARKS, load_cohort  # noqa: E402
from hgnn.features import landmark_features  # noqa: E402
from hgnn.graph import build_graph  # noqa: E402
from hgnn.sequence import OFFSET, build_grid  # noqa: E402

PROC = ROOT / "data/processed/mimic"
pytestmark = pytest.mark.skipif(not (PROC / "patients.parquet").exists(),
                                reason="processed MIMIC-IV data not found (run the extraction and build steps first)")


@pytest.fixture(scope="module")
def cohort():
    return load_cohort(PROC)


def test_one_stay_per_patient_and_disjoint_splits(cohort):
    p = cohort.patients
    assert p["subject_id"].is_unique
    groups = [set(p.loc[p["split"] == s, "subject_id"]) for s in ["train", "val", "test"]]
    assert not (groups[0] & groups[1]) and not (groups[0] & groups[2]) and not (groups[1] & groups[2])


def test_events_inside_shared_window(cohort):
    assert cohort.t.min() >= -24.0 - 1e-4 and cohort.t.max() <= 96.0 + 1e-4


def test_landmark_eligibility_requires_alive_and_in_icu(cohort):
    p = cohort.patients
    for L in LANDMARKS:
        e = p[p[f"elig_{L}"] == 1]
        assert (e["icu_out_h"] > L).all()
        assert (e["death_h"].isna() | (e["death_h"] > L)).all()


def test_standardization_uses_training_patients_only():
    c = pd.read_csv(PROC / "concepts.csv")
    ev = pd.read_parquet(PROC / "events.parquet", columns=["stay_id", "cid", "value"])
    p = pd.read_parquet(PROC / "patients.parquet")
    tr = ev[ev["stay_id"].isin(p.loc[p["split"] == "train", "stay_id"])]
    med = tr.groupby("cid")["value"].median()
    ref = c.set_index("cid").loc[med.index]
    # stored medians are computed before outlier trimming, so allow a small shift (in robust-SD units)
    assert np.all(np.abs(med.values - ref["median"].values) / ref["robust_sd"].values < 0.05)


def test_graph_edges_are_causal(cohort):
    rng = np.random.default_rng(0)
    for i in rng.choice(len(cohort.patients), 50, replace=False):
        n = cohort.n_states(i)
        if n == 0:
            continue
        cid, t, z = cohort.events(i)
        g = build_graph(cid, t, z, n, 60.0, 1)
        for e in rng.choice(len(g["obs_dst"]), min(200, len(g["obs_dst"])), replace=False):
            h = g["obs_dst"][e] + 1
            c = g["concepts"][g["obs_src"][e]]
            last_t = h - g["obs_attr"][e, 1] * 24.0
            assert last_t <= h + 1e-4
            assert np.any(np.isclose(t[(cid == c) & (t <= h)], last_t, atol=1e-3))
        assert np.all(g["hist_src"] < g["hist_dst"])


def test_sequence_grid_is_causal(cohort):
    i = int(np.flatnonzero([cohort.n_states(k) >= 48 for k in range(200)])[0])
    cid, t, z = cohort.events(i)
    x_full, m_full, _, _ = build_grid(cid, t, z, cohort.n_concepts)
    h = 24
    keep = t <= h
    x_cut, m_cut, _, _ = build_grid(cid[keep], t[keep], z[keep], cohort.n_concepts)
    k = h + OFFSET  # bins 0..k-1 are visible at hour h
    assert np.allclose(x_full[:k], x_cut[:k]) and np.allclose(m_full[:k], m_cut[:k])


def test_landmark_features_ignore_future(cohort):
    idx = cohort.index_of("val")[:200]
    a = landmark_features(cohort, idx, 6, "plus")
    s = a.filter(like="__since_last").values.ravel()
    assert np.all(s[~np.isnan(s)] >= 0)
