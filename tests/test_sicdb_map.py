"""Unit tests for SICdb Phase 0 mapping, unit conversions, and systemic antibiotic whitelist."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hgnn.sicdb_map import (  # noqa: E402
    FLOAT_MAP,
    LAB_MAP,
    SYSTEMIC_ABX_IDS,
    UNRECORDED_CONCEPTS,
    _ca_mmol_to_mgdl,
    _fio2_percent,
    _ft4_harmonize,
    _mbar_to_cmh2o,
    _mg_mmol_to_mgdl,
    _ngl_to_ngml,
    _phos_mmol_to_mgdl,
    _tv_valid_ml,
    _urea_to_bun,
)


def _concept_csv(name: str) -> Path:
    p = ROOT / "data/processed" / name
    return p if p.exists() else ROOT / "model_assets" / name


def test_exact_89_concept_partition():
    tc = pd.read_csv(_concept_csv("transport_concepts.csv"))
    all_89 = set(tc["concept"].tolist())
    mapped = {v[0] for v in LAB_MAP.values()} | {v[0] for v in FLOAT_MAP.values()}
    unrec = set(UNRECORDED_CONCEPTS.keys())
    assert len(all_89) == 89
    assert mapped.isdisjoint(unrec)
    assert mapped | unrec == all_89
    assert len(mapped) == 83 and len(unrec) == 6
    assert unrec == {"Cortisol", "GCS eye", "GCS motor", "GCS verbal", "Iron Binding Capacity, Total", "PT"}


def test_excluded_dangerous_lab_and_float_ids():
    # 598 PT (ZL) is Thrombin Time; 686 Natrium (BGA) unreliable sensor; 681 Temp (BGA) broken scale;
    # 171 Albumin %; 612 CK-MB U/L; 3143 Optiflow Flow (HFNC); 3139 precomputed SOFA
    for bad_lab in (598, 686, 681, 171, 612, 663, 664, 665, 669, 659):
        assert bad_lab not in LAB_MAP
    for bad_flt in (3143, 3139, 2282, 2280):
        assert bad_flt not in FLOAT_MAP


def test_excluded_false_positive_drugs():
    # LEVOthyroxin, Levosimendan, LevETIRAcetam, Levodopa, Erythromycin (prokinetic),
    # Rifaximin, Gentamycinsulfat drops, Ofloxacin drops, Paromomycin, Rifampicin irrigation
    for bad_drug in (1412, 1548, 1416, 1419, 1885, 1728, 1431, 1809, 1543, 1927, 1486, 2146):
        assert bad_drug not in SYSTEMIC_ABX_IDS
    assert len(SYSTEMIC_ABX_IDS) == 40


def test_unit_conversions():
    assert np.isclose(_urea_to_bun(np.array([60.055]))[0], 28.0134, rtol=1e-4)
    assert np.isclose(_ca_mmol_to_mgdl(np.array([2.11]))[0], 8.456, atol=0.01)
    assert np.isclose(_mg_mmol_to_mgdl(np.array([0.85]))[0], 2.066, atol=0.01)
    assert np.isclose(_phos_mmol_to_mgdl(np.array([1.07]))[0], 3.314, atol=0.01)
    assert np.isclose(_ngl_to_ngml(np.array([338.0]))[0], 0.338, atol=1e-6)
    assert np.isclose(_mbar_to_cmh2o(np.array([10.0]))[0], 10.197, atol=0.01)
    # FiO2
    out = _fio2_percent(np.array([0.0, 0.5, 15.0, 40.0, 120.0]))
    assert np.isnan(out[0]) and np.isclose(out[1], 50.0) and np.isnan(out[2]) and np.isclose(out[3], 40.0) and np.isnan(out[4])
    # Free T4 mid-2014 pmol/L -> ng/dL switch
    ft4 = _ft4_harmonize(np.array([14.87, 4.27, 15.77, 1.21, 1.25]), np.array([2013, 2013, 2014, 2014, 2020]))
    assert np.allclose(ft4, [14.87 / 12.87, 4.27 / 12.87, 15.77 / 12.87, 1.21, 1.25], rtol=1e-4)
    # TV >= 50 mL filter
    tv = _tv_valid_ml(np.array([7.95, 500.0]))
    assert np.isnan(tv[0]) and np.isclose(tv[1], 500.0)


def test_transport_concepts_sicdb_csv():
    p = _concept_csv("transport_concepts_sicdb.csv")
    assert p.exists()
    df = pd.read_csv(p)
    assert list(df.columns) == ["cid", "concept", "eicu_n_patients"]
    assert len(df) == 83
    assert df["cid"].is_monotonic_increasing
    assert set(df["concept"]).isdisjoint(set(UNRECORDED_CONCEPTS.keys()))
