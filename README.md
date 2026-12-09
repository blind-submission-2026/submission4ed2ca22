# Cross-continental transportability of dynamic sepsis mortality prediction (v2.0.0)

Official code, concept harmonization dictionaries, and trained landmark LightGBM-plus model weights for:

> **Cross-continental transportability of dynamic sepsis mortality prediction: EHR schema gaps and zero-target-data mitigation**  
> Zijian Dai, Nana Wang\*, and Tiegang Li\* (Lead contact: `litg@sj-hospital.org`)

Models predict in-hospital mortality dynamically at **3, 6, 12, 24, 48, and 96 hours** after Sepsis-3 onset under matched `[-24 h, L]` look-back windows across **89,365 unique adult Sepsis-3 ICU admissions** spanning four independent North American and European databases:

- **MIMIC-IV v3.1** (development & internal validation; *n* = 31,910; 178 full / 89 harmonized concepts)
- **eICU-CRD v2.0** (199 US hospitals; 159 strictly held-out hospitals *n* = 32,732; 40 adaptation hospitals *n* = 6,663; 89/89 concepts; native APACHE IVa)
- **NWICU v0.1.0** (Northwestern Medicine, Chicago; *n* = 6,599; 73/89 concepts; 16 unrecorded incl. GCS)
- **SICdb v1.0.8** (University Hospital Salzburg, Austria; *n* = 11,461 overall, *n* = 5,749 general medical/surgical ICU wards; 83/89 concepts; 6 unrecorded incl. GCS; 100% native SAPS 3)

Four model families are benchmarked head-to-head under identical inputs and unified 3-seed ensembles:
**LightGBM-plus**, **ObsGNN** (observation-level GATv2 graph neural network), **GRU-D**, and **STraTS** (plus LightGBM-summary, LSTM, State-node GNN ablations, SOFA, SAPS II, OASIS, APS III, APACHE IVa, and SAPS 3).

---

## Data Access

No patient-level data are distributed in this repository. All four databases are freely available to credentialed investigators on [PhysioNet](https://physionet.org):

1. MIMIC-IV v3.1 (`https://doi.org/10.13026/kpb9-mt58`)
2. eICU-CRD v2.0 (`https://doi.org/10.13026/c2wm1r`)
3. NWICU v0.1.0 (`https://doi.org/10.13026/s84w-1829`)
4. Salzburg Intensive Care database (SICdb) v1.0.8 (`https://doi.org/10.13026/8m72-6j83`)

Load each database into PostgreSQL (`mimiciv31`, `eicu`, `nwicu`, `sicdb`) using their official build scripts, copy `.env.example` to `.env`, and configure your local database credentials.

---

## Environment Setup

```bash
conda create -n hgnn python=3.11 && conda activate hgnn
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # or CPU wheel for LightGBM-only runs
pip install -r requirements.txt
pytest -q tests/
```

---

## Reproducible Pipeline (v2.0.0)

| Stage | Commands | Outputs |
| :--- | :--- | :--- |
| **1. Cohort & event extraction (4 databases)** | `scripts/01_extract_mimic_cohort.py` … `05_extract_eicu_events.py`, `12_extract_nwicu_cohort.py`, `28a_audit_sicdb_schema.py`, `28_extract_sicdb_cohort.py` | `data/interim/` |
| **2. Harmonized datasets & standardization** | `scripts/06_build_mimic_dataset.py`, `07_concept_embeddings.py`, `08_build_eicu_dataset.py`, `13_build_nwicu_dataset.py`, `29_build_sicdb_dataset.py`, `14_concept_knn.py` | `data/processed/{mimic,eicu,nwicu,sicdb}` |
| **3. Leakage & mapping unit tests** | `pytest -q tests/test_leakage.py tests/test_sicdb_map.py` | Causality, hospital-cluster split, and SICdb unit-conversion verification |
| **4. Equal-budget hyperparameter search** | `scripts/search_gnn.py --study s1 --total 72 --precision fp32` & `scripts/search_lgbm.py --study lgbm72 --total 72` | `results/search/` |
| **5. Model training (3 seeds across 4 architectures)** | `scripts/write_manifest.py`, `scripts/run_phase3_eicu_3seed.sh`, `scripts/run_schema_lgbm.sh`, `scripts/run_schema_sicdb_lgbm.sh`, `scripts/run_summary_lgbm.sh` | `results/runs/` |
| **6. Cross-continental zero-shot & recalibration** | `scripts/evaluate.py`, `eval_transport_3seed.py`, `eval_nwicu.py`, `30_eval_sicdb.py`, `eval_secondary.py`, `eval_dca.py`, `24_icu_scores.py`, `25_meta_reml.py` | `results/tables/` |
| **7. EHR schema-gap masking, 5-scenario stress test & symmetric 4-architecture retraining** | `scripts/22_missing_concepts.py`, `26_missing_generalise.py`, `30b_sicdb_missing_lgbm.py`, `31_schema_stress_test.py`, `31a_deep_masking_audit.py`, `31b_eval_symmetric_retrain.py`, `31c_eval_retrain_ranking.py` | Counterfactual masking, schema-audit calibration law, and zero-target-data recovery tables |
| **8. Interpretability, subgroups, measurement process & compute cost** | `scripts/17_shap.py`, `18_gnn_occlusion.py`, `19_demographics.py`, `20_subgroups.py`, `23_covid_nwicu.py`, `27_process_features.py`, `32_compute_benchmark.py` | SHAP, occlusion, subgroup, process-feature, and latency/VRAM tables |
| **9. Publication tables & vector figures (`v2.0.0`)** | `python scripts/iscience_v2/00_compute_derived.py && python scripts/iscience_v2/01_build_tables.py && python scripts/iscience_v2/run_all.py` (plus `fig_graphical_abstract_square.py`) | `results/tables/iscience_v2/` (3 main + 50 supplemental CSVs) and `figures/iscience_v2/` (PDF, SVG, 600 DPI PNG/TIFF, editable PPTX) |

---

## Released Pre-Trained Models (`v2.0.0`)

The GitHub `v2.0.0` release distributes `lgbm_plus_models_v2.tar.gz` (verified by `lgbm_plus_models_v2.sha256`), containing **72 trained LightGBM-plus boosters** (3 seeds × 6 landmarks across 4 clinical schemas):

- `internal` (178 MIMIC-IV concepts)
- `transport` (89 cross-database concepts)
- `nwicu_73` (73 NWICU-recorded concepts — zero-target-data subset retraining)
- `sicdb_83` (83 European SICdb-recorded concepts — zero-target-data subset retraining)

`model_assets/` provides the MIMIC-IV standardization statistics (`concepts.csv`), all three cross-database concept subset lists, and locked LightGBM-plus hyperparameters.

### Quick Inference on a New Harmonized Cohort

```bash
sha256sum -c lgbm_plus_models_v2.sha256
tar -xzf lgbm_plus_models_v2.tar.gz
python scripts/predict_lgbm.py \
    --models lgbm_plus \
    --schema transport \
    --data data/processed/<target_site> \
    --out predictions.csv
```

Before deploying in a new ICU, run the pre-deployment schema audit (`scripts/31_schema_stress_test.py` / `30b_sicdb_missing_lgbm.py`) to verify whether high-impact concepts (especially the Glasgow Coma Scale) are recorded, retrain on the recorded concept subset if gaps exist, and perform modest local logistic recalibration to align predicted risk with local baseline mortality.

---

## License

MIT License (see [LICENSE](LICENSE)). Access to MIMIC-IV, eICU-CRD, NWICU, and SICdb is governed by PhysioNet credentialed data use agreements.
