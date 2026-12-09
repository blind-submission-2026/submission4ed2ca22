"""Build all Phase 4 (iscience_v2) publication tables: Main Tables 1–3 and Supplemental Tables S1–S26.

Rules enforced strictly:
  - Unified 3-seed cross-continental schema and symmetric retraining tables.
  - All external evaluations (eICU-CRD 159 held-out hospitals, NWICU, European SICdb) use 3-seed logit ensembles.
  - ObsGNN structural controls and State-node GNN demoted to Supplemental Table S10.
  - Clean integer formatting (no stray '.0') and exact verified source footnotes (GATv2Conv, 76 Optuna trials).
  - Outputs both CSV and ready-to-paste Markdown tables + TABLES_INDEX.md under results/tables/iscience_v2/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import DER, FAMILIES, LM, MODELS, ROOT, T, TV2, fmt_ci, fmt_p  # noqa: E402

MAIN_DIR = TV2 / "main"
SUPP_DIR = TV2 / "supplemental"
for d in (MAIN_DIR, SUPP_DIR):
    d.mkdir(parents=True, exist_ok=True)

MODEL_NAME = {
    "lgbm_plus": "LightGBM-plus", "lgbm_summary": "LightGBM-summary", "gnn": "ObsGNN",
    "grud": "GRU-D", "strats": "STraTS", "lstm": "LSTM", "gnn_state": "State-node GNN",
    "sofa": "SOFA", "SAPS 3": "SAPS 3", "SAPS3": "SAPS 3", "APACHE IVa": "APACHE IVa",
    "ctrl_random": "ObsGNN (random edges)", "ctrl_novar": "ObsGNN (no var-var edges)",
    "lgbm_plus_73": "LightGBM-plus (73-concept)",
}


def df_to_md(df, title, note=None):
    lines = [f"### {title}", ""]
    cols = [str(c) for c in df.columns]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, row in df.iterrows():
        vals = []
        for v in row:
            if pd.isna(v):
                vals.append("—")
            elif isinstance(v, (int, np.integer)):
                vals.append(f"{int(v):,}")
            elif isinstance(v, (float, np.floating)):
                vals.append(f"{v:.3f}" if abs(v) < 1000 else f"{v:,.1f}")
            else:
                vals.append(str(v).replace("|", "/"))
        lines.append("| " + " | ".join(vals) + " |")
    if note:
        lines += ["", f"> *Note*: {note}"]
    lines.append("")
    return "\n".join(lines)


def write_table(df, folder, stem, title, note=None):
    df.to_csv(folder / f"{stem}.csv", index=False)
    (folder / f"{stem}.md").write_text(df_to_md(df, title, note), encoding="utf-8")
    return {"file": f"{folder.name}/{stem}.csv", "title": title, "rows": len(df), "cols": len(df.columns)}


# ============================================================================== MAIN TABLES 1–3
def build_table1():
    t1 = pd.read_csv(T / "table1.csv").rename(columns={"Unnamed: 0": "Characteristic"})
    sc = pd.read_csv(DER / "table1_sicdb.csv").rename(columns={"Unnamed: 0": "Characteristic"})
    out = t1.merge(sc, on="Characteristic", how="left")
    # add metadata rows for the 4 databases (total = 89,365)
    extra = pd.DataFrame([
        {"Characteristic": "Country / continent", "MIMIC-IV": "USA (Boston)", "eICU-CRD": "USA (multicentre)",
         "eICU-CRD held-out hospitals": "USA (159 held-out)", "NWICU": "USA (Chicago)", "SICdb": "Austria (Salzburg, Europe)"},
        {"Characteristic": "Admission years", "MIMIC-IV": "2008–2022", "eICU-CRD": "2014–2015",
         "eICU-CRD held-out hospitals": "2014–2015", "NWICU": "2020–2022", "SICdb": "2013–2021"},
        {"Characteristic": "Transport concepts recorded (of 89)", "MIMIC-IV": "89 (0 absent)", "eICU-CRD": "89 (0 absent)",
         "eICU-CRD held-out hospitals": "89 (0 absent)", "NWICU": "73 (16 absent)", "SICdb": "83 (6 absent)"},
        {"Characteristic": "Reference ICU severity score", "MIMIC-IV": "SOFA, SAPS II, OASIS, APS III",
         "eICU-CRD": "APACHE IVa", "eICU-CRD held-out hospitals": "APACHE IVa",
         "NWICU": "Modified SOFA", "SICdb": "SAPS 3 (median 46.0 [38.0–57.0])"},
    ])
    out = pd.concat([extra.iloc[:2], out, extra.iloc[2:]], ignore_index=True)
    return write_table(
        out, MAIN_DIR, "Table1_cohorts_baseline",
        "Table 1. Baseline characteristics of the four Sepsis-3 ICU cohorts across North America and Europe (total n = 89,365)",
        "Values are n (%) or median [IQR]. Total study sample is 89,365 unique adults (31,910 MIMIC-IV + 39,395 eICU-CRD "
        "[32,732 in 159 strictly held-out hospitals] + 6,599 NWICU + 11,461 SICdb). NWICU and SICdb lack GCS and use 5-organ modified SOFA."
    )


def build_table2():
    mim = pd.read_csv(T / "main/metrics.csv")
    e_reml = pd.read_csv(T / "transport_3seed/meta_reml.csv").query("strategy == 'zero_shot'")
    e_pool = pd.read_csv(T / "transport_3seed/pooled.csv").query("strategy == 'zero_shot'")
    e_ap = pd.read_csv(T / "transport_3seed/apache_paired_3seed.csv")
    nw = pd.read_csv(T / "nwicu/metrics.csv")
    sc = pd.read_csv(T / "sicdb/metrics.csv")
    sc_s3 = pd.read_csv(T / "sicdb/saps3_auroc.csv")
    sc_p = pd.read_csv(T / "sicdb/saps3_paired.csv")
    cal = pd.read_csv(DER / "ext_calibration.csv")

    rows = []
    for L in [3, 24, 48, 96]:
        for m in FAMILIES:
            # MIMIC-IV internal
            mr = mim[(mim.model == m) & (mim.landmark == L)].iloc[0]
            # eICU REML + pooled + calibration
            er = e_reml[(e_reml.model == m) & (e_reml.landmark == L)].iloc[0]
            ec = cal[(cal.cohort == "eicu") & (cal.model == m) & (cal.landmark == L)].iloc[0]
            # NWICU
            nr = nw[(nw.model == m) & (nw.landmark == L)].iloc[0]
            nc = cal[(cal.cohort == "nwicu") & (cal.model == m) & (cal.landmark == L)].iloc[0]
            # SICdb
            sr = sc[(sc.model == m) & (sc.landmark == L)].iloc[0]
            sc_c = cal[(cal.cohort == "sicdb") & (cal.model == m) & (cal.landmark == L)].iloc[0]
            # Benchmark deltas
            ap_str = "—"
            if L in (24, 48, 96):
                ar = e_ap[(e_ap.model == m) & (e_ap.landmark == L)].iloc[0]
                ap_str = f"{ar['diff']:+.3f} ({fmt_p(ar['p'])})"
            s3r = sc_p[(sc_p.model == m) & (sc_p.landmark == L)].iloc[0]
            s3_str = f"{s3r['diff']:+.3f} ({fmt_p(s3r['p'])})"

            rows.append({
                "Landmark (h)": L,
                "Model": MODEL_NAME[m],
                "MIMIC-IV internal AUROC (95% CI)": fmt_ci(mr["auroc"], mr["auroc_lo"], mr["auroc_hi"]),
                "eICU 159 hosp REML AUROC [95% PI]": f"{er['pooled']:.3f} [{er['pi_lo']:.3f}–{er['pi_hi']:.3f}]",
                "eICU Δ vs APACHE IVa (p)": ap_str,
                "eICU raw slope / O:E": f"{ec['slope_raw']:.2f} / {ec['oe_raw']:.2f}",
                "NWICU zero-shot AUROC (95% CI)": fmt_ci(nr["auroc"], nr["auroc_lo"], nr["auroc_hi"]),
                "NWICU raw slope / O:E": f"{nc['slope_raw']:.2f} / {nc['oe_raw']:.2f}",
                "SICdb (Europe) AUROC (95% CI)": fmt_ci(sr["auroc"], sr["auroc_lo"], sr["auroc_hi"]),
                "SICdb Δ vs SAPS 3 (p)": s3_str,
                "SICdb raw slope / O:E": f"{sc_c['slope_raw']:.2f} / {sc_c['oe_raw']:.2f}",
            })
        # Clinical score reference rows at this landmark
        ap_ref = "—"
        if L in (24, 48, 96):
            ar0 = e_ap[(e_ap.model == "lgbm_plus") & (e_ap.landmark == L)].iloc[0]
            ap_ref = fmt_ci(ar0["apache_auroc"], ar0["apache_lo"], ar0["apache_hi"])
        s30 = sc_s3[(sc_s3.model == "SAPS 3") & (sc_s3.landmark == L)].iloc[0]
        sofa0 = mim[(mim.model == "sofa") & (mim.landmark == L)].iloc[0]
        rows.append({
            "Landmark (h)": L,
            "Model": "Clinical score benchmark",
            "MIMIC-IV internal AUROC (95% CI)": f"SOFA: {fmt_ci(sofa0['auroc'], sofa0['auroc_lo'], sofa0['auroc_hi'])}",
            "eICU 159 hosp REML AUROC [95% PI]": f"APACHE IVa: {ap_ref}" if ap_ref != "—" else "—",
            "eICU Δ vs APACHE IVa (p)": "Ref.",
            "eICU raw slope / O:E": "—",
            "NWICU zero-shot AUROC (95% CI)": "—",
            "NWICU raw slope / O:E": "—",
            "SICdb (Europe) AUROC (95% CI)": f"SAPS 3: {fmt_ci(s30['auroc'], s30['auroc_lo'], s30['auroc_hi'])}",
            "SICdb Δ vs SAPS 3 (p)": "Ref.",
            "SICdb raw slope / O:E": f"— / {s30['o_e_gen']:.2f}",
        })
    return write_table(
        pd.DataFrame(rows), MAIN_DIR, "Table2_cross_continental_zeroshot",
        "Table 2. Cross-continental zero-shot discrimination, clinical score benchmarks, and calibration (3-seed ensembles)",
        "All external metrics use unified 3-seed logit ensembles trained on MIMIC-IV (89 concepts) with zero target-site data. "
        "eICU-CRD REML pooled estimates and 95% HKSJ prediction intervals span hospitals with ≥5 deaths (k = 101, 93, 84, 55 at "
        "3, 24, 48, 96 h). Complete 6-landmark tables (including 6 h and 12 h) appear in Tables S8, S12–S15."
    )


def build_table3():
    sym_m = pd.read_csv(T / "symmetric_retrain/metrics.csv")
    sym_r = pd.read_csv(T / "symmetric_retrain/recovery_paired.csv")
    mc = pd.read_csv(T / "compute_benchmark/model_costs.csv").set_index("model")
    rows = []
    for m in FAMILIES:
        cname = MODEL_NAME[m]
        cr = mc.loc[cname]
        for L in [24, 48, 96]:
            # NWICU
            n89 = sym_m[(sym_m.target == "NWICU") & (sym_m.model == m) & (sym_m.schema == "89_direct") & (sym_m.landmark == L)].iloc[0]
            n73 = sym_m[(sym_m.target == "NWICU") & (sym_m.model == m) & (sym_m.schema == "73_retrained") & (sym_m.landmark == L)].iloc[0]
            nrp = sym_r[(sym_r.target == "NWICU") & (sym_r.model == m) & (sym_r.landmark == L)].iloc[0]
            # SICdb
            s89 = sym_m[(sym_m.target == "SICdb_all") & (sym_m.model == m) & (sym_m.schema == "89_direct") & (sym_m.landmark == L)].iloc[0]
            s83 = sym_m[(sym_m.target == "SICdb_all") & (sym_m.model == m) & (sym_m.schema == "83_retrained") & (sym_m.landmark == L)].iloc[0]
            srp = sym_r[(sym_r.target == "SICdb_all") & (sym_r.model == m) & (sym_r.landmark == L)].iloc[0]
            rows.append({
                "Model": cname,
                "Landmark (h)": L,
                "NWICU 89→73 AUROC": f"{n89['auroc']:.3f} → {n73['auroc']:.3f}",
                "NWICU ΔAUROC (95% CI; p)": f"{nrp['diff']:+.3f} ({nrp['lo']:+.3f} to {nrp['hi']:+.3f}; {fmt_p(nrp['p'])})",
                "NWICU 73 O:E / slope": f"{n73['o_e']:.2f} / {n73['cal_slope']:.2f}",
                "SICdb 89→83 AUROC": f"{s89['auroc']:.3f} → {s83['auroc']:.3f}",
                "SICdb ΔAUROC (95% CI; p)": f"{srp['diff']:+.3f} ({srp['lo']:+.3f} to {srp['hi']:+.3f}; {fmt_p(srp['p'])})",
                "SICdb 83 O:E / slope": f"{s83['o_e']:.2f} / {s83['cal_slope']:.2f}",
                "Train time / seed (min)": f"{cr['train_time_per_seed_min']:.2f}" if L == 24 else "",
                "Peak VRAM (GB)": f"{cr['train_peak_vram_gb']:.2f}" if L == 24 else "",
                "CPU fwd latency (ms/pt)": f"{cr['b1_fwd_cpu_ms_median']:.1f}" if L == 24 else "",
            })
    return write_table(
        pd.DataFrame(rows), MAIN_DIR, "Table3_retrain_and_compute",
        "Table 3. Symmetric zero-target-data source-subset retraining across four model families and deployment compute costs",
        "All retrained models were fitted exclusively on MIMIC-IV using the target site's recorded concept subset (73 for NWICU; "
        "83 for European SICdb) with locked hyperparameters and zero target-site patients or outcomes. Complete 3–96 h results "
        "(including 3, 6, 12 h and SICdb ward strata) appear in Tables S20–S21 and compute details in Table S26."
    )


# ============================================================================== SUPPLEMENTAL TABLES S1–S26
def clean_ints(df):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            non_na = df[c].dropna()
            if len(non_na) > 0 and np.all(np.isclose(non_na, np.round(non_na))) and c.lower() in (
                "n", "deaths", "events", "patients", "k", "hospitals", "n_seeds", "n_concepts", "n_absent",
                "n_obs", "n_patients", "n_patients_train", "landmark", "landmark_h", "eligible", "cohort_n",
                "trials", "complete", "pruned", "fail", "concepts_never", "concepts_lt10pct", "rank",
                "cid", "present", "obs_median", "concepts_median"
            ):
                df[c] = df[c].round().astype("Int64")
    return df


def build_supplemental():
    cat = []

    def add(code, stem, df, title, note=None):
        info = write_table(clean_ints(df), SUPP_DIR, f"Table{code}_{stem}", f"Table {code}. {title}", note)
        cat.append({"table": f"Table {code}", **info})

    # S1: 178-concept schema
    add("S1", "concepts_schema", pd.read_csv(T / "supp/S_concepts.csv"),
        "Full 178-concept MIMIC-IV clinical schema and 89-concept cross-database transport subset")

    # S2: eICU alignment audit
    add("S2", "eicu_alignment", pd.read_csv(T / "supp/S_alignment.csv"),
        "eICU-CRD concept mapping, unit conversions, and physiological alignment audit against MIMIC-IV")

    # S3: SICdb alignment audit
    add("S3", "sicdb_alignment", pd.read_csv(ROOT / "data/processed/sicdb/alignment_by_concept.csv"),
        "European SICdb (Salzburg) concept mapping, unit conversions, and MIMIC-IV IQR alignment audit",
        "83 of 89 transport concepts are recorded in SICdb; 6 are absent (GCS eye, GCS motor, GCS verbal, PT, cortisol, TIBC).")

    # S4: 4-DB coverage summary & 24 h per-concept coverage
    add("S4a", "coverage_summary_4db", pd.read_csv(DER / "coverage_summary_4db.csv"),
        "Concept coverage and recording density across all four ICU databases (3–96 h)")
    add("S4b", "coverage_concepts_4db", pd.read_csv(DER / "coverage_4db.csv"),
        "Per-concept patient coverage at 24 h across MIMIC-IV, eICU-CRD, NWICU, and European SICdb (89 concepts)")

    # S5: Landmark eligibility across all 4 databases
    lm4 = pd.concat([pd.read_csv(T / "landmarks.csv"), pd.read_csv(DER / "landmarks_sicdb.csv")], ignore_index=True)
    add("S5", "landmarks_4db", lm4, "Landmark eligibility, in-hospital mortality, and 7-day mortality across all four databases")

    # S6: Search summary & locked hyperparameters (with verified source notes)
    add("S6a", "search_summary", pd.read_csv(T / "search_summary.csv"),
        "Equal-budget Optuna hyperparameter search summary (ObsGNN vs LightGBM-plus)",
        "Optuna MaxTrialsCallback(72, states=(COMPLETE, PRUNED)) excludes 3 failed trials (trial_id 1, 9, 38) plus 1 parallel worker "
        "completing concurrently, yielding 76 total attempts (34 completed + 39 pruned + 3 failed).")
    add("S6b", "hyperparameters", pd.read_csv(T / "supp/S_hyperparams.csv"),
        "Locked model hyperparameters for all architectures",
        "In ObsGraphNet (src/hgnn/models/gnn.py), var_convs, agg_convs, and hist_convs are hard-coded as GATv2Conv; the CLI flag "
        "'conv: transformer' in the shared script applies only to State-node GNN.")

    # S7: Look-back parity
    add("S7", "lookback_parity", pd.read_csv(T / "secondary/parity.csv"),
        "Asymmetric look-back window artefact versus information parity on MIMIC-IV")

    # S8: Fair-window MIMIC-IV internal performance & paired differences
    m8 = pd.read_csv(T / "main/metrics.csv")
    m8["model"] = m8["model"].map(lambda x: MODEL_NAME.get(x, x))
    add("S8a", "mimic_internal_metrics", m8,
        "MIMIC-IV internal discrimination and calibration across all architectures (including LSTM, State-node GNN, SOFA)")
    p8 = pd.read_csv(T / "main/paired_diff.csv")
    p8["ref"] = p8["ref"].map(lambda x: MODEL_NAME.get(x, x))
    p8["vs"] = p8["vs"].map(lambda x: MODEL_NAME.get(x, x))
    add("S8b", "mimic_internal_paired", p8, "Paired AUROC and AUPRC comparisons against LightGBM-plus on MIMIC-IV")

    # S9: Secondary endpoints & MIMIC ICU scores
    add("S9a", "mimic_7d_mortality", pd.read_csv(T / "secondary/outcome7d.csv"),
        "Secondary endpoint: 7-day mortality discrimination on MIMIC-IV")
    add("S9b", "mimic_realtime", pd.read_csv(T / "secondary/realtime.csv"),
        "Real-time arrival sensitivity analysis on MIMIC-IV")
    add("S9c", "mimic_icu_scores", pd.read_csv(T / "scores/auroc.csv").query("setting == 'MIMIC-IV test'"),
        "Comparison with SAPS II, OASIS, and APS III severity scores on MIMIC-IV")

    # S10: Demoted ObsGNN structural controls & ablations
    c10 = pd.read_csv(T / "controls/metrics.csv")
    c10["model"] = c10["model"].map(lambda x: MODEL_NAME.get(x, x))
    add("S10a", "obsgnn_structural_controls", c10,
        "Demoted ObsGNN structural controls (random edges, no variable-interaction edges, State-node GNN) on MIMIC-IV")
    cp10 = pd.read_csv(T / "controls/paired_diff.csv").query("metric == 'auroc'")
    cp10["ref"] = cp10["ref"].map(lambda x: MODEL_NAME.get(x, x))
    cp10["vs"] = cp10["vs"].map(lambda x: MODEL_NAME.get(x, x))
    add("S10b", "obsgnn_controls_paired", cp10, "Paired ΔAUROC comparisons of ObsGNN against structural controls on MIMIC-IV")
    add("S10c", "statenode_gnn_ablations", pd.read_csv(T / "ablation.csv"),
        "State-node GNN (TransformerConv baseline) architectural ablations (concept initialization, edge attributes, history edges, convolution layer, depth)")

    # S11: Measurement-process features across 4 cohorts
    add("S11a", "process_features_4cohorts", pd.read_csv(T / "compute_benchmark/process_features_4cohorts.csv"),
        "Measurement-process feature ablation (LightGBM-plus minus LightGBM-summary) across all four databases and SICdb ward strata")
    add("S11b", "process_shap_breakdown", pd.read_csv(T / "compute_benchmark/process_shap_breakdown.csv"),
        "SHAP feature-type attribution breakdown (value summaries, observation counts, recency, demographics) across four databases")

    # S12 & S13: Unified 3-seed eICU-CRD 159-hospital transport
    add("S12a", "eicu_3seed_pooled", pd.read_csv(T / "transport_3seed/pooled.csv"),
        "Unified 3-seed eICU-CRD (159 held-out hospitals) pooled metrics across all transfer strategies",
        "All strategies (zero-shot, recalibrated, fine-tuned, scratch) use unified 3-seed logit ensembles and hospital-cluster bootstrap CIs.")
    add("S12b", "eicu_3seed_meta_reml", pd.read_csv(T / "transport_3seed/meta_reml.csv"),
        "Unified 3-seed eICU-CRD hospital-level random-effects meta-analysis (REML/HKSJ primary and DerSimonian–Laird sensitivity)")
    add("S13a", "eicu_3seed_paired_models", pd.read_csv(T / "transport_3seed/paired_models.csv"),
        "Unified 3-seed eICU-CRD paired ΔAUROC comparisons between model families")
    add("S13b", "eicu_3seed_paired_strategies", pd.read_csv(T / "transport_3seed/paired_strategies.csv"),
        "Unified 3-seed eICU-CRD paired ΔAUROC comparisons between adaptation strategies (fine-tuned vs zero-shot vs scratch)")
    add("S13c", "eicu_3seed_apache_paired", pd.read_csv(T / "transport_3seed/apache_paired_3seed.csv"),
        "Unified 3-seed paired comparison against hospital-recorded APACHE IVa in held-out eICU-CRD hospitals (24–96 h)")

    # S14: NWICU zero-shot & COVID-19 stratification
    add("S14a", "nwicu_zeroshot_metrics", pd.read_csv(T / "nwicu/metrics.csv"),
        "NWICU zero-shot 6-landmark performance across four model families (3-seed ensembles)")
    add("S14b", "nwicu_zeroshot_paired", pd.read_csv(T / "nwicu/paired.csv"),
        "NWICU zero-shot paired ΔAUROC comparisons between model families")
    add("S14c", "nwicu_covid_stratified", pd.read_csv(T / "covid/metrics.csv"),
        "NWICU stratification by COVID-19 diagnosis (with vs without COVID-19)")

    # S15 & S16: European SICdb zero-shot, SAPS 3, and sensitivity/subgroups
    sc15 = pd.read_csv(T / "sicdb/metrics.csv").drop(columns=["ici", "ici_recal"], errors="ignore")
    cal_sc = pd.read_csv(DER / "ext_calibration.csv").query("cohort == 'sicdb'")[["model", "landmark", "ici_raw", "ici_recal"]]
    sc15 = sc15.merge(cal_sc, on=["model", "landmark"], how="left")
    add("S15a", "sicdb_zeroshot_metrics", sc15,
        "European SICdb zero-shot 6-landmark discrimination and calibration (3-seed ensembles; LOWESS it=0 ICI)")
    add("S15b", "sicdb_zeroshot_paired", pd.read_csv(T / "sicdb/paired.csv"),
        "European SICdb zero-shot paired ΔAUROC comparisons between model families")
    add("S15c", "sicdb_saps3_benchmark", pd.read_csv(T / "sicdb/saps3_paired.csv"),
        "European SICdb paired ΔAUROC comparisons against native SAPS 3 across all 6 landmarks")
    add("S16a", "sicdb_subgroups", pd.read_csv(T / "sicdb/subgroups.csv"),
        "European SICdb sensitivity analyses (admission sepsis, cardiac surgery, perioperative antibiotic prophylaxis, ICU vs IMC wards, age, sex)")
    add("S16b", "sicdb_subgroups_paired", pd.read_csv(T / "sicdb/subgroups_paired.csv"),
        "European SICdb paired ΔAUROC of LightGBM-plus vs ObsGNN and SAPS 3 across all 17 clinical and demographic strata")

    # S17: US cross-cohort subgroups
    add("S17", "us_subgroups", pd.read_csv(T / "subgroups.csv"),
        "Demographic (sex, age, race/ethnicity) and infection-definition subgroup fairness across MIMIC-IV, eICU-CRD, and NWICU")

    # S18 & S19: Counterfactual masking decomposition (NWICU & SICdb, 4 architectures)
    add("S18a", "nwicu_masking_groups", pd.read_csv(T / "missing/groups.csv"),
        "Counterfactual concept-group masking decomposition of NWICU's 16 absent concepts on MIMIC-IV")
    add("S18b", "sicdb_masking_decomposition", pd.read_csv(T / "missing_sicdb/decomposition.csv"),
        "Counterfactual masking decomposition of SICdb's 6 absent concepts (GCS vs non-GCS; all cohort vs general ICU wards CWIN/INBD)")
    add("S19a", "cross_arch_masking_drops", pd.read_csv(T / "phase3_deep_masking/drops_paired.csv"),
        "Cross-architecture counterfactual masking AUROC drops on MIMIC-IV (LightGBM-plus, ObsGNN, GRU-D, STraTS)")
    add("S19b", "cross_arch_masking_shares", pd.read_csv(T / "phase3_deep_masking/share_summary.csv"),
        "Share of observed cross-continental transfer drop explained by schema masking across all four model families")

    # S20 & S21: Symmetric source-subset retraining (4 architectures)
    add("S20a", "symmetric_retrain_metrics", pd.read_csv(T / "symmetric_retrain/metrics.csv"),
        "Four-architecture symmetric zero-target-data source-subset retraining metrics (NWICU 73-concept & SICdb 83-concept)")
    add("S20b", "symmetric_retrain_recovery", pd.read_csv(T / "symmetric_retrain/recovery_paired.csv"),
        "Paired zero-target-data AUROC recovery across all four model families, NWICU, and SICdb sensitivity strata")
    add("S21a", "post_retrain_rankings", pd.read_csv(T / "symmetric_retrain/model_ranking_after_retrain.csv"),
        "Post-retraining cross-architecture model rankings and paired SAPS 3 comparisons")
    add("S21b", "source_cost_pred_recovery", pd.read_csv(T / "symmetric_retrain/mimic_cost_and_pred_recovery.csv"),
        "Source-domain (MIMIC-IV) internal cost and source-predicted recovery of 73-concept and 83-concept retraining")

    # S22, S23, S24: 5-scenario stress test, quantitative drop law, hospital-level audit
    add("S22a", "stress_test_auroc", pd.read_csv(T / "stress_test/stress_auroc.csv"),
        "Five realistic EHR schema-gap stress tests on MIMIC-IV and 159 eICU-CRD hospitals (LightGBM-plus)")
    add("S22b", "stress_test_paired", pd.read_csv(T / "stress_test/stress_paired.csv"),
        "Paired drops and zero-target-data retraining recoveries across the five simulated hospital schema-gap scenarios")
    add("S23a", "schema_law_validation", pd.read_csv(T / "stress_test/law_validation.csv"),
        "Pre-deployment schema-audit law validation dataset (30 simulated eICU + 24 real NWICU/SICdb points)")
    add("S23b", "schema_law_correlations", pd.read_csv(T / "stress_test/law_correlation.csv"),
        "Pearson and Spearman correlations and MAE between source-predicted and target-observed drops and recoveries")
    add("S24", "eicu_hospital_absence_summary", pd.read_csv(T / "missing/hospital_summary.csv"),
        "Hospital-level never-recorded concept audit across individual held-out eICU-CRD hospitals")

    # S25: Unified calibration & DCA summary
    add("S25a", "cross_continental_calibration", pd.read_csv(DER / "ext_calibration.csv"),
        "Unified 3-seed cross-continental calibration: raw zero-shot vs 5-fold OOF logistic recalibration (Brier, intercept, slope, O:E, LOWESS it=0 ICI)")
    dca_sum = pd.read_csv(DER / "ext_dca.csv")
    dca_sum = dca_sum[dca_sum["threshold"].isin([0.05, 0.10, 0.15, 0.20, 0.30, 0.40])].copy()
    add("S25b", "cross_continental_dca", dca_sum,
        "Clinical net benefit (decision curve analysis) at key risk thresholds across MIMIC-IV, eICU-CRD, NWICU, and SICdb")

    # S26: Compute costs & seed stability
    add("S26a", "compute_deployment_costs", pd.read_csv(T / "compute_benchmark/model_costs.csv"),
        "Training time, parameter/tree count, checkpoint size, peak GPU VRAM, and single-patient/batch inference latency")
    sp_all = pd.concat([
        pd.read_csv(T / "main/seed_spread.csv").assign(cohort="MIMIC-IV internal").rename(columns={"auroc_seed_mean": "seed_mean", "auroc_seed_sd": "seed_sd"}),
        pd.read_csv(T / "transport_3seed/seed_spread.csv").query("strategy == 'zero_shot'").assign(cohort="eICU-CRD 159 zero-shot").drop(columns=["strategy"]),
        pd.read_csv(T / "nwicu/seed_spread.csv").assign(cohort="NWICU zero-shot"),
        pd.read_csv(T / "sicdb/seed_spread.csv").assign(cohort="SICdb zero-shot"),
    ], ignore_index=True)
    add("S26b", "seed_stability_4cohorts", sp_all,
        "Three-seed training stability (mean and SD AUROC across random seeds) across all four databases")

    return cat


def main():
    m_cat = [build_table1(), build_table2(), build_table3()]
    s_cat = build_supplemental()
    idx_lines = [
        "# iScience (Cell Press) v2 Master Table Index",
        "",
        "> **Table Suite Verified**: All 3 main tables and 50 supplemental tables built from unified 3-seed cross-continental outputs; "
        "`ObsGNN` structural controls & `State-node GNN` demoted to Table S10; all external metrics unified to 3-seed ensembles; "
        "LOWESS ICI corrected to Austin & Steyerberg (`it=0`).",
        "",
        "## Main Tables (Tables 1–3)",
        "",
        "| Table | File | Rows | Title |",
        "| --- | --- | ---: | --- |",
    ]
    for i, r in enumerate(m_cat, 1):
        idx_lines.append(f"| Table {i} | `{r['file']}` | {r['rows']} | {r['title']} |")
    idx_lines += [
        "",
        "## Supplemental Tables (Tables S1–S26)",
        "",
        "| Table | File | Rows | Title |",
        "| --- | --- | ---: | --- |",
    ]
    for r in s_cat:
        idx_lines.append(f"| {r['table']} | `{r['file']}` | {r['rows']} | {r['title']} |")
    (TV2 / "TABLES_INDEX.md").write_text("\n".join(idx_lines) + "\n", encoding="utf-8")
    print(f"Built {len(m_cat)} main tables and {len(s_cat)} supplemental tables in {TV2}")


if __name__ == "__main__":
    main()
