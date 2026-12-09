"""SICdb (Salzburg Intensive Care Database) -> MIMIC-IV transport-schema mapping, unit harmonization,
systemic antibacterial whitelist, and outcome/timing definitions.

Phase 0 audit baseline (audited directly against localhost:1116/sicdb, 27,350 cases, 21,566 patients, 2013-2021):
  - Time origin: offset = 0 is PDMS case start (which can include preceding OR/anesthesia monitoring);
    `cases.icuoffset` (seconds) is ICU admission time; `cases.timeofstay` (seconds) is ICU discharge time.
    Note: `data_float_h` dataid=3139 (precomputed SOFA) extends to icuoffset + 144 h even after discharge and
    must NEVER be used as an input feature.
  - Weight unit: `cases.weightonadmission` is stored in GRAMS (median 75,000 g = 75 kg); divide by 1,000 for kg.
  - In-hospital mortality:
      `hospitaldischargetype == 3130` ("Sterbefall")
      OR (`dischargestate == 2215` ["verstorben"] AND (`dischargeunit == 2222` ["Pathologie"]
          OR (`offsetofdeath` IS NOT NULL AND `offsetofdeath <= timeofstay + 3600`)))
      OR (`offsetofdeath` IS NOT NULL AND `offsetofdeath <= timeofstay`)
    Note: `offsetofdeath` also records 1-year post-discharge national registry deaths (median ~135 d for
    hospitaldischargetype=3129), so `offsetofdeath IS NOT NULL` alone must NOT be treated as in-hospital death.
  - Transport-schema coverage: 83 of 89 MIMIC-eICU transport concepts are recorded in SICdb.
    Six concepts are truly unrecorded in SICdb:
      1. GCS eye (cid 58)
      2. GCS motor (cid 59)
      3. GCS verbal (cid 60)
      4. Cortisol (cid 42)
      5. Iron Binding Capacity, Total / TIBC (cid 79)
      6. PT in seconds (cid 114) -- Salzburg reports Quick % (237) and INR (3128); labid 598 ("PT (ZL)")
         is Thrombin Time (LOINC 3243-3, Spearman r=0.27 with Anti-Xa heparin vs only 0.30 with INR).

Every mapping and unit conversion below was empirically verified against MIMIC-IV training distributions
and checked for year-by-year stability across 2013-2021 (notably catching a mid-2014 pmol/L -> ng/dL
unit switch in labid 576 Free T4 and a 2013 artifact in dataid 718 expiratory tidal volume).
"""
import numpy as np

# ---------------------------------------------------------------------------
# Unit conversion helpers (target = canonical MIMIC-IV concept unit)
# ---------------------------------------------------------------------------
UREA_TO_BUN = 28.0134 / 60.055  # 0.4664624: Urea (mg/dL) -> BUN (mg/dL)
CA_MMOL_TO_MGDL = 4.0078        # Calcium mmol/L -> mg/dL
MG_MMOL_TO_MGDL = 2.4305        # Magnesium mmol/L -> mg/dL
PHOS_MMOL_TO_MGDL = 3.09738     # Phosphate mmol/L -> mg/dL
NG_L_TO_NG_ML = 0.001           # hs-Troponin T ng/L -> ng/mL
MBAR_TO_CMH2O = 1.0197162       # mbar -> cmH2O
FT4_PMOL_TO_NGDL = 1.0 / 12.87  # Free T4 pmol/L -> ng/dL
WEIGHT_G_TO_KG = 0.001          # cases.weightonadmission (g) -> kg


def _urea_to_bun(v, year=None):
    return v * UREA_TO_BUN


def _ca_mmol_to_mgdl(v, year=None):
    return v * CA_MMOL_TO_MGDL


def _mg_mmol_to_mgdl(v, year=None):
    return v * MG_MMOL_TO_MGDL


def _phos_mmol_to_mgdl(v, year=None):
    return v * PHOS_MMOL_TO_MGDL


def _ngl_to_ngml(v, year=None):
    return v * NG_L_TO_NG_ML


def _mbar_to_cmh2o(v, year=None):
    return v * MBAR_TO_CMH2O


def _fio2_percent(v, year=None):
    v = np.where((v > 0.0) & (v <= 1.0), v * 100.0, v)
    return np.where((v >= 21.0) & (v <= 100.0), v, np.nan)


def _ft4_harmonize(v, year=None):
    """Lab 576 (Freies Thyroxin) switched from pmol/L to ng/dL during 2014 while metadata stayed 'pmol/L'."""
    if year is not None:
        return np.where((year == 2013) | ((year == 2014) & (v > 5.0)), v * FT4_PMOL_TO_NGDL, v)
    return np.where(v > 5.5, v * FT4_PMOL_TO_NGDL, v)


def _tv_valid_ml(v, year=None):
    """Drop <50 mL misrouted L/min readings (esp. 2013 dataid 718) before MIMIC [lo, hi] filtering."""
    return np.where(v >= 50.0, v, np.nan)


IDENT = None

# ---------------------------------------------------------------------------
# Six transport concepts truly unrecorded in SICdb (83 / 89 recorded)
# ---------------------------------------------------------------------------
UNRECORDED_CONCEPTS = {
    "Cortisol": "No cortisol laboratory item exists in sicdb.d_references.",
    "GCS eye": "SICdb does not record GCS (uses RASS 3123 and CAM-ICU 3145 instead).",
    "GCS motor": "SICdb does not record GCS (uses RASS 3123 and CAM-ICU 3145 instead).",
    "GCS verbal": "SICdb does not record GCS (uses RASS 3123 and CAM-ICU 3145 instead).",
    "Iron Binding Capacity, Total": "No TIBC item exists in sicdb.d_references (only Transferrin 384 and TfSat 241).",
    "PT": "Austria/Salzburg reports Quick % (237) and INR (3128), not PT in seconds; labid 598 ('PT (ZL)') is Thrombin Time (LOINC 3243-3).",
}

# ---------------------------------------------------------------------------
# Laboratory mapping: laboratoryid -> (MIMIC transport concept, conversion_fn, conversion_note)
# Explicit exclusions verified in Phase 0:
#   - 598 PT (ZL): Thrombin Time (LOINC 3243-3), NOT Prothrombin Time
#   - 686 Natrium (BGA): SICdb author warning "unreliable sodium sensor. Use Natrium (ZL) [469]"
#   - 681 Temp. (BGA): corrupted scale (p50 = 55.6); use SignalFloat 709 Temperature
#   - 171 Albumin (ZL): electrophoresis % (p50 = 50.2%); use 287 Serum-Albumin (ZL) (g/dL)
#   - 612 CK-MB enzymatisch (ZL): enzymatic U/L; MIMIC CK-MB is mass ng/mL -> use 253
#   - 663/664/665 (T) & 669 BE ecf & 659 O2-Hb: >=98% same-timestamp BGA duplicates of 688/689/687/668/690
#   - 667 HCO3 Std (BGA): capillary BGA; 671 Ca (pH): pH-7.4-corrected Ca
#   - All urine / CSF / body-fluid ("Punktat") / 24h-urine items excluded
# ---------------------------------------------------------------------------
LAB_MAP = {
    # Chemistry & liver
    617: ("ALT", IDENT, "1:1 (U/L -> IU/L)"),
    616: ("AST", IDENT, "1:1 (U/L -> IU/L)"),
    287: ("Albumin", IDENT, "1:1 (g/dl -> g/dL)"),
    609: ("Alkaline phosphatase", IDENT, "1:1 (U/L -> IU/L)"),
    279: ("Ammonia", IDENT, "1:1 (umol/L -> umol/L)"),
    608: ("Amylase", IDENT, "1:1 (U/L -> IU/L)"),
    672: ("Anion gap", IDENT, "1:1 (mmol/L -> mEq/L; BGA Anion Gap 4 = Na+K-Cl-HCO3, LOINC 73581-1)"),
    666: ("Bicarbonate", IDENT, "1:1 (mmol/L -> mEq/L; arterial BGA HCO3)"),
    456: ("Bicarbonate", IDENT, "1:1 (mmol/L -> mEq/L; central lab serum HCO3)"),
    355: ("Blood urea nitrogen", _urea_to_bun, "x 0.46646 (Urea mg/dl -> BUN mg/dL)"),
    253: ("CK-MB", IDENT, "1:1 (ug/L -> ng/mL; mass concentration)"),
    195: ("CK-MB index", IDENT, "1:1 (% -> %; enzymatic CK-MB/CK ratio, LOINC 12189-7)"),
    457: ("Calcium total", _ca_mmol_to_mgdl, "x 4.0078 (mmol/L -> mg/dL)"),
    450: ("Chloride", IDENT, "1:1 (mmol/L -> mEq/L; central lab)"),
    683: ("Chloride", IDENT, "1:1 (mmol/L -> mEq/L; BGA)"),
    611: ("Creatine kinase", IDENT, "1:1 (U/L -> IU/L)"),
    367: ("Creatinine", IDENT, "1:1 (mg/dl -> mg/dL)"),
    368: ("Creatinine", IDENT, "1:1 (mg/dl -> mg/dL; enzymatic)"),
    332: ("Direct bilirubin", IDENT, "1:1 (mg/dl -> mg/dL)"),
    259: ("Ferritin", IDENT, "1:1 (ug/L -> ng/mL)"),
    506: ("Folate", IDENT, "1:1 (ng/ml -> ng/mL)"),
    656: ("Glucose", IDENT, "1:1 (mg/dl -> mg/dL; BGA)"),
    348: ("Glucose", IDENT, "1:1 (mg/dl -> mg/dL; central lab)"),
    350: ("HDL cholesterol", IDENT, "1:1 (mg/dl -> mg/dL)"),
    349: ("Haptoglobin", IDENT, "1:1 (mg/dl -> mg/dL)"),
    655: ("Ionized calcium", IDENT, "1:1 (mmol/L -> mmol/L; BGA; post-filter CRRT <0.57 filtered by MIMIC lo)"),
    452: ("Ionized calcium", IDENT, "1:1 (mmol/L -> mmol/L; central lab)"),
    249: ("Iron", IDENT, "1:1 (ug/dl -> ug/dL)"),
    622: ("LDH", IDENT, "1:1 (U/L -> IU/L)"),
    657: ("Lactate", IDENT, "1:1 (mmol/L -> mmol/L; BGA)"),
    465: ("Lactate", IDENT, "1:1 (mmol/L -> mmol/L; central lab)"),
    623: ("Lipase", IDENT, "1:1 (U/L -> IU/L)"),
    468: ("Magnesium", _mg_mmol_to_mgdl, "x 2.4305 (mmol/L -> mg/dL)"),
    471: ("Phosphate", _phos_mmol_to_mgdl, "x 3.09738 (mmol/L -> mg/dL)"),
    685: ("Potassium", IDENT, "1:1 (mmol/L -> mEq/L; BGA)"),
    463: ("Potassium", IDENT, "1:1 (mmol/L -> mEq/L; central lab)"),
    476: ("Serum osmolality", IDENT, "1:1 (mOsm/kg -> mOsm/kg)"),
    691: ("Serum osmolality", IDENT, "1:1 (mmol/kg -> mOsm/kg)"),
    469: ("Sodium", IDENT, "1:1 (mmol/L -> mEq/L; central lab only; excludes unreliable BGA 686)"),
    479: ("Thyroid Stimulating Hormone", IDENT, "1:1 (mU/L -> uIU/mL)"),
    576: ("Thyroxine (T4), Free", _ft4_harmonize, "/ 12.87 for 2013 & 2014(>5) pmol/L -> ng/dL; 1:1 ng/dL thereafter"),
    333: ("Total bilirubin", IDENT, "1:1 (mg/dl -> mg/dL)"),
    338: ("Total cholesterol", IDENT, "1:1 (mg/dl -> mg/dL)"),
    294: ("Total protein", IDENT, "1:1 (g/dl -> g/dL)"),
    293: ("Total protein", IDENT, "1:1 (g/dl -> g/dL; serum)"),
    384: ("Transferrin", IDENT, "1:1 (mg/dl -> mg/dL)"),
    385: ("Triglycerides", IDENT, "1:1 (mg/dl -> mg/dL)"),
    481: ("Troponin T", _ngl_to_ngml, "x 0.001 (hs-Troponin T ng/L -> ng/mL)"),
    354: ("Uric Acid", IDENT, "1:1 (mg/dl -> mg/dL)"),
    574: ("Vitamin B12", IDENT, "1:1 (pg/ml -> pg/mL)"),
    # Blood gas
    668: ("Base excess", IDENT, "1:1 (mmol/L -> mEq/L; BGA BE(B))"),
    660: ("Carboxyhemoglobin", IDENT, "1:1 (% -> %)"),
    684: ("FiO2", _fio2_percent, "1:1 (% -> %, filter [21, 100]; BGA-entered FiO2)"),
    661: ("Methemoglobin", IDENT, "1:1 (% -> %)"),
    687: ("PaCO2", IDENT, "1:1 (mmHg -> mmHg; arterial BGA)"),
    689: ("PaO2", IDENT, "1:1 (mmHg -> mmHg; arterial BGA)"),
    690: ("SaO2", IDENT, "1:1 (% -> %; measured BGA SO2)"),
    673: ("SaO2", IDENT, "1:1 (% -> %; complementary BGA O2 SAT est, <0.01% timestamp overlap with 690)"),
    670: ("Total CO2", IDENT, "1:1 (mmol/L -> mEq/L; BGA calculated CtCO2)"),
    688: ("pH arterial", IDENT, "1:1 (units -> units; arterial BGA)"),
    # Hematology & coagulation
    240: ("Bands %", IDENT, "1:1 (% -> %; manual diff)"),
    174: ("Basophils %", IDENT, "1:1 (% -> %; automated diff)"),
    175: ("Basophils %", IDENT, "1:1 (% -> %; manual diff)"),
    197: ("Eosinophils %", IDENT, "1:1 (% -> %; automated diff)"),
    198: ("Eosinophils %", IDENT, "1:1 (% -> %; manual diff)"),
    344: ("Fibrinogen", IDENT, "1:1 (mg/dl -> mg/dL; functional Clauss)"),
    345: ("Fibrinogen", IDENT, "1:1 (mg/dl -> mg/dL; immunologic)"),
    217: ("Hematocrit", IDENT, "1:1 (% -> %; central lab)"),
    682: ("Hematocrit", IDENT, "1:1 (% -> %; BGA)"),
    289: ("Hemoglobin", IDENT, "1:1 (g/dl -> g/dL; central lab)"),
    658: ("Hemoglobin", IDENT, "1:1 (g/dl -> g/dL; BGA)"),
    3128: ("INR", IDENT, "1:1 (ratio; left-censored at 1.2 in Salzburg lab)"),
    223: ("Lymphocytes %", IDENT, "1:1 (% -> %; automated diff)"),
    224: ("Lymphocytes %", IDENT, "1:1 (% -> %; manual diff)"),
    566: ("MCH", IDENT, "1:1 (pg -> pg)"),
    290: ("MCHC", IDENT, "1:1 (g/dl -> g/dL)"),
    286: ("MCV", IDENT, "1:1 (fl -> fL)"),
    227: ("Monocytes %", IDENT, "1:1 (% -> %; automated diff)"),
    228: ("Monocytes %", IDENT, "1:1 (% -> %; manual diff)"),
    230: ("Neutrophils %", IDENT, "1:1 (% -> %; automated diff)"),
    231: ("Neutrophils %", IDENT, "1:1 (% -> %; manual diff)"),
    597: ("PTT", IDENT, "1:1 (sec -> sec; aPTT)"),
    314: ("Platelets", IDENT, "1:1 (G/L -> K/uL)"),
    315: ("Platelets", IDENT, "1:1 (G/L -> K/uL; citrate tube)"),
    599: ("RBC", IDENT, "1:1 (T/L -> m/uL)"),
    3119: ("RDW", IDENT, "1:1 (% -> %)"),
    301: ("WBC", IDENT, "1:1 (G/L -> K/uL)"),
    # Therapeutic drug monitoring (rare in Austria for Digoxin/Phenytoin)
    257: ("Digoxin", IDENT, "1:1 (ug/L -> ng/mL; rare in Austria where Digitoxin 256 is preferred)"),
    423: ("Phenytoin", IDENT, "1:1 (mg/L -> ug/mL)"),
    434: ("Vancomycin level", IDENT, "1:1 (mg/L -> ug/mL)"),
}

# ---------------------------------------------------------------------------
# data_float_h mapping: dataid -> (MIMIC transport concept, conversion_fn, priority, conversion_note)
# Lower priority integer wins when multiple channels for the same concept share an exact (caseid, offset),
# preventing 2x-3x artificial measurement-count inflation (e.g., ECG/SpO2/ABP heart rate logged simultaneously).
# Explicit exclusions verified in Phase 0:
#   - 3143 Optiflow Flow (p50=49 L/min): HFNC flow rate (corresponds to MIMIC cid 56 Flow Rate, NOT cid 104 O2 flow)
#   - 2282 RespRate [RespiratorSetting]: ventilator set rate (not measured RR)
#   - 2280 RespRateSpontanous: spontaneous sub-component only
#   - 3139 SOFA [ProcessedFields]: precomputed score extending +144 h past discharge
# ---------------------------------------------------------------------------
FLOAT_MAP = {
    # Vital signs
    707: ("Heart rate", IDENT, 1, "1:1 (/min -> bpm; ECG primary)"),
    708: ("Heart rate", IDENT, 2, "1:1 (/min -> bpm; SpO2 pulse fallback)"),
    724: ("Heart rate", IDENT, 3, "1:1 (/min -> bpm; ABP pulse fallback)"),
    710: ("SpO2", IDENT, 1, "1:1 (% -> %)"),
    709: ("Temperature", IDENT, 1, "1:1 (C -> C; excludes broken BGA 681)"),
    701: ("Systolic BP", IDENT, 1, "1:1 (mmHg -> mmHg; arterial)"),
    704: ("Systolic BP", IDENT, 2, "1:1 (mmHg -> mmHg; non-invasive)"),
    702: ("Diastolic BP", IDENT, 1, "1:1 (mmHg -> mmHg; arterial)"),
    705: ("Diastolic BP", IDENT, 2, "1:1 (mmHg -> mmHg; non-invasive)"),
    703: ("Mean arterial pressure", IDENT, 1, "1:1 (mmHg -> mmHg; arterial)"),
    706: ("Mean arterial pressure", IDENT, 2, "1:1 (mmHg -> mmHg; non-invasive)"),
    2018: ("Central venous pressure", IDENT, 1, "1:1 (mmHg -> mmHg)"),
    719: ("Respiratory rate", IDENT, 1, "1:1 (/min -> insp/min; ventilator measured)"),
    2274: ("Respiratory rate", IDENT, 2, "1:1 (/min -> insp/min; ECG impedance)"),
    # Respiratory support
    2283: ("FiO2", _fio2_percent, 1, "1:1 (% -> %, filter [21, 100]; respirator FiO2)"),
    3142: ("FiO2", _fio2_percent, 2, "1:1 (% -> %, filter [21, 100]; Optiflow HFNC FiO2)"),
    3140: ("FiO2", _fio2_percent, 3, "1:1 (% -> %, filter [21, 100]; Oxyflow O2 %)"),
    3141: ("O2 flow", IDENT, 1, "1:1 (L/min -> L/min; Oxyflow flowmeter; excludes HFNC 3143 Optiflow Flow)"),
    3144: ("O2 flow", IDENT, 2, "1:1 (L/min -> L/min; O2 Flow)"),
    2278: ("PEEP", _mbar_to_cmh2o, 1, "x 1.01972 (mbar -> cmH2O)"),
    715: ("Peak inspiratory pressure", _mbar_to_cmh2o, 1, "x 1.01972 (mbar -> cmH2O)"),
    718: ("Tidal volume", _tv_valid_ml, 1, "1:1 (ml -> mL; expiratory TV >=50 mL, drops 2013 L/min artifact)"),
    717: ("Tidal volume", _tv_valid_ml, 2, "1:1 (ml -> mL; inspiratory TV fallback, clean across 2013-2021)"),
}

# ---------------------------------------------------------------------------
# Exact Systemic Antibacterial Whitelist (40 active Drug IDs audited across all 622 Drug entries)
# Excludes:
#   - False-positive regex traps: 1412 LEVOthyroxin, 1548 Levosimendan, 1416 LevETIRAcetam,
#     1419/1885/1728 Levodopa, 1490 Levomepromazin, 2008 Levocetirizin
#   - Prokinetic low-dose Erythromycin: 1431 Erythromycin (99.9% 100-125 mg IV motilin agonist)
#   - Non-absorbable oral gut agents: 1809 Rifaximin, 1486 Paromomycin
#   - Topical / ophthalmic / otic / irrigation: 1543 Gentamycinsulfat (drops), 1927 Ofloxacin (drops),
#     2146 Rifampicin+NaCl Spuelloesung (Fluid), 1978 Mupirocin, antiseptics (Chlorhexidin/Octenidin/Povidon)
#   - Antifungals (1466 Anidulafungin, 1465 Fluconazol, 1464 Caspofungin, 1579 Voriconazol,
#     1716 Posaconazol, 1856 Micafungin, 1463/1781 Amphotericin B) & Antivirals & Anti-TB (Isoniazid/Pyrazinamid)
#     (consistent with MIMIC-IV mimiciv_derived.antibiotic, eICU, and NWICU antibacterial definitions)
#   - Ambiguous unlisted bucket: 1586 Nicht gelistetes Antiinfektivum (only 21 standalone cases)
# ---------------------------------------------------------------------------
SYSTEMIC_ABX = {
    # Penicillins & Beta-lactam/BLI
    1459: ("Piperacillin/Tazobactam", "beta-lactam/BLI"),
    1460: ("Ampicillin/Sulbactam", "beta-lactam/BLI"),
    1406: ("Amoxicillin/Clavulans", "beta-lactam/BLI"),
    1436: ("Flucloxacillin", "penicillin"),
    1457: ("Ampicillin", "penicillin"),
    1454: ("Penicillin G", "penicillin"),
    # Cephalosporins (1577 Cefuroxim & 1418 Cefazolin flagged for perioperative prophylaxis sensitivity)
    1577: ("Cefuroxim", "cephalosporin_prophylaxis_candidate"),
    1418: ("Cefazolin", "cephalosporin_prophylaxis_candidate"),
    1456: ("Ceftriaxon", "cephalosporin"),
    1439: ("Ceftazidim", "cephalosporin"),
    1421: ("Cefepim", "cephalosporin"),
    1423: ("Cefotaxim", "cephalosporin"),
    # Carbapenems & Monobactam
    1451: ("Meropenem", "carbapenem"),
    1446: ("Imipenem/Cilastin", "carbapenem"),
    1948: ("Ertapenem", "carbapenem"),
    1410: ("Aztreonam", "monobactam"),
    # Glycopeptides, Lipopeptides, Oxazolidinones
    1461: ("Vancomycin", "glycopeptide"),
    1462: ("Linezolid", "oxazolidinone"),
    1813: ("Daptomycin", "lipopeptide"),
    1606: ("Teicoplanin", "glycopeptide"),
    # Fluoroquinolones
    1422: ("Ciprofloxacin", "fluoroquinolone"),
    1458: ("Levofloxacin", "fluoroquinolone"),
    1408: ("Moxifloxacin", "fluoroquinolone"),
    # Lincosamides & Macrolides (excluding prokinetic 1431 Erythromycin)
    1428: ("Clindamycin", "lincosamide"),
    1449: ("Clarithromycin", "macrolide"),
    1913: ("Azithromycin", "macrolide"),
    # Nitroimidazoles
    1401: ("Metronidazol", "nitroimidazole"),
    # Aminoglycosides (systemic only; excludes 1543 eye/ear drops & 1486 Paromomycin)
    1605: ("Gentamycin", "aminoglycoside"),
    1603: ("Amikacin", "aminoglycoside"),
    # Tetracyclines & Glycylcyclines
    1693: ("Tigecyclin", "glycylcycline"),
    1819: ("Doxycyclin monohydrat", "tetracycline"),
    1997: ("Doxycyclin", "tetracycline"),
    # Sulfonamide / Trimethoprim
    1433: ("Trimethoprim/Sulfametoxazol", "sulfonamide/TMP"),
    1795: ("Sulfametoxazol+Trimethoprim", "sulfonamide/TMP"),
    # Other systemic antibacterials
    1455: ("Rifampicin", "ansamycin"),
    1628: ("Fosfomycin", "phosphonic_acid"),
    1925: ("Colistimethat", "polymyxin"),
    1942: ("Colistin", "polymyxin"),
    1924: ("ZzColistin", "polymyxin"),
    1441: ("Fusidins", "fusidic_acid"),
}

SYSTEMIC_ABX_IDS = sorted(SYSTEMIC_ABX.keys())
PROPHYLAXIS_CEPH_IDS = {1577, 1418}  # Cefuroxim, Cefazolin

# Vasopressors / Inotropes for hourly SOFA cardiovascular component (Phase 1)
# Note: Phenylephrine (1593), Ephedrine (1601), Cafedrin-Theodrenalin (1600) are predominantly
# single-dose intraoperative anesthesia pushes; continuous ICU infusions only (issingledose=0) or
# standard SOFA vasopressors (norepinephrine, epinephrine, dopamine, dobutamine, vasopressin).
VASO_MED_IDS = {
    1562: "norepinephrine",
    1502: "epinephrine",
    1618: "dopamine",
    1559: "dobutamine",
    1550: "vasopressin",
}
# Pre-aggregated hourly weight-adjusted rates in data_float_h (unit: g/h/kg; multiply by 1e6/60 for ug/kg/min)
VASO_FLOAT_WEIGHT_IDS = {
    773: "norepinephrine",
    2307: "dobutamine",
}

# Airway / ventilation & urine output IDs for SOFA (Phase 1)
AIRWAY_RANGE_IDS = {720, 3041}  # EndotrachealTube, TrachealCannula in data_range
VENT_FLOAT_IDS = {2278, 715, 718, 717, 2284, 3040}  # PEEP, pPeak, TV, PressureSupport, PressureOverPeep
URINE_FLOAT_ID = 725  # Urine (c), ml

# Cases outcome & metadata reference IDs
HOSP_DEATH_TYPE = 3130      # Sterbefall
ICU_DEATH_STATE = 2215      # verstorben
PATHOLOGY_UNIT = 2222       # Pathologie
SEX_MALE_ID = 735           # male
YES_REF_ID = 740            # Yes (admissionformhassepsis, heartsurgeryadditionaldata)
NO_SURGERY_REF_ID = 3127    # surgicaladmissiontype == No Surgery
ELECTIVE_SURG_REF_ID = 3126 # surgicaladmissiontype == Elective Surgery
URGENT_SURG_REF_ID = 3125   # surgicaladmissiontype == Urgent Surgery
