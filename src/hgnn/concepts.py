"""Clinical concept dictionary for MIMIC-IV items.

Item -> concept mapping rules (applied in this order):
  1. Only physiological measurement sources are eligible:
       labevents with fluid == 'Blood' (chemistry, hematology, blood gas);
       chartevents in physiological categories (vital signs, respiratory, hemodynamics, labs, neurological,
       sedation scales).
  2. Administrative / device-setting / alarm items are excluded by label pattern.
  3. Synonymous labels are merged into one concept (SYNONYMS), with unit conversion where needed (UNIT_FIX).
  4. Concepts are kept if observed in >= MIN_PATIENT_FRAC of training patients (frequency filter in step 05).
"""
import re

CHART_CATEGORIES = {"Routine Vital Signs", "Respiratory", "Hemodynamics", "Labs", "Neurological",
                    "Pain/Sedation"}
LAB_FLUIDS = {"Blood"}

EXCLUDE_PATTERNS = [
    r"alarm", r"\bparameters checked\b", r"\bsetting", r"\bset\b", r"\blimit", r"\bthreshold", r"\bgoal",
    r"\bcuff pressure\b", r"\bzero", r"calibrat", r"\bpain\b", r"\bcpot\b", r"\bbraden\b", r"\bheight\b",
    r"\bweight\b", r"\bmark\b", r"\bsize\b", r"\btank\b", r"\bdesat\b", r"\bp high\b", r"\bp low\b",
    r"\bt high\b", r"\bt low\b", r"\bapnea\b", r"\bintellivent\b", r"\bvent type\b", r"\bmode\b",
    r"\bcam-icu\b", r"\bpupil", r"\bestimated gfr\b", r"\beag\b", r"\bqc\b", r"\bspecimen\b", r"\bcomments?\b",
    r"\bhours?\b", r"\bdays?\b", r"\bcycle", r"\bfrequency\b", r"\bsex\b", r"\bpca\b", r"\bepidural\b",
    r"\bgcs - total\b",  # GCS components are kept; MIMIC-IV has almost no charted total
    r"\bvolume \(set\)", r"\bnif\b", r"\bnegative insp", r"\bcompliance\b", r"\bresistance\b",
    r"\bpinsp\b", r"\bfspn\b", r"\bvti\b", r"\bpaw high\b", r"\bpcv level\b", r"\brcexp\b",
    r"\binspiratory time\b", r"\binspiratory ratio\b", r"\bexpiratory ratio\b", r"\bpminimum\b",
    r"\bhemodialysis\b", r"\bdialysate\b", r"\breplacement rate\b", r"\bultrafiltrate\b",
    # specimen-quality indices, device/process items, urine dipstick (reviewed 2026-10-02)
    r"^arch-1$", r"^hpe\d", r"^stx\d", r"^[hil]$", r"arctic sun", r"/ma$", r"cuff volume", r"\bett\b",
    r"suction", r"trach care", r"\bmdi\b", r"^par-", r"bis index", r"ventilator type", r"required o2",
    r"dipstick", r"\(urine\)",
]
_EXCL = re.compile("|".join(EXCLUDE_PATTERNS), flags=re.I)

# raw label (lower-cased, stripped) -> concept name
SYNONYMS = {
    # vital signs
    "heart rate": "Heart rate",
    "respiratory rate": "Respiratory rate", "respiratory rate (total)": "Respiratory rate",
    "respiratory rate (spontaneous)": "Respiratory rate",
    "o2 saturation pulseoxymetry": "SpO2",
    "temperature celsius": "Temperature", "temperature fahrenheit": "Temperature",
    "blood temperature cco (c)": "Temperature",
    "non invasive blood pressure systolic": "Systolic BP", "arterial blood pressure systolic": "Systolic BP",
    "art bp systolic": "Systolic BP",
    "non invasive blood pressure diastolic": "Diastolic BP", "arterial blood pressure diastolic": "Diastolic BP",
    "art bp diastolic": "Diastolic BP",
    "non invasive blood pressure mean": "Mean arterial pressure",
    "arterial blood pressure mean": "Mean arterial pressure", "art bp mean": "Mean arterial pressure",
    "central venous pressure": "Central venous pressure",
    "gcs - eye opening": "GCS eye", "gcs - motor response": "GCS motor", "gcs - verbal response": "GCS verbal",
    "richmond-ras scale": "RASS",
    "inspired o2 fraction": "FiO2", "o2 flow": "O2 flow", "peep set": "PEEP", "total peep level": "PEEP",
    "tidal volume (observed)": "Tidal volume", "minute volume": "Minute volume",
    "peak insp. pressure": "Peak inspiratory pressure", "mean airway pressure": "Mean airway pressure",
    "plateau pressure": "Plateau pressure",
    # chart-side copies of labs
    "glucose finger stick (range 70-100)": "Glucose", "glucose (serum)": "Glucose",
    "glucose (whole blood)": "Glucose", "sodium (serum)": "Sodium", "sodium (whole blood)": "Sodium",
    "potassium (serum)": "Potassium", "potassium (whole blood)": "Potassium",
    "chloride (serum)": "Chloride", "chloride (whole blood)": "Chloride",
    "creatinine (serum)": "Creatinine", "bun": "Blood urea nitrogen", "hco3 (serum)": "Bicarbonate",
    "hemoglobin": "Hemoglobin", "hematocrit (serum)": "Hematocrit", "hematocrit (whole blood - calc)": "Hematocrit",
    "platelet count": "Platelets", "wbc": "WBC", "inr": "INR", "prothrombin time": "PT", "ptt": "PTT",
    "lactic acid": "Lactate", "arterial base excess": "Base excess", "arterial o2 pressure": "PaO2",
    "arterial co2 pressure": "PaCO2", "ph (arterial)": "pH arterial", "ph (venous)": "pH venous",
    "ionized calcium": "Ionized calcium", "magnesium": "Magnesium", "phosphorous": "Phosphate",
    "calcium non-ionized": "Calcium total", "anion gap": "Anion gap", "albumin": "Albumin",
    "alt": "ALT", "ast": "AST", "alkaline phosphate": "Alkaline phosphatase", "total bilirubin": "Total bilirubin",
    "direct bilirubin": "Direct bilirubin", "ld (ldh)": "LDH", "fibrinogen": "Fibrinogen",
    "troponin-t": "Troponin T", "ck (cpk)": "Creatine kinase", "lipase": "Lipase", "amylase": "Amylase",
    "differential-neuts": "Neutrophils %", "differential-lymphs": "Lymphocytes %",
    "differential-monos": "Monocytes %", "differential-eos": "Eosinophils %", "differential-basos": "Basophils %",
    "differential-bands": "Bands %",
    # lab-side labels
    "glucose": "Glucose", "sodium": "Sodium", "potassium": "Potassium", "chloride": "Chloride",
    "creatinine": "Creatinine", "urea nitrogen": "Blood urea nitrogen", "bicarbonate": "Bicarbonate",
    "hematocrit": "Hematocrit", "white blood cells": "WBC", "wbc count": "WBC", "inr(pt)": "INR", "pt": "PT",
    "lactate": "Lactate", "base excess": "Base excess", "po2": "PaO2", "pco2": "PaCO2", "ph": "pH arterial",
    "free calcium": "Ionized calcium", "phosphate": "Phosphate", "calcium, total": "Calcium total",
    "alanine aminotransferase (alt)": "ALT", "asparate aminotransferase (ast)": "AST",
    "alkaline phosphatase": "Alkaline phosphatase", "bilirubin, total": "Total bilirubin",
    "bilirubin, direct": "Direct bilirubin", "lactate dehydrogenase (ld)": "LDH", "troponin t": "Troponin T",
    "creatine kinase (ck)": "Creatine kinase", "neutrophils": "Neutrophils %", "lymphocytes": "Lymphocytes %",
    "monocytes": "Monocytes %", "eosinophils": "Eosinophils %", "basophils": "Basophils %", "bands": "Bands %",
    "red blood cells": "RBC", "rdw": "RDW", "mch": "MCH", "mchc": "MCHC", "mcv": "MCV",
    "calculated total co2": "Total CO2", "oxygen saturation": "SaO2", "c-reactive protein": "CRP",
    # duplicates merged after manual review of the frequency-filtered item list
    "vancomycin": "Vancomycin level", "vancomycin (random)": "Vancomycin level",
    "vancomycin (trough)": "Vancomycin level", "phenytoin (dilantin)": "Phenytoin", "phenytoin": "Phenytoin",
    "fk506": "Tacrolimus", "tacrofk": "Tacrolimus", "triglyceride": "Triglycerides", "triglycerides": "Triglycerides",
    "sed rate": "ESR", "sedimentation rate": "ESR", "c reactive protein (crp)": "CRP",
    "cholesterol": "Total cholesterol", "cholesterol, total": "Total cholesterol",
    "hdl": "HDL cholesterol", "cholesterol, hdl": "HDL cholesterol",
    "ldl calculated": "LDL cholesterol", "cholesterol, ldl, calculated": "LDL cholesterol",
    "total protein": "Total protein", "protein, total": "Total protein",
    "serum osmolality": "Serum osmolality", "osmolality, measured": "Serum osmolality",
    "absolute count - basos": "Basophils abs", "absolute basophil count": "Basophils abs",
    "absolute count - eos": "Eosinophils abs", "absolute eosinophil count": "Eosinophils abs",
    "absolute count - lymphs": "Lymphocytes abs", "absolute lymphocyte count": "Lymphocytes abs",
    "absolute count - monos": "Monocytes abs", "absolute monocyte count": "Monocytes abs",
    "absolute count - neuts": "Neutrophils abs", "absolute neutrophil count": "Neutrophils abs",
    "ck-mb": "CK-MB", "creatine kinase, mb isoenzyme": "CK-MB", "ck-mb index": "CK-MB index",
    "ck-mb fraction (%)": "CK-MB index", "immature granulocytes": "Immature granulocytes",
    "differential - immature granulocytes": "Immature granulocytes", "atypical lymphocytes": "Atypical lymphocytes",
    "differential-atyps": "Atypical lymphocytes", "fibrinogen, functional": "Fibrinogen",
    "tidal volume": "Tidal volume", "manual blood pressure systolic left": "Systolic BP",
    "manual blood pressure systolic right": "Systolic BP", "manual blood pressure diastolic left": "Diastolic BP",
    "manual blood pressure diastolic right": "Diastolic BP", "chloride, whole blood": "Chloride",
    "sodium, whole blood": "Sodium", "potassium, whole blood": "Potassium", "creatinine (whole blood)": "Creatinine",
    "creatinine, whole blood": "Creatinine", "hematocrit, calculated": "Hematocrit",
    "arterial o2 saturation": "SaO2", "tco2 (calc) arterial": "Total CO2",
    "brain natiuretic peptide (bnp)": "BNP",
}

# concept -> {raw label: function converting raw value to the concept's canonical unit}
UNIT_FIX = {
    "temperature fahrenheit": lambda v: (v - 32.0) * 5.0 / 9.0,
}

# labs measured on venous/other samples in MIMIC are distinguished by the specimen-type item, not the label;
# blood-gas items whose specimen is unknown keep the arterial name (the vast majority are arterial in ICU).


def concept_for(label: str, src: str, category: str, fluid: str):
    """Return the concept name for a raw item, or None if the item is not a physiological measurement."""
    if not isinstance(label, str):
        return None
    if src == "lab" and fluid not in LAB_FLUIDS:
        return None
    if src == "chart" and category not in CHART_CATEGORIES:
        return None
    lab = label.strip().lower()
    if _EXCL.search(lab):
        return None
    return SYNONYMS.get(lab, label.strip())
