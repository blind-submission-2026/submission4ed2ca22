"""eICU-CRD label -> MIMIC-IV concept mapping with unit harmonization.

Each entry: (src, eICU label) -> (concept, conversion). Conversions bring eICU values to the canonical unit of
the MIMIC concept. Ambiguous-unit labels are converted per value using physiological ranges (documented
inline). Labels absent from this table are not mapped (reported as unmapped in the alignment audit).
Every mapping is checked in step 08 by comparing the converted eICU distribution with MIMIC-IV.
"""
import numpy as np


def _f_to_c_if_needed(v):
    # temperature recorded in Fahrenheit in some hospitals: values above 50 cannot be Celsius
    return np.where(v > 50, (v - 32.0) * 5.0 / 9.0, v)


def _ionized_ca(v):
    # mmol/L (MIMIC) vs mg/dL (some eICU hospitals); values > 2.5 cannot be mmol/L
    return np.where(v > 2.5, v / 4.008, v)


def _fio2_percent(v):
    # FiO2 stored as fraction (<= 1) or percent; values in (1, 21) are not valid FiO2 and are dropped
    v = np.where(v <= 1.0, v * 100.0, v)
    return np.where(v < 21, np.nan, v)


ident = None

MAP = {
    # vital signs
    ("vital", "heartrate"): ("Heart rate", ident),
    ("vital", "respiration"): ("Respiratory rate", ident),
    ("lab", "Respiratory Rate"): ("Respiratory rate", ident),
    ("vital", "sao2"): ("SpO2", ident),
    ("vital", "temperature"): ("Temperature", _f_to_c_if_needed),
    ("lab", "Temperature"): ("Temperature", _f_to_c_if_needed),
    ("vital", "nibp_systolic"): ("Systolic BP", ident),
    ("vital", "systemicsystolic"): ("Systolic BP", ident),
    ("vital", "nibp_diastolic"): ("Diastolic BP", ident),
    ("vital", "systemicdiastolic"): ("Diastolic BP", ident),
    ("vital", "nibp_mean"): ("Mean arterial pressure", ident),
    ("vital", "systemicmean"): ("Mean arterial pressure", ident),
    ("vital", "cvp"): ("Central venous pressure", ident),
    ("gcs", "gcs_eyes"): ("GCS eye", ident),
    ("gcs", "gcs_motor"): ("GCS motor", ident),
    ("gcs", "gcs_verbal"): ("GCS verbal", ident),
    # respiratory support
    ("lab", "FiO2"): ("FiO2", _fio2_percent),
    ("o2", "o2_flow"): ("O2 flow", ident),
    ("lab", "LPM O2"): ("O2 flow", ident),
    ("lab", "PEEP"): ("PEEP", ident),
    ("lab", "TV"): ("Tidal volume", ident),
    ("lab", "Peak Airway/Pressure"): ("Peak inspiratory pressure", ident),
    # blood gas
    ("lab", "pH"): ("pH arterial", ident),
    ("lab", "paO2"): ("PaO2", ident),
    ("lab", "paCO2"): ("PaCO2", ident),
    ("lab", "Base Excess"): ("Base excess", ident),
    ("lab", "Base Deficit"): ("Base excess", lambda v: -v),
    ("lab", "O2 Sat (%)"): ("SaO2", ident),
    ("lab", "Total CO2"): ("Total CO2", ident),
    ("lab", "lactate"): ("Lactate", ident),
    ("lab", "ionized calcium"): ("Ionized calcium", _ionized_ca),
    ("lab", "Methemoglobin"): ("Methemoglobin", ident),
    ("lab", "Carboxyhemoglobin"): ("Carboxyhemoglobin", ident),
    # chemistry
    ("lab", "sodium"): ("Sodium", ident),
    ("lab", "potassium"): ("Potassium", ident),
    ("lab", "chloride"): ("Chloride", ident),
    ("lab", "bicarbonate"): ("Bicarbonate", ident),
    ("lab", "HCO3"): ("Bicarbonate", ident),
    ("lab", "anion gap"): ("Anion gap", ident),
    ("lab", "glucose"): ("Glucose", ident),
    ("lab", "bedside glucose"): ("Glucose", ident),
    ("lab", "BUN"): ("Blood urea nitrogen", ident),
    ("lab", "creatinine"): ("Creatinine", ident),
    ("lab", "calcium"): ("Calcium total", ident),
    ("lab", "magnesium"): ("Magnesium", ident),
    ("lab", "phosphate"): ("Phosphate", ident),
    ("lab", "albumin"): ("Albumin", ident),
    ("lab", "total protein"): ("Total protein", ident),
    ("lab", "AST (SGOT)"): ("AST", ident),
    ("lab", "ALT (SGPT)"): ("ALT", ident),
    ("lab", "alkaline phos."): ("Alkaline phosphatase", ident),
    ("lab", "total bilirubin"): ("Total bilirubin", ident),
    ("lab", "direct bilirubin"): ("Direct bilirubin", ident),
    ("lab", "LDH"): ("LDH", ident),
    ("lab", "CPK"): ("Creatine kinase", ident),
    ("lab", "troponin - T"): ("Troponin T", ident),
    ("lab", "lipase"): ("Lipase", ident),
    ("lab", "amylase"): ("Amylase", ident),
    ("lab", "ammonia"): ("Ammonia", ident),
    ("lab", "triglycerides"): ("Triglycerides", ident),
    # CRP not mapped: eICU hospitals mix mg/dL and mg/L
    ("lab", "Ferritin"): ("Ferritin", ident),
    ("lab", "TSH"): ("Thyroid Stimulating Hormone", ident),
    ("lab", "uric acid"): ("Uric Acid", ident),
    ("lab", "serum osmolality"): ("Serum osmolality", ident),
    # hematology / coagulation
    ("lab", "Hgb"): ("Hemoglobin", ident),
    ("lab", "Hct"): ("Hematocrit", ident),
    ("lab", "WBC x 1000"): ("WBC", ident),
    ("lab", "platelets x 1000"): ("Platelets", ident),
    ("lab", "RBC"): ("RBC", ident),
    ("lab", "MCV"): ("MCV", ident),
    ("lab", "MCH"): ("MCH", ident),
    ("lab", "MCHC"): ("MCHC", ident),
    ("lab", "RDW"): ("RDW", ident),
    ("lab", "-polys"): ("Neutrophils %", ident),
    ("lab", "-lymphs"): ("Lymphocytes %", ident),
    ("lab", "-monos"): ("Monocytes %", ident),
    ("lab", "-eos"): ("Eosinophils %", ident),
    ("lab", "-basos"): ("Basophils %", ident),
    ("lab", "-bands"): ("Bands %", ident),
    ("lab", "PT - INR"): ("INR", ident),
    ("lab", "PT"): ("PT", ident),
    ("lab", "PTT"): ("PTT", ident),
    ("lab", "fibrinogen"): ("Fibrinogen", ident),
    ("lab", "CPK-MB"): ("CK-MB", ident),
    ("lab", "CPK-MB INDEX"): ("CK-MB index", ident),
    # BNP not mapped: the MIMIC-IV "BNP" chart item has NT-proBNP-like values
    ("lab", "total cholesterol"): ("Total cholesterol", ident),
    ("lab", "HDL"): ("HDL cholesterol", ident),
    ("lab", "Vancomycin - trough"): ("Vancomycin level", ident),
    ("lab", "Vancomycin - random"): ("Vancomycin level", ident),
    ("lab", "Fe"): ("Iron", ident),
    ("lab", "TIBC"): ("Iron Binding Capacity, Total", ident),
    ("lab", "transferrin"): ("Transferrin", ident),
    ("lab", "cortisol"): ("Cortisol", ident),
    ("lab", "folate"): ("Folate", ident),
    ("lab", "Vitamin B12"): ("Vitamin B12", ident),
    ("lab", "haptoglobin"): ("Haptoglobin", ident),
    ("lab", "free T4"): ("Thyroxine (T4), Free", ident),
    ("lab", "Digoxin"): ("Digoxin", ident),
    ("lab", "Phenytoin"): ("Phenytoin", ident),
}
