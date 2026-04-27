#!/usr/bin/env python3
"""Build the data dictionary by replaying derive_features.py transforms.

Reads the raw CSV, applies each transform stage while recording metadata
in a DataDictionary, then saves the result.  This must stay in sync with
scripts/derive_features.py — both scripts share the same transform functions.

Usage:
    python scripts/build_data_dictionary.py [--raw data/lifeline.csv] \
        [--excel data/data_dictionary.xlsx] [--outdir data]

Outputs:
    {outdir}/data_dictionary.csv
    {outdir}/data_dictionary_etl.xlsx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lifeline.data.dictionary import DataDictionary
import importlib.util
import sys

# Import derive_features from sibling script without requiring scripts/ to be a package.
_spec = importlib.util.spec_from_file_location(
    "derive_features", Path(__file__).with_name("derive_features.py"))
_mod = importlib.util.module_from_spec(_spec)
sys.modules["derive_features"] = _mod
_spec.loader.exec_module(_mod)

correct_types = _mod.correct_types
recode_values = _mod.recode_values
parse_age = _mod.parse_age
derive_time_features = _mod.derive_time_features
derive_clinical_bins = _mod.derive_clinical_bins
derive_organ_flags = _mod.derive_organ_flags
derive_demographic_bins = _mod.derive_demographic_bins
derive_composites = _mod.derive_composites

# ── Column-level metadata (business meaning, format, etc.) ───────────────

RAW_METADATA: dict[str, dict] = {
    "case_id": {
        "business_meaning": "Unique identifier for each organ donation case",
        "data_type_format": "String (hashed)",
        "allowed_values": "Unique identifier for each organ donation case",
        "role_in_modeling": "Identifier - not used as a feature",
        "quality_notes": "None. Unique identifier with no null values.",
        "update_frequency": "Static",
    },
    "report_date": {
        "business_meaning": "Date and time of death. The same as death_date_time except with no missing values.",
        "data_type_format": "Originally a string, but converted to datetime.",
        "allowed_values": "datetime object",
        "role_in_modeling": "Will be combined with `admission_date_time` to calculate `time_to_death_hrs`.",
        "update_frequency": "Static",
    },
    "admission_date_time": {
        "business_meaning": "When the patient was admitted to the hospital.",
        "data_type_format": "Originally a string, but converted to datetime.",
        "allowed_values": "datetime object",
        "role_in_modeling": "Used with `report_date` to calculate `time_to_death_hrs` and with `extubation_date_time` to calculate `time_to_extubation_hrs`.",
        "update_frequency": "Static",
    },
    "clinical_trigger_met_on": {
        "business_meaning": "??",
        "data_type_format": "Originally a string, but converted to datetime.",
        "allowed_values": "datetime object",
        "update_frequency": "Static",
    },
    "extubation_date_time": {
        "business_meaning": "The date and time the patient was extubated.",
        "data_type_format": "Originally a string, but converted to datetime.",
        "allowed_values": "datetime object",
        "role_in_modeling": "Will be combined with `admission_date_time` to calculate `time_to_extubation_hrs`.",
        "update_frequency": "Static",
    },
    "death_date_time": {
        "business_meaning": "The same as report_date except with missing values.",
        "data_type_format": "Originally a string, but converted to datetime.",
        "allowed_values": "datetime object",
        "role_in_modeling": "Pending missingness evaluation. For now, defer to `report_date`",
        "quality_notes": "73 missing values. Defer to report_date for missing values. Need to understand missingness",
        "update_frequency": "Static",
    },
    "crossclamp_date_time": {
        "business_meaning": "The time a surgical clamp is placed on a major blood vessel to stop blood flow to the organ. Time marks the start of warm ischemia and organ preservation steps. Same as death_date_time.",
        "data_type_format": "Originally a string, but converted to datetime.",
        "allowed_values": "datetime object",
        "role_in_modeling": "Could be used as a binary feature or flag since it's the same as death_date_time.",
        "quality_notes": "**Need to check to see if this matches with donation.",
        "update_frequency": "Static",
    },
    "authorization_date_time": {
        "business_meaning": "??",
        "data_type_format": "Originally a string, but converted to datetime.",
        "allowed_values": "datetime object",
        "update_frequency": "Static",
    },
    "case_type": {
        "business_meaning": "??",
        "data_type_format": "String.",
        "allowed_values": "DCD; BD",
        "role_in_modeling": "??",
        "quality_notes": "Missing 41%",
        "update_frequency": "Static",
    },
    "approach_type": {
        "business_meaning": "??",
        "data_type_format": "String.",
        "allowed_values": "DCD; BD; Other",
        "role_in_modeling": "??",
        "quality_notes": "Missing 2.5%",
        "update_frequency": "Static",
    },
    "notification_method": {
        "business_meaning": "??",
        "data_type_format": "String.",
        "allowed_values": "Phone; Interface; Portal",
        "role_in_modeling": "??",
        "update_frequency": "Static",
    },
    "hospital_unit": {
        "business_meaning": "Unit/department within hospital patient was admitted to. NEED TO CONFIRM",
        "data_type_format": "Integer",
        "role_in_modeling": "Used for stratification and clustering",
        "update_frequency": "Static",
    },
    "age_value": {
        "business_meaning": "The age of the patient in either years or months",
        "data_type_format": "String.",
        "role_in_modeling": "Include as a covariate",
        "quality_notes": 'Currently a string with a "M" or "Y" denoting month or year. Need to convert to numeric.',
        "update_frequency": "Static",
    },
    "opocauseof_death": {
        "business_meaning": "The Organ Procurment Organization (OPO) death code. Used for referal, eligibility, and reporting",
        "data_type_format": "Coded string.",
        "role_in_modeling": "Strong predictor",
        "update_frequency": "Static",
    },
    "cirumstances_of_death": {
        "business_meaning": "Bins of the circumstances of death",
        "data_type_format": "Coded string.",
        "allowed_values": "Natural causes; Accident/Non-MVA; Suicide; MVA; Homicide; Child Abuse; None of the above",
        "update_frequency": "Static",
    },
    "weight_kgs": {"business_meaning": "Weight of the patient in kilograms", "data_type_format": "Float", "update_frequency": "Static"},
    "height_m": {"business_meaning": "Height of the patient in meters", "data_type_format": "Float", "update_frequency": "Static"},
    "current_cocaine_use": {"business_meaning": "Current cocaine use", "data_type_format": "String", "allowed_values": "Yes; No; Unknown", "quality_notes": 'Should "Unknown" be mapped to missing?', "update_frequency": "Static"},
    "current_other_drug_use": {"business_meaning": "Current other drug use", "data_type_format": "String", "allowed_values": "Yes; No; Unknown", "quality_notes": 'Should "Unknown" be mapped to missing?', "update_frequency": "Static"},
    "current_cigarette_use": {"business_meaning": "Current cigarette use", "data_type_format": "String", "allowed_values": "Yes; No; Unknown", "quality_notes": 'Should "Unknown" be mapped to missing?', "update_frequency": "Static"},
    "current_alcohol_use": {"business_meaning": "Current alcohol use", "data_type_format": "String", "allowed_values": "Yes; No; Unknown", "quality_notes": 'Should "Unknown" be mapped to missing?', "update_frequency": "Static"},
    "bloodinfection": {"business_meaning": "Does the patient have a blood infection", "data_type_format": "Boolean", "allowed_values": "True; False", "update_frequency": "Static"},
    "urineinfection": {"business_meaning": "Does the patient have a urine infection", "data_type_format": "Boolean", "allowed_values": "True; False", "update_frequency": "Static"},
    "lunginfection": {"business_meaning": "Does the patient have a lung infection", "data_type_format": "Boolean", "allowed_values": "True; False", "update_frequency": "Static"},
    "otherinfection": {"business_meaning": "Does the patient have any other infection", "data_type_format": "Boolean", "allowed_values": "True; False", "update_frequency": "Static"},
    "cancer_history": {"data_type_format": "Coded string"},
    "ejection_fraction": {"business_meaning": "LV ejection fraction %. The percentage of blood the left ventricle pumps out with each heartbeat. Normal range is 50-70%. Lower values can suggest weaker heart pumping and heart failure."},
    "sex": {"business_meaning": "Binary sex of the patient", "data_type_format": "Coded string", "allowed_values": "M; F", "update_frequency": "Static"},
    "transplanted_kidney": {"business_meaning": "Number of kidneys transplanted", "data_type_format": "Integer", "update_frequency": "Static"},
    "transplanted_liver": {"business_meaning": "Number of livers transplanted", "data_type_format": "Integer", "update_frequency": "Static"},
    "transplanted_heart": {"business_meaning": "Number of hearts transplanted", "data_type_format": "Integer", "update_frequency": "Static"},
    "transplanted_lung": {"business_meaning": "Number of lungs transplanted", "data_type_format": "Integer", "update_frequency": "Static"},
    "transplanted_pancreas": {"business_meaning": "Number of pancreases transplanted", "data_type_format": "Integer", "update_frequency": "Static"},
    "transplanted_intestine": {"business_meaning": "Number of intestines transplanted", "data_type_format": "Integer", "update_frequency": "Static"},
    "organs_transplanted": {"business_meaning": "Total number of organs transplanted", "data_type_format": "Integer", "update_frequency": "Static"},
}

# ── Transform-stage metadata for derived columns ─────────────────────────

TRANSFORM_METADATA: dict[str, dict[str, dict]] = {
    "age_parsing": {
        "age_at_listing": {
            "business_meaning": "Donor age in years at time of listing.",
            "data_type_format": "Float",
            "allowed_values": "0-120",
        },
    },
    "time_features": {
        "time_to_death_hrs": {"business_meaning": "Hours from hospital admission to death (report_date).", "data_type_format": "Float", "allowed_values": ">= 0", "role_in_modeling": "Candidate survival time outcome."},
        "time_to_extubation_hrs": {"business_meaning": "Hours from hospital admission to extubation.", "data_type_format": "Float", "allowed_values": ">= 0", "role_in_modeling": "Candidate feature for ICU trajectory modeling."},
        "survival_after_extubation_hrs": {"business_meaning": "Hours from extubation to death (report_date).", "data_type_format": "Float", "allowed_values": ">= 0", "role_in_modeling": "Candidate feature for post-extubation survival analysis."},
        "time_to_authorization_hrs": {"business_meaning": "Hours from hospital admission to authorization.", "data_type_format": "Float", "allowed_values": ">= 0", "role_in_modeling": "Process efficiency metric."},
        "time_to_crossclamp_hrs": {"business_meaning": "Hours from hospital admission to cross-clamp.", "data_type_format": "Float", "allowed_values": ">= 0", "role_in_modeling": "Total admission-to-preservation time."},
        "warm_ischemia_time_hrs": {"business_meaning": "Hours from death (report_date) to cross-clamp. Proxy for warm ischemia time.", "data_type_format": "Float", "allowed_values": "Any (verify sign)", "role_in_modeling": "Critical predictor of organ viability.", "quality_notes": "Verify relationship between crossclamp_date_time and death_date_time before use."},
        "warm_ischemia_time_min": {"business_meaning": "Warm ischemia time in minutes (death to cross-clamp).", "data_type_format": "Float", "allowed_values": "Any (verify sign)", "role_in_modeling": "Minute-resolution warm ischemia for finer-grained analysis."},
        "warm_ischemia_occurred": {"business_meaning": "Binary flag: 1 if cross-clamp occurred (crossclamp_date_time is non-null), 0 otherwise.", "data_type_format": "Integer (0/1)", "allowed_values": "0; 1", "role_in_modeling": "Indicates case progressed to organ recovery."},
        "authorization_to_death_hrs": {"business_meaning": "Hours from authorization to death (report_date).", "data_type_format": "Float", "allowed_values": "Any", "role_in_modeling": "Relevant for DCD timing analysis."},
        "clinical_trigger_to_death_hrs": {"business_meaning": "Hours from clinical trigger to death (report_date).", "data_type_format": "Float", "allowed_values": ">= 0", "role_in_modeling": "Referral timing effectiveness (61% missing)."},
        "survival_after_extubation_bucket": {"business_meaning": "Survival after extubation binned into 30-minute intervals.", "data_type_format": "Ordered categorical", "allowed_values": "30-minute interval labels (e.g. 0.0-0.5, 0.5-1.0, ...)", "role_in_modeling": "Ordinal feature for post-extubation survival analysis."},
    },
    "clinical_bins": {
        "bmi_category": {"business_meaning": "WHO BMI category.", "data_type_format": "Ordered categorical", "allowed_values": "Underweight; Normal; Overweight; Obese I; Obese II; Obese III", "role_in_modeling": "Captures non-linear BMI effects on organ quality."},
        "creatinine_flag": {"business_meaning": "Binary flag for elevated serum creatinine (> 1.5 mg/dL).", "data_type_format": "Integer (0/1)", "allowed_values": "0; 1", "role_in_modeling": "Quick kidney injury indicator."},
        "ef_category": {"business_meaning": "Ejection fraction clinical category.", "data_type_format": "Ordered categorical", "allowed_values": "Severely reduced; Moderately reduced; Mildly reduced; Normal", "role_in_modeling": "Heart utilization decision support."},
        "gcs_category": {"business_meaning": "Glasgow Coma Scale severity category.", "data_type_format": "Ordered categorical", "allowed_values": "Severe (3-8); Moderate (9-12); Mild (13-15)", "role_in_modeling": "Standard neurological severity grouping."},
    },
    "organ_flags": {
        "any_organ_transplanted": {"business_meaning": "Binary flag: 1 if at least one organ was transplanted.", "data_type_format": "Integer (0/1)", "allowed_values": "0; 1", "role_in_modeling": "Simplified binary target for transplant outcome."},
        "multi_organ_donor": {"business_meaning": "Binary flag: 1 if more than one organ was transplanted.", "data_type_format": "Integer (0/1)", "allowed_values": "0; 1", "role_in_modeling": "Multi-organ donors may have systematically different profiles."},
        "crossclamp_occurred": {"business_meaning": "Binary flag: 1 if crossclamp_date_time is non-null (case progressed to organ recovery).", "data_type_format": "Integer (0/1)", "allowed_values": "0; 1", "role_in_modeling": "Indicates organ recovery was attempted."},
    },
    "demographic_bins": {
        "age_group": {"business_meaning": "Age group: Pediatric (<18), Young adult (18-39), Middle-aged (40-59), Older (60+).", "data_type_format": "Ordered categorical", "allowed_values": "Pediatric; Young adult; Middle-aged; Older", "role_in_modeling": "Captures non-linear age effects on organ quality."},
    },
    "composites": {
        "any_infection": {"business_meaning": "Binary flag: 1 if any infection site is positive.", "data_type_format": "Integer (0/1)", "allowed_values": "0; 1", "role_in_modeling": "Summary infection burden indicator."},
        "infection_count": {"business_meaning": "Count of positive infection sites (0-4).", "data_type_format": "Integer", "allowed_values": "0-4", "role_in_modeling": "Infection severity measure."},
        "any_current_substance_use": {"business_meaning": "Binary flag: 1 if any current substance use reported as Yes.", "data_type_format": "Integer (0/1)", "allowed_values": "0; 1", "role_in_modeling": "Summary substance use risk indicator.", "quality_notes": "Unknown values treated as not-Yes; resolve Unknown→missing question first for production."},
    },
}

# ── derived_from mappings ─────────────────────────────────────────────────

DERIVED_FROM: dict[str, dict[str, list[str]]] = {
    "age_parsing": {"age_at_listing": ["age_value"]},
    "time_features": {
        "time_to_death_hrs": ["report_date", "admission_date_time"],
        "time_to_extubation_hrs": ["extubation_date_time", "admission_date_time"],
        "survival_after_extubation_hrs": ["report_date", "extubation_date_time"],
        "time_to_authorization_hrs": ["authorization_date_time", "admission_date_time"],
        "time_to_crossclamp_hrs": ["crossclamp_date_time", "admission_date_time"],
        "warm_ischemia_time_hrs": ["crossclamp_date_time", "report_date"],
        "warm_ischemia_time_min": ["warm_ischemia_time_hrs"],
        "warm_ischemia_occurred": ["crossclamp_date_time"],
        "authorization_to_death_hrs": ["report_date", "authorization_date_time"],
        "clinical_trigger_to_death_hrs": ["report_date", "clinical_trigger_met_on"],
        "survival_after_extubation_bucket": ["survival_after_extubation_hrs"],
    },
    "clinical_bins": {
        "bmi_category": ["bmi"],
        "creatinine_flag": ["serum_creatinine"],
        "ef_category": ["ejection_fraction"],
        "gcs_category": ["gcs_at_time_of_referral"],
    },
    "organ_flags": {
        "any_organ_transplanted": ["organs_transplanted"],
        "multi_organ_donor": ["organs_transplanted"],
        "crossclamp_occurred": ["crossclamp_date_time"],
    },
    "demographic_bins": {"age_group": ["age_at_listing"]},
    "composites": {
        "any_infection": ["bloodinfection", "urineinfection", "lunginfection", "otherinfection"],
        "infection_count": ["bloodinfection", "urineinfection", "lunginfection", "otherinfection"],
        "any_current_substance_use": ["current_cocaine_use", "current_other_drug_use", "current_cigarette_use", "current_alcohol_use"],
    },
}

# ── Group assignments ─────────────────────────────────────────────────────

GROUPS: dict[str, str] = {
    "case_id": "admin", "hospital": "admin", "hospital_unit": "admin",
    "notification_method": "admin", "case_type": "admin", "approach_type": "admin",
    "report_date": "datetime", "admission_date_time": "datetime",
    "clinical_trigger_met_on": "datetime", "extubation_date_time": "datetime",
    "death_date_time": "datetime", "crossclamp_date_time": "datetime",
    "authorization_date_time": "datetime",
    "time_to_death_hrs": "time_derived", "time_to_extubation_hrs": "time_derived",
    "survival_after_extubation_hrs": "time_derived",
    "time_to_authorization_hrs": "time_derived", "time_to_crossclamp_hrs": "time_derived",
    "warm_ischemia_time_hrs": "time_derived", "warm_ischemia_time_min": "time_derived",
    "warm_ischemia_occurred": "time_derived",
    "authorization_to_death_hrs": "time_derived",
    "clinical_trigger_to_death_hrs": "time_derived",
    "survival_after_extubation_bucket": "time_derived",
    "age_value": "demographics", "age_at_listing": "demographics",
    "age_group": "demographics", "sex": "demographics",
    "race": "demographics", "ethnicity": "demographics",
    "weight_kgs": "anthropometrics", "height_m": "anthropometrics",
    "bmi": "anthropometrics", "bmi_category": "anthropometrics",
    "opocauseof_death": "cause_of_death", "unoscauseofdeath": "cause_of_death",
    "mechanism_of_death": "cause_of_death", "cirumstances_of_death": "cause_of_death",
    "admission_diagnosis": "cause_of_death",
    "mi_history": "cardiac", "ejection_fraction": "cardiac", "ef_category": "cardiac",
    "macrosteatosis": "organ_assessment",
    "left_glomerular_sclerosis": "organ_assessment",
    "right_glomerular_sclerosis": "organ_assessment",
    "protein_in_urine": "labs", "lung_po2": "labs",
    "serum_creatinine": "labs", "creatinine_flag": "labs", "blood_type": "labs",
    "diabetes_history": "medical_history", "insulin_dependence": "medical_history",
    "cancer_history": "medical_history",
    "bloodinfection": "infection", "urineinfection": "infection",
    "lunginfection": "infection", "otherinfection": "infection",
    "any_infection": "infection", "infection_count": "infection",
    "current_cocaine_use": "substance_use", "current_other_drug_use": "substance_use",
    "former_drug_usecigarette_cocaine_other": "substance_use",
    "current_cigarette_use": "substance_use", "current_alcohol_use": "substance_use",
    "any_current_substance_use": "substance_use",
    "gcs_at_time_of_referral": "neurological", "gcs_category": "neurological",
    "organ_outcome": "outcome", "organ_outcome_detail": "outcome",
    "transplanted_kidney": "transplant_counts", "transplanted_liver": "transplant_counts",
    "transplanted_heart": "transplant_counts", "transplanted_lung": "transplant_counts",
    "transplanted_pancreas": "transplant_counts", "transplanted_intestine": "transplant_counts",
    "organs_transplanted": "transplant_counts",
    "any_organ_transplanted": "transplant_counts", "multi_organ_donor": "transplant_counts",
    "crossclamp_occurred": "transplant_counts",
}


# ── Build pipeline ────────────────────────────────────────────────────────

def _record(dd: DataDictionary, stage: str, desc: str, df: pd.DataFrame,
            columns_added: list[str] | None = None,
            columns_modified: list[str] | None = None) -> None:
    """Helper to record a transform with its metadata and derived_from."""
    dd.record_transform(
        stage=stage, description=desc, df_after=df,
        columns_added=columns_added, columns_modified=columns_modified,
        derived_from=DERIVED_FROM.get(stage),
        metadata=TRANSFORM_METADATA.get(stage),
    )


def build(raw_path: str, excel_path: str | None, outdir: str) -> None:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(raw_path)
    print(f"Loaded {len(df_raw)} rows from {raw_path}")

    # 1. Init from raw
    dd = DataDictionary.from_dataframe(df_raw, stage="raw")

    # 2. Merge external definitions
    if excel_path and Path(excel_path).exists():
        ext = pd.read_excel(excel_path)
        dd.merge_definitions(ext, name_col="Field Name")

    # 3. Apply raw-column metadata
    for col, meta in RAW_METADATA.items():
        if col in dd._meta:
            dd.update_metadata(col, **meta)

    # 4. Replay transforms (same order as derive_features.py)
    df = correct_types(df_raw.copy())
    _record(dd, "type_correction",
            "DataTypeCorrector: auto-converted date strings and numeric strings.", df)

    df = recode_values(df)
    _record(dd, "initial_review",
            "Mapped coded values to readable labels (N→No, Y→Yes, etc.); "
            "infections 0→False/1→True; sex M→1/F→0; insulin_dependence to ordered categorical.", df,
            columns_modified=["mi_history", "current_cigarette_use", "current_alcohol_use",
                              "bloodinfection", "urineinfection", "lunginfection", "otherinfection",
                              "sex", "insulin_dependence"])

    df = parse_age(df)
    _record(dd, "age_parsing",
            'Parsed age_value string ("62 Y", "3 M") into numeric age_at_listing (years).', df,
            columns_added=["age_at_listing"])

    df = derive_time_features(df)
    time_cols = [c for c in df.columns if c in TRANSFORM_METADATA.get("time_features", {})]
    _record(dd, "time_features",
            "Derived time-delta features and warm ischemia flag from datetime columns.", df,
            columns_added=time_cols)

    df = derive_clinical_bins(df)
    clin_cols = list(TRANSFORM_METADATA.get("clinical_bins", {}).keys())
    _record(dd, "clinical_bins",
            "Binned BMI, ejection fraction, GCS into clinical categories; flagged elevated creatinine.", df,
            columns_added=[c for c in clin_cols if c in df.columns])

    df = derive_organ_flags(df)
    organ_cols = list(TRANSFORM_METADATA.get("organ_flags", {}).keys())
    _record(dd, "organ_flags",
            "Derived binary organ/outcome flags from transplant counts and crossclamp datetime.", df,
            columns_added=[c for c in organ_cols if c in df.columns])

    df = derive_demographic_bins(df)
    _record(dd, "demographic_bins",
            "Binned age_at_listing into clinically relevant age groups.", df,
            columns_added=["age_group"] if "age_group" in df.columns else [])

    df = derive_composites(df)
    comp_cols = list(TRANSFORM_METADATA.get("composites", {}).keys())
    _record(dd, "composites",
            "Derived infection and substance use composite features.", df,
            columns_added=[c for c in comp_cols if c in df.columns])

    # 5. Group assignments
    for col, group in GROUPS.items():
        if col in dd._meta:
            dd.update_metadata(col, group=group)

    # 6. Save
    dd.to_dataframe().to_csv(out / "data_dictionary.csv")
    dd.save(out / "data_dictionary_etl.xlsx")
    print(f"Data dictionary: {len(dd)} columns, {len(dd.get_transform_log())} transforms")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/lifeline.csv")
    parser.add_argument("--excel", default="data/data_dictionary.xlsx")
    parser.add_argument("--outdir", default="data")
    args = parser.parse_args()
    build(args.raw, args.excel, args.outdir)


if __name__ == "__main__":
    main()
