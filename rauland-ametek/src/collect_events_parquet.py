# src/build_events.py
# -----------------------------------------------------------
# Build a unified long-format events table from ALOTT CSVs.
# Output schema:
#   ['aMRN','aCSN','event_type','start_ts','end_ts','duration_hr','value','code','source']
# -----------------------------------------------------------

from __future__ import annotations
import os
import pandas as pd
from src.config_utils import load_config
# ------------------------ helpers -------------------------

def to_dt(series: pd.Series) -> pd.Series:
    """Coerce to datetime; invalid parses become NaT."""
    return pd.to_datetime(series, errors="coerce")

def first_existing_col(df: pd.DataFrame, candidates) -> str:
    """Return first existing column name from `candidates` or raise."""
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of {candidates} exist. Columns present: {list(df.columns)}")

def load_csv(root: str, name: str, nrows: int | None = None) -> pd.DataFrame:
    """Load CSV by name from a root folder."""
    fpath = os.path.join(root, name)
    return pd.read_csv(fpath, nrows=nrows, low_memory=False)

# ------------------------ core builder --------------------

def build_events_long(data_dir: str) -> pd.DataFrame:
    """
    Build the unified events DataFrame from ALOTT CSVs located in `data_dir`.
    Required files (by name): admission.csv, icu.csv, location.csv, medications.csv, labs.csv, flowsheet.csv
    """
    # Load
    admission  = load_csv(data_dir, "admission.csv")
    icu        = load_csv(data_dir, "icu.csv")
    location   = load_csv(data_dir, "location.csv")
    meds       = load_csv(data_dir, "medications.csv")
    labs       = load_csv(data_dir, "labs.csv")
    flowsheet  = load_csv(data_dir, "flowsheet.csv")

    # Admission backbone
    adm_events = pd.DataFrame({
        "aMRN":      admission.get("aMRN"),
        "aCSN":      admission.get("aCSN"),
        "event_type":"admission",
        "start_ts":  to_dt(admission.get("admsnOffset")),
        "end_ts":    to_dt(admission.get("dischOffset")),
        "value":     admission.get("Primary_Diagnosis"),
        "code":      admission.get("Primary_ICD10"),
        "source":    "admission"
    })

    # ICU
    icu_events = pd.DataFrame({
        "aMRN":      icu.get("aMRN"),
        "aCSN":      icu.get("aCSN"),
        "event_type":"icu",
        "start_ts":  to_dt(icu.get("startOffsetDate")),
        "end_ts":    to_dt(icu.get("endOffsetDate")),
        "value":     icu.get("LOS"),
        "code":      pd.NA,
        "source":    "icu"
    })

    # Location
    loc_events = pd.DataFrame({
        "aMRN":      location.get("aMRN"),
        "aCSN":      location.get("aCSN"),
        "event_type":"location",
        "start_ts":  to_dt(location.get("startOffsetDate")),
        "end_ts":    to_dt(location.get("endOffsetDate")),
        "value":     location.get("LOS"),
        "code":      pd.NA,
        "source":    "location"
    })

    # Medications
    med_events = pd.DataFrame({
        "aMRN":      meds.get("aMRN"),
        "aCSN":      meds.get("aCSN"),
        "event_type":"medication",
        "start_ts":  to_dt(meds.get("startOffsetDate")),
        "end_ts":    to_dt(meds.get("endOffsetDate")),
        "value":     meds.get("MEDICATION"),
        "code":      meds.get("MAR_ACTION"),  # or MAR_ROUTE / ORDERING_MODE if preferred
        "source":    "medications"
    })

    # Labs (prefer resulting_aCSN, fallback ordering_aCSN/aCSN)
    labs = labs.copy()
    acsn_col = first_existing_col(labs, ["resulting_aCSN", "ordering_aCSN", "aCSN"])
    labs.rename(columns={acsn_col: "aCSN"}, inplace=True)

    lab_events = pd.DataFrame({
        "aMRN":      labs.get("aMRN"),
        "aCSN":      labs.get("aCSN"),
        "event_type":"lab",
        "start_ts":  to_dt(labs.get("resultsOffsetDate")),
        "end_ts":    to_dt(labs.get("resultsOffsetDate")),
        "value":     labs.get("ORD_VALUE"),
        "code":      labs.get("DESCRIPTION"),
        "source":    "labs"
    })

    # Flowsheet
    flow_events = pd.DataFrame({
        "aMRN":      flowsheet.get("aMRN"),
        "aCSN":      flowsheet.get("aCSN"),
        "event_type":"flowsheet",
        "start_ts":  to_dt(flowsheet.get("recordedOffsetDate")),
        "end_ts":    to_dt(flowsheet.get("recordedOffsetDate")),
        "value":     flowsheet.get("MEAS_VALUE"),
        "code":      flowsheet.get("flo_meas_name"),
        "source":    "flowsheet"
    })

    # Concat & clean
    events = pd.concat(
        [adm_events, icu_events, loc_events, med_events, lab_events, flow_events],
        ignore_index=True
    )
    events = events.dropna(subset=["start_ts"])
    events = events.sort_values(["aMRN", "start_ts"], kind="mergesort").reset_index(drop=True)
    events["duration_hr"] = (events["end_ts"] - events["start_ts"]).dt.total_seconds() / 3600.0

    # Canonical column order
    events = events[["aMRN","aCSN","event_type","start_ts","end_ts","duration_hr","value","code","source"]]
    return events


# ------------------------ main wrapper ---------------------

def collect_events_parquet(config_path):
    # Load config
    cfg = load_config(config_path)
    
    raw_dir = cfg["paths"]["events_raw_dir"]
    out_path = cfg["paths"]["events_file"]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.isfile(out_path):
        print(f"[skip] {out_path} already exists, skipping creation.")
    else:
        events = build_events_long(raw_dir)
        events.to_parquet(out_path, index=False)
        print(f"Saved unified event timeline to: {out_path}")
        print(f"Total events: {len(events):,}")
        with pd.option_context("display.max_rows", 10, "display.width", 160):
            print(events.head(10).to_string(index=False))


if __name__ == "__main__":
    collect_events_parquet()
