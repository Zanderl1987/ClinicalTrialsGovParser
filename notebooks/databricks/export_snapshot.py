"""Write a slim snapshot of the interventional-trials table for the Databricks notebook.

The full pull (data/trial_stopping/, ~0.9 GB) is gitignored, and Databricks Free Edition can
only reach a short list of trusted domains, so the notebook cannot call clinicaltrials.gov.
It reads this committed snapshot from its Git folder instead.

Input:  data/trial_stopping/trials.parquet  (built by analysis/trial_stopping/build_dataset.py)
Output: notebooks/databricks/snapshot/trials.parquet + snapshot_meta.json

What is dropped, and why:
- sponsor_name is kept only for INDUSTRY sponsors. Other sponsor classes include individual
  investigators listed by personal name.
- The ~270 MeSH flags are cut to broad therapeutic areas plus a few common conditions.
- The point-in-time sponsor-history features are modelling inputs, not registry fields.

Usage (from the repo root):
    C:\\ProgramData\\anaconda3\\python.exe notebooks/databricks/export_snapshot.py
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "data", "trial_stopping", "trials.parquet")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snapshot")

CORE = [
    "nct_id", "overall_status", "why_stopped", "first_submit_date", "start_date",
    "primary_completion_date", "completion_date", "sponsor_name", "sponsor_class",
    "responsible_party", "n_collaborators", "collab_industry", "has_dmc", "fda_drug", "fda_device",
    "phase", "allocation", "intervention_model", "primary_purpose", "masking", "n_arms",
    "n_interventions", "has_placebo_arm", "n_primary_outcomes", "n_secondary_outcomes", "elig_chars",
    "sex", "healthy_volunteers", "min_age_years", "max_age_years", "n_conditions", "site_n",
    "site_n_countries", "site_us", "reg_after_end", "reg_year", "start_year", "reg_lag_days",
]
AREAS = [
    "neoplasms", "cardiovascular_diseases", "nervous_system_diseases", "mental_disorders", "infections",
    "digestive_system_diseases", "respiratory_tract_diseases", "nutritional_and_metabolic_diseases",
    "immune_system_diseases", "musculoskeletal_diseases", "skin_and_connective_tissue_diseases",
    "urogenital_diseases", "eye_diseases", "hemic_and_lymphatic_diseases", "wounds_and_injuries",
    "pain", "covid_19", "hiv_infections", "breast_neoplasms", "lung_neoplasms", "diabetes_mellitus",
    "alzheimer_disease", "obesity", "depression",
]


def main() -> None:
    df = pd.read_parquet(SRC)
    itype = [c for c in df.columns if c.startswith("itype_")]
    mesh = [f"mesh_{a}" for a in AREAS]
    missing = [c for c in CORE + mesh if c not in df.columns]
    if missing:
        raise SystemExit(f"columns missing from {SRC}: {missing}")
    out = df[CORE + itype + mesh].copy()
    out.loc[out["sponsor_class"] != "INDUSTRY", "sponsor_name"] = None
    os.makedirs(OUT, exist_ok=True)
    out.to_parquet(os.path.join(OUT, "trials.parquet"), index=False, compression="zstd",
                   row_group_size=100_000)
    meta = {
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_file_mtime": datetime.fromtimestamp(os.path.getmtime(SRC), timezone.utc).isoformat(timespec="seconds"),
        "rows": len(out),
        "columns": len(out.columns),
    }
    with open(os.path.join(OUT, "snapshot_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    size = os.path.getsize(os.path.join(OUT, "trials.parquet")) / 1e6
    print(f"trials.parquet: {len(out):,} rows x {len(out.columns)} cols, {size:.1f} MB")


if __name__ == "__main__":
    main()
