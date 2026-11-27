import os
import pandas as pd
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from typing import Optional

from ..database import get_db
from ..database.models import Dataset, SystemSettings
from ..ml.feature_engineering.features import FeatureEngineer
from ..core.config import DEFAULT_THRESHOLDS

router = APIRouter()

@router.get("/{dataset_id}/analysis")
def get_operating_hours_analysis(
    dataset_id: int,
    machine_id: Optional[str] = Query(None),
    limit: int = Query(200),
    db: Session = Depends(get_db)
):
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset or not os.path.exists(dataset.file_path):
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = pd.read_csv(dataset.file_path)

    cont_col = next((c for c in df.columns if "continuous" in c.lower()), "continuous_operating_hours")
    tot_col = next((c for c in df.columns if "total" in c.lower() and "hour" in c.lower()), "total_operating_hours")
    maint_col = next((c for c in df.columns if "maint" in c.lower()), "hours_since_last_maintenance")
    load_col = next((c for c in df.columns if "load" in c.lower()), "average_load_percentage")
    machine_col = next((c for c in df.columns if "machine" in c.lower()), "machine_id")

    if cont_col not in df.columns:
        raise HTTPException(status_code=400, detail="No continuous operating hours column found in dataset.")

    # Thresholds
    settings = db.query(SystemSettings).filter(SystemSettings.key == "operating_hours_thresholds").first()
    thresholds = settings.value if settings else DEFAULT_THRESHOLDS["operating_hours"]
    cont_warn = thresholds.get("continuous_hours_warning", 12.0)
    cont_high = thresholds.get("continuous_hours_high_risk", 20.0)

    machines = df[machine_col].dropna().unique().tolist() if machine_col in df.columns else []

    filtered_df = df.copy()
    if machine_id and machine_col in filtered_df.columns:
        filtered_df = filtered_df[filtered_df[machine_col].astype(str) == str(machine_id)]

    fe_df = FeatureEngineer.generate_operating_hours_features(filtered_df)

    # General statistics
    avg_cont = float(fe_df[cont_col].mean()) if not fe_df[cont_col].empty else 0
    avg_tot = float(fe_df[tot_col].mean()) if tot_col in fe_df.columns and not fe_df[tot_col].empty else 0
    avg_maint = float(fe_df[maint_col].mean()) if maint_col in fe_df.columns and not fe_df[maint_col].empty else 0
    avg_load = float(fe_df[load_col].mean()) if load_col in fe_df.columns and not fe_df[load_col].empty else 0

    normal_count = int((fe_df[cont_col] < cont_warn).sum())
    warning_count = int(((fe_df[cont_col] >= cont_warn) & (fe_df[cont_col] < cont_high)).sum())
    high_risk_count = int((fe_df[cont_col] >= cont_high).sum())

    # Machine-wise aggregated comparison
    machine_comparison = []
    if machine_col in df.columns:
        for m, m_group in df.groupby(machine_col):
            machine_comparison.append({
                "machine_id": str(m),
                "avg_continuous_hours": round(float(m_group[cont_col].mean()), 2),
                "max_continuous_hours": round(float(m_group[cont_col].max()), 2),
                "avg_total_hours": round(float(m_group[tot_col].mean()), 2) if tot_col in m_group.columns else 0,
                "avg_hours_since_maint": round(float(m_group[maint_col].mean()), 2) if maint_col in m_group.columns else 0,
                "avg_load": round(float(m_group[load_col].mean()), 2) if load_col in m_group.columns else 0,
                "records": len(m_group)
            })

    # Prepare table/chart records
    sample_df = fe_df.head(limit)
    records = []
    for idx, row in sample_df.iterrows():
        c_val = float(row[cont_col]) if pd.notnull(row[cont_col]) else 0
        cond = "Normal" if c_val < cont_warn else ("Warning" if c_val < cont_high else "High Risk")
        records.append({
            "record_id": str(row.get("record_id", idx + 1)),
            "machine_id": str(row.get(machine_col, "M001")),
            "continuous_operating_hours": round(c_val, 2),
            "total_operating_hours": round(float(row.get(tot_col, 0)), 2) if tot_col in row else 0,
            "hours_since_last_maintenance": round(float(row.get(maint_col, 0)), 2) if maint_col in row else 0,
            "average_load_percentage": round(float(row.get(load_col, 0)), 2) if load_col in row else 0,
            "operating_load_exposure": round(float(row.get("operating_load_exposure", 0)), 2),
            "condition": cond
        })

    return {
        "dataset_id": dataset_id,
        "machine_id": machine_id,
        "machines": machines,
        "thresholds": {"warning": cont_warn, "high_risk": cont_high},
        "stats": {
            "avg_continuous_hours": round(avg_cont, 2),
            "avg_total_hours": round(avg_tot, 2),
            "avg_hours_since_maint": round(avg_maint, 2),
            "avg_load_percentage": round(avg_load, 2),
            "condition_distribution": {
                "Normal": normal_count,
                "Warning": warning_count,
                "High Risk": high_risk_count
            }
        },
        "machine_comparison": machine_comparison,
        "records": records
    }
