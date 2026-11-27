import os
import pandas as pd
import numpy as np
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..database import get_db
from ..database.models import Dataset, AnalysisHistory, TrainedModel, PredictionRecord, PredictiveWarning, SystemSettings
from ..core.config import DEFAULT_THRESHOLDS

router = APIRouter()

@router.get("/stats")
def get_dashboard_stats(db: Session = Depends(get_db)):
    datasets = db.query(Dataset).all()
    analyses = db.query(AnalysisHistory).all()
    models = db.query(TrainedModel).all()
    predictions = db.query(PredictionRecord).all()
    warnings = db.query(PredictiveWarning).all()

    total_datasets = len(datasets)
    total_records = sum(d.record_count for d in datasets)
    total_ml_analyses = len(analyses)

    machines_set = set()
    normal_records = 0
    warning_records = 0
    high_risk_records = 0
    anomalies_detected = 0

    all_temperatures = []
    all_operating_hours = []

    # Inspect all uploaded datasets to compute ground-truth distributions
    for d in datasets:
        if os.path.exists(d.file_path):
            try:
                df = pd.read_csv(d.file_path)
                # Count machines
                mach_col = next((c for c in df.columns if "machine" in c.lower()), None)
                if mach_col and mach_col in df.columns:
                    machines_set.update(df[mach_col].dropna().astype(str).unique())

                # Temperature collection
                t_col = next((c for c in df.columns if "temp" in c.lower() and "ambient" not in c.lower()), None)
                if t_col and t_col in df.columns:
                    all_temperatures.extend(df[t_col].dropna().tolist())

                # Operating hours collection
                oh_col = next((c for c in df.columns if "continuous" in c.lower() or "operating_hour" in c.lower()), None)
                if oh_col and oh_col in df.columns:
                    all_operating_hours.extend(df[oh_col].dropna().tolist())

                # Condition labels
                cond_col = next((c for c in df.columns if "condition" in c.lower()), None)
                if cond_col and cond_col in df.columns:
                    counts = df[cond_col].astype(str).str.lower().str.replace("_", " ").value_counts()
                    normal_records += int(counts.get("normal", 0))
                    warning_records += int(counts.get("warning", 0))
                    high_risk_records += int(counts.get("high risk", 0))

            except Exception:
                pass

    # Count anomalies from analysis history
    for a in analyses:
        if a.metrics and "anomaly_count" in a.metrics:
            anomalies_detected += int(a.metrics["anomaly_count"])

    # If no condition labels found in dataset directly, compute from thresholds
    temp_settings = db.query(SystemSettings).filter(SystemSettings.key == "temperature_thresholds").first()
    temp_thresh = temp_settings.value if temp_settings else DEFAULT_THRESHOLDS["temperature"]
    norm_max = temp_thresh.get("normal_max", 30.0)
    warn_max = temp_thresh.get("warning_max", 40.0)

    if normal_records == 0 and warning_records == 0 and high_risk_records == 0 and all_temperatures:
        for t in all_temperatures:
            if t < norm_max:
                normal_records += 1
            elif t < warn_max:
                warning_records += 1
            else:
                high_risk_records += 1

    # Predictive Warnings Metrics (calculated from real LSTM prediction results)
    active_warnings = [w for w in warnings if w.warning_status == "Active"]
    abnormal_machines = set(w.machine_id for w in active_warnings)
    upcoming_warnings = sum(1 for w in active_warnings if w.risk_category == "Warning")
    upcoming_high_risk = sum(1 for w in active_warnings if w.risk_category == "High Risk")

    # Next predicted threshold crossing
    next_crossing_time = None
    if active_warnings:
        sorted_by_crossing = sorted(active_warnings, key=lambda x: str(x.expected_crossing_time))
        next_crossing_time = sorted_by_crossing[0].expected_crossing_time

    # Latest forecast execution timestamp
    forecast_analyses = [a for a in analyses if "forecast" in a.analysis_type.lower() or "lstm" in a.analysis_type.lower()]
    latest_forecast_time = None
    if forecast_analyses:
        latest_forecast_time = max(a.created_at for a in forecast_analyses).strftime("%Y-%m-%d %H:%M:%S")
    elif warnings:
        latest_forecast_time = max(w.created_at for w in warnings).strftime("%Y-%m-%d %H:%M:%S")

    recent_warnings_list = []
    for w in sorted(warnings, key=lambda x: x.created_at, reverse=True)[:5]:
        recent_warnings_list.append({
            "id": w.id,
            "machine_id": w.machine_id,
            "current_temperature": w.current_temperature,
            "predicted_temperature": w.predicted_temperature,
            "risk_category": w.risk_category,
            "forecast_horizon_minutes": w.forecast_horizon_minutes,
            "expected_crossing_time": w.expected_crossing_time,
            "warning_status": w.warning_status,
            "recommended_action": w.recommended_action
        })

    # Temperature distribution bins
    temp_bins_data = []
    if all_temperatures:
        hist, bin_edges = np.histogram(all_temperatures, bins=8)
        temp_bins_data = [
            {"range": f"{bin_edges[i]:.0f}-{bin_edges[i+1]:.0f}°C", "count": int(hist[i])}
            for i in range(len(hist))
        ]

    # Operating hours distribution bins
    op_hours_bins_data = []
    if all_operating_hours:
        hist, bin_edges = np.histogram(all_operating_hours, bins=8)
        op_hours_bins_data = [
            {"range": f"{bin_edges[i]:.0f}-{bin_edges[i+1]:.0f}h", "count": int(hist[i])}
            for i in range(len(hist))
        ]

    # Dataset processing history
    processing_history = []
    for d in datasets[:10]:
        processing_history.append({
            "id": d.id,
            "name": d.original_name,
            "records": d.record_count,
            "type": d.dataset_type,
            "date": d.created_at.strftime("%Y-%m-%d %H:%M")
        })

    # Anomaly trend from history
    anomaly_trend = []
    for a in analyses[-10:]:
        anomaly_trend.append({
            "analysis_id": a.id,
            "type": a.analysis_type,
            "anomalies": a.metrics.get("anomaly_count", 0) if a.metrics else 0,
            "date": a.created_at.strftime("%m-%d %H:%M")
        })

    return {
        "summary": {
            "total_datasets": total_datasets,
            "total_records": total_records,
            "total_machines": len(machines_set),
            "normal_records": normal_records,
            "warning_records": warning_records,
            "high_risk_records": high_risk_records,
            "detected_anomalies": anomalies_detected,
            "total_ml_analyses": total_ml_analyses,
            "trained_models": len(models),
            "recent_predictions": len(predictions)
        },
        "predictive_warnings": {
            "predicted_abnormal_machines": len(abnormal_machines),
            "upcoming_warning_conditions": upcoming_warnings,
            "upcoming_high_risk_forecasts": upcoming_high_risk,
            "next_threshold_crossing": next_crossing_time,
            "latest_forecast_time": latest_forecast_time,
            "total_active_warnings": len(active_warnings),
            "recent_warnings": recent_warnings_list
        },
        "thresholds": {
            "temperature": temp_thresh
        },
        "condition_distribution": [
            {"name": "Normal", "value": normal_records, "color": "#16a34a"},
            {"name": "Warning", "value": warning_records, "color": "#f59e0b"},
            {"name": "High Risk", "value": high_risk_records, "color": "#dc2626"}
        ],
        "temperature_distribution": temp_bins_data,
        "operating_hours_distribution": op_hours_bins_data,
        "processing_history": processing_history,
        "anomaly_trend": anomaly_trend
    }
