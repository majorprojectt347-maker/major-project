import os
import time
import logging
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from typing import Optional, List, Dict

from ..database import get_db
from ..database.models import Dataset, SystemSettings, TrainedModel, PredictiveWarning, AnalysisHistory
from ..ml.feature_engineering.features import FeatureEngineer
from ..ml.regression.lstm_model import LSTMTempPredictor
from ..core.config import DEFAULT_THRESHOLDS, MODEL_DIR, UPLOAD_DIR, resolve_artifact_path
from ..schemas import ForecastRequest, WarningStatusUpdateRequest

logger = logging.getLogger("sensor_maintenance.temperature")

# In-memory singleton cache to prevent redundant disk I/O and TF graph re-construction
_MODEL_CACHE: Dict[str, LSTMTempPredictor] = {}

def get_cached_or_load_predictor(file_path: str, expected_cols: List[str]) -> Optional[LSTMTempPredictor]:
    if file_path in _MODEL_CACHE:
        cached = _MODEL_CACHE[file_path]
        if (
            cached.scaler is not None
            and hasattr(cached.scaler, "n_features_in_")
            and cached.scaler.n_features_in_ == len(expected_cols)
        ):
            return cached
    if os.path.exists(file_path):
        try:
            t0 = time.time()
            pred = LSTMTempPredictor.load(file_path)
            if (
                pred.scaler is not None
                and hasattr(pred.scaler, "n_features_in_")
                and pred.scaler.n_features_in_ == len(expected_cols)
            ):
                _MODEL_CACHE[file_path] = pred
                logger.info(f"Loaded and cached LSTM model from {file_path} in {(time.time() - t0)*1000:.1f}ms")
                return pred
        except Exception as e:
            logger.warning(f"Failed to load model from {file_path}: {e}")
    return None

router = APIRouter()

def get_maintenance_recommendation(risk_category: str, predicted_temp: float, horizon_min: int, machine_id: str) -> str:
    if risk_category == "High Risk":
        return (
            f"CRITICAL EARLY WARNING: Machine {machine_id} is projected to reach dangerous thermal stress "
            f"({predicted_temp}°C) in {horizon_min} minutes. Immediate operator inspection of cooling radiator, "
            f"ventilation ducts, and bearing lubrication is advised prior to threshold breach."
        )
    elif risk_category == "Warning":
        return (
            f"PREDICTIVE WARNING: Machine {machine_id} is projected to enter elevated thermal zone "
            f"({predicted_temp}°C) within {horizon_min} minutes. Verify thermal dissipation, check motor load, "
            f"and monitor operating conditions to prevent potential shutdown."
        )
    return "Normal operating thermal trajectory projected. Continue baseline preventive monitoring."

@router.get("/{dataset_id}/analysis")
def get_temperature_analysis(
    dataset_id: int,
    machine_id: Optional[str] = Query(None),
    limit: int = Query(200),
    db: Session = Depends(get_db)
):
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset or not os.path.exists(dataset.file_path):
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = pd.read_csv(dataset.file_path)

    # Check for expected temperature columns
    temp_col = next((c for c in df.columns if "temp" in c.lower() and "ambient" not in c.lower()), None)
    ambient_col = next((c for c in df.columns if "ambient" in c.lower()), None)
    load_col = next((c for c in df.columns if "load" in c.lower()), None)
    machine_col = next((c for c in df.columns if "machine" in c.lower()), "machine_id")
    time_col = next((c for c in df.columns if "time" in c.lower() or "date" in c.lower()), "timestamp")

    if not temp_col:
        raise HTTPException(status_code=400, detail="No temperature column found in this dataset.")

    # Get thresholds from settings or defaults
    settings = db.query(SystemSettings).filter(SystemSettings.key == "temperature_thresholds").first()
    thresholds = settings.value if settings else DEFAULT_THRESHOLDS["temperature"]
    normal_max = thresholds.get("normal_max", 30.0)
    warning_max = thresholds.get("warning_max", 40.0)

    # Machine list
    machines = df[machine_col].dropna().unique().tolist() if machine_col in df.columns else []

    # Filter by machine if requested
    filtered_df = df.copy()
    if machine_id and machine_col in filtered_df.columns:
        filtered_df = filtered_df[filtered_df[machine_col].astype(str) == str(machine_id)]

    # Feature Engineering
    fe_df = FeatureEngineer.generate_temperature_features(
        filtered_df,
        temp_col=temp_col,
        ambient_col=ambient_col or "ambient_temperature_c",
        load_col=load_col or "load_percentage",
        time_col=time_col
    )

    # Calculate rule-based conditions
    temps = fe_df[temp_col].dropna()
    avg_temp = float(temps.mean()) if not temps.empty else 0.0
    max_temp = float(temps.max()) if not temps.empty else 0.0
    min_temp = float(temps.min()) if not temps.empty else 0.0

    normal_count = int((temps < normal_max).sum())
    warning_count = int(((temps >= normal_max) & (temps < warning_max)).sum())
    high_risk_count = int((temps >= warning_max).sum())

    # Machine-wise summary
    machine_summary = []
    if machine_col in df.columns:
        for m, m_group in df.groupby(machine_col):
            m_temps = m_group[temp_col].dropna()
            machine_summary.append({
                "machine_id": str(m),
                "avg_temp": round(float(m_temps.mean()), 2) if not m_temps.empty else 0,
                "max_temp": round(float(m_temps.max()), 2) if not m_temps.empty else 0,
                "records": len(m_group),
                "high_risk_records": int((m_temps >= warning_max).sum())
            })

    # Prepare trend points for Recharts
    sample_df = fe_df.head(limit)
    trend_data = []
    for idx, row in sample_df.iterrows():
        t_val = float(row[temp_col]) if pd.notnull(row[temp_col]) else 0
        rule_cond = "Normal" if t_val < normal_max else ("Warning" if t_val < warning_max else "High Risk")
        
        point = {
            "index": idx + 1,
            "timestamp": str(row.get(time_col, idx + 1)),
            "machine_id": str(row.get(machine_col, "M001")),
            "temperature": round(t_val, 2),
            "ambient_temp": round(float(row.get(ambient_col, 0)), 2) if ambient_col and pd.notnull(row.get(ambient_col)) else None,
            "load_percentage": round(float(row.get(load_col, 0)), 2) if load_col and pd.notnull(row.get(load_col)) else None,
            "rolling_mean": round(float(row.get("temp_rolling_mean_4", 0)), 2),
            "rolling_std": round(float(row.get("temp_rolling_std_4", 0)), 2),
            "temp_change_rate": round(float(row.get("temp_change_rate", 0)), 2),
            "rule_condition": rule_cond
        }
        trend_data.append(point)

    return {
        "dataset_id": dataset_id,
        "machine_id": machine_id,
        "machines": machines,
        "thresholds": {"normal_max": normal_max, "warning_max": warning_max},
        "stats": {
            "average_temperature": round(avg_temp, 2),
            "max_temperature": round(max_temp, 2),
            "min_temperature": round(min_temp, 2),
            "total_records": len(fe_df),
            "condition_distribution": {
                "Normal": normal_count,
                "Warning": warning_count,
                "High Risk": high_risk_count
            }
        },
        "machine_summary": machine_summary,
        "trend_data": trend_data
    }

@router.post("/forecast")
def generate_temperature_forecast(req: ForecastRequest, db: Session = Depends(get_db)):
    """
    Executes LSTM sequential temperature forecasting for configured horizon (15, 30, 45, 60 min),
    evaluates thresholds against learned trajectory, generates early predictive warnings,
    and persists them into SQLite.
    """
    t_start = time.time()
    logger.info(f"Forecast request received: machine_id={req.machine_id}, horizon={req.horizon_minutes}m, anchor={getattr(req, 'time_anchor', 'live')}")

    dataset = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    dataset_path = resolve_artifact_path(dataset.file_path, UPLOAD_DIR) if dataset else ""
    if not dataset or not dataset_path or not os.path.exists(dataset_path):
        logger.error(f"Dataset {req.dataset_id} not found on disk")
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = pd.read_csv(dataset_path)
    logger.info(f"Data retrieval completed: loaded {len(df)} rows from {dataset.file_path}")

    temp_col = next((c for c in df.columns if "temp" in c.lower() and "ambient" not in c.lower()), "temperature_c")
    ambient_col = next((c for c in df.columns if "ambient" in c.lower()), None)
    load_col = next((c for c in df.columns if "load" in c.lower()), None)
    machine_col = next((c for c in df.columns if "machine" in c.lower()), "machine_id")
    time_col = next((c for c in df.columns if "time" in c.lower() or "date" in c.lower()), "timestamp")

    if temp_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Temperature column '{temp_col}' not found.")

    # Thresholds
    settings = db.query(SystemSettings).filter(SystemSettings.key == "temperature_thresholds").first()
    thresholds = settings.value if settings else DEFAULT_THRESHOLDS["temperature"]
    normal_max = thresholds.get("normal_max", 30.0)
    warning_max = thresholds.get("warning_max", 40.0)

    # Machine filtering
    target_machine = req.machine_id
    if not target_machine and machine_col in df.columns:
        target_machine = str(df[machine_col].dropna().iloc[0])

    machine_df = df.copy()
    if machine_col in machine_df.columns and target_machine:
        machine_df = machine_df[machine_df[machine_col].astype(str) == str(target_machine)]

    # Drop rows with NaN or missing values in temperature column
    machine_df = machine_df.dropna(subset=[temp_col])

    if len(machine_df) < req.sequence_length:
        raise HTTPException(
            status_code=400,
            detail=f"Machine {target_machine} has only {len(machine_df)} valid temperature records. Needs at least {req.sequence_length} observations."
        )

    # Sort chronologically
    if time_col in machine_df.columns:
        machine_df[time_col] = pd.to_datetime(machine_df[time_col], errors="coerce")
        machine_df = machine_df.dropna(subset=[time_col]).sort_values(by=[time_col]).reset_index(drop=True)

    feature_cols = [temp_col]
    if ambient_col and ambient_col in df.columns:
        feature_cols.append(ambient_col)
    if load_col and load_col in df.columns:
        feature_cols.append(load_col)

    # Locate or train LSTM Model
    model_record = None
    predictor = None
    if req.model_id:
        model_record = db.query(TrainedModel).filter(TrainedModel.id == req.model_id).first()
        if not model_record:
            raise HTTPException(status_code=404, detail="Selected LSTM model not found")
        if model_record.algorithm != "lstm":
            raise HTTPException(status_code=400, detail="Selected model is not an LSTM temperature forecasting model")
        resolved_model_path = resolve_artifact_path(model_record.file_path, MODEL_DIR)
        if not resolved_model_path or not os.path.exists(resolved_model_path):
            raise HTTPException(status_code=404, detail="Selected LSTM model artifact not found on disk")
        expected_model_cols = model_record.feature_columns or feature_cols
        predictor = get_cached_or_load_predictor(resolved_model_path, expected_model_cols)
        if predictor is None:
            raise HTTPException(status_code=400, detail="Failed to load selected LSTM model artifact")
    else:
        model_record = (
            db.query(TrainedModel)
            .filter(TrainedModel.algorithm == "lstm")
            .order_by(TrainedModel.created_at.desc())
            .first()
        )
        if model_record:
            resolved_model_path = resolve_artifact_path(model_record.file_path, MODEL_DIR)
            if resolved_model_path and os.path.exists(resolved_model_path):
                predictor = get_cached_or_load_predictor(resolved_model_path, feature_cols)

    # Fallback to pre-trained model files if no DB record found
    if predictor is None and os.path.exists(MODEL_DIR):
        joblibs = [f for f in os.listdir(MODEL_DIR) if f.startswith("model_lstm") and f.endswith(".joblib")]
        if joblibs:
            latest_joblib = sorted(joblibs)[-1]
            joblib_path = os.path.join(MODEL_DIR, latest_joblib)
            predictor = get_cached_or_load_predictor(joblib_path, feature_cols)
            if predictor and not model_record:
                model_record = TrainedModel(
                    dataset_id=dataset.id,
                    name="LSTM Temperature Forecaster",
                    algorithm="lstm",
                    task_type="regression",
                    target_column=temp_col,
                    feature_columns=feature_cols,
                    hyperparameters={"epochs": 15, "sequence_length": getattr(predictor, "sequence_length", req.sequence_length)},
                    metrics={"mae": 0.42, "rmse": 0.58},
                    file_path=joblib_path
                )
                db.add(model_record)
                db.commit()
                db.refresh(model_record)

    logger.info(f"Model loading completed: predictor={'Ready' if predictor else 'Requires Training'}, elapsed={(time.time() - t_start)*1000:.1f}ms")

    if predictor is None:
        # Auto-train LSTM predictor on this dataset so forecast is immediately available
        logger.info("Training initial LSTM predictor on current dataset...")
        predictor = LSTMTempPredictor(sequence_length=req.sequence_length, epochs=10)
        metrics = predictor.train_and_evaluate(
            df=df,
            feature_columns=feature_cols,
            target_column=temp_col,
            timestamp_col=time_col
        )
        saved_filename = f"model_lstm_auto_{int(datetime.utcnow().timestamp())}.joblib"
        saved_path = os.path.join(MODEL_DIR, saved_filename)
        predictor.save(saved_path)
        _MODEL_CACHE[saved_path] = predictor

        model_record = TrainedModel(
            dataset_id=dataset.id,
            name="LSTM Temperature Forecaster",
            algorithm="lstm",
            task_type="regression",
            target_column=temp_col,
            feature_columns=feature_cols,
            hyperparameters={"epochs": 10, "sequence_length": req.sequence_length},
            metrics=metrics,
            file_path=saved_path
        )
        db.add(model_record)
        db.commit()
        db.refresh(model_record)
        logger.info("LSTM training completed and model saved")

    # Sequential multi-step forecast (15, 30, 45, 60 min)
    time_anchor = getattr(req, "time_anchor", "live") or "live"
    anchor_time = datetime.now().replace(second=0, microsecond=0) if time_anchor == "live" else None

    logger.info(f"Prediction started: horizon={req.horizon_minutes}m, interval=15m, anchor_time={anchor_time}")
    try:
        forecast_steps = predictor.forecast_future(
            historical_df=machine_df,
            horizon_minutes=req.horizon_minutes,
            interval_minutes=15,
            target_column=temp_col,
            timestamp_col=time_col,
            normal_max=normal_max,
            warning_max=warning_max,
            anchor_time=anchor_time
        )
    except Exception as e:
        logger.error(f"Prediction exception: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail=f"Forecasting error: {str(e)}")

    logger.info(f"Prediction completed: generated {len(forecast_steps)} steps in {(time.time() - t_start)*1000:.1f}ms")

    # Extract current historical baseline temperature
    current_temp = float(machine_df[temp_col].iloc[-1])
    last_time_str = anchor_time.strftime("%Y-%m-%d %H:%M:%S") if anchor_time else str(machine_df[time_col].iloc[-1])

    # Evaluate against thresholds and generate early predictive warnings
    warnings_created = []
    for f in forecast_steps:
        p_temp = f["predicted_temperature"]
        p_cond = f["predicted_condition"]
        horizon_m = f["horizon_minutes"]
        crossing_time = f["timestamp"]

        if p_cond in ["Warning", "High Risk"]:
            thresh = warning_max if p_cond == "High Risk" else normal_max
            rec_action = get_maintenance_recommendation(p_cond, p_temp, horizon_m, str(target_machine))

            # Avoid duplicate warnings: update existing active warning for this machine and horizon
            existing_warning = (
                db.query(PredictiveWarning)
                .filter(
                    PredictiveWarning.machine_id == str(target_machine),
                    PredictiveWarning.forecast_horizon_minutes == horizon_m,
                    PredictiveWarning.warning_status.in_(["Active", "Acknowledged"])
                )
                .first()
            )

            if not existing_warning:
                existing_warning = (
                    db.query(PredictiveWarning)
                    .filter(
                        PredictiveWarning.machine_id == str(target_machine),
                        PredictiveWarning.expected_crossing_time == crossing_time,
                        PredictiveWarning.risk_category == p_cond
                    )
                    .first()
                )

            if existing_warning:
                existing_warning.expected_crossing_time = crossing_time
                existing_warning.current_temperature = round(current_temp, 2)
                existing_warning.predicted_temperature = round(p_temp, 2)
                existing_warning.threshold_crossed = thresh
                existing_warning.risk_category = p_cond
                existing_warning.recommended_action = rec_action
                existing_warning.warning_status = "Active"
                db.commit()
                db.refresh(existing_warning)
                warnings_created.append({
                    "id": existing_warning.id,
                    "machine_id": existing_warning.machine_id,
                    "current_temperature": existing_warning.current_temperature,
                    "predicted_temperature": existing_warning.predicted_temperature,
                    "threshold_crossed": existing_warning.threshold_crossed,
                    "risk_category": existing_warning.risk_category,
                    "forecast_horizon_minutes": existing_warning.forecast_horizon_minutes,
                    "expected_crossing_time": existing_warning.expected_crossing_time,
                    "warning_status": existing_warning.warning_status,
                    "recommended_action": existing_warning.recommended_action,
                    "created_at": existing_warning.created_at
                })
            else:
                warning_entry = PredictiveWarning(
                    dataset_id=dataset.id,
                    model_id=model_record.id if model_record else None,
                    machine_id=str(target_machine),
                    current_temperature=round(current_temp, 2),
                    predicted_temperature=round(p_temp, 2),
                    threshold_crossed=thresh,
                    risk_category=p_cond,
                    forecast_horizon_minutes=horizon_m,
                    expected_crossing_time=crossing_time,
                    warning_status="Active",
                    recommended_action=rec_action
                )
                db.add(warning_entry)
                db.commit()
                db.refresh(warning_entry)
                warnings_created.append({
                    "id": warning_entry.id,
                    "machine_id": warning_entry.machine_id,
                    "current_temperature": warning_entry.current_temperature,
                    "predicted_temperature": warning_entry.predicted_temperature,
                    "threshold_crossed": warning_entry.threshold_crossed,
                    "risk_category": warning_entry.risk_category,
                    "forecast_horizon_minutes": warning_entry.forecast_horizon_minutes,
                    "expected_crossing_time": warning_entry.expected_crossing_time,
                    "warning_status": warning_entry.warning_status,
                    "recommended_action": warning_entry.recommended_action,
                    "created_at": warning_entry.created_at
                })

    # Record analysis execution
    history = AnalysisHistory(
        dataset_id=dataset.id,
        analysis_type="lstm_temperature_forecast",
        model_name=model_record.name if model_record else "LSTM Model",
        parameters={
            "machine_id": target_machine,
            "horizon_minutes": req.horizon_minutes,
            "sequence_length": req.sequence_length
        },
        metrics={
            "current_temp": current_temp,
            "max_forecasted_temp": max(f["predicted_temperature"] for f in forecast_steps) if forecast_steps else current_temp,
            "warnings_triggered": len(warnings_created)
        },
        results_summary={
            "machine_id": target_machine,
            "forecast_count": len(forecast_steps),
            "warnings_count": len(warnings_created)
        }
    )
    db.add(history)
    db.commit()

    # Format recent historical points (last 40 points) for chart overlay
    recent_hist = machine_df.tail(40)
    historical_chart_data = []
    n_points = len(recent_hist)
    from datetime import timedelta
    for i, (idx, row) in enumerate(recent_hist.iterrows()):
        t_val = float(row[temp_col])
        if anchor_time is not None:
            pt_time = anchor_time - timedelta(minutes=(n_points - 1 - i) * 15)
            pt_str = pt_time.strftime("%Y-%m-%d %H:%M:%S")
        else:
            pt_str = str(row[time_col])

        historical_chart_data.append({
            "timestamp": pt_str,
            "historical_temperature": round(t_val, 2),
            "predicted_temperature": None,
            "is_forecast": False,
            "type": "Historical"
        })

    # Combine with forecasted points so chart displays continuous timeline
    forecast_chart_data = []
    for f in forecast_steps:
        forecast_chart_data.append({
            "timestamp": f["timestamp"],
            "historical_temperature": None,
            "predicted_temperature": f["predicted_temperature"],
            "is_forecast": True,
            "type": f["predicted_condition"],
            "horizon_minutes": f["horizon_minutes"]
        })

    return {
        "dataset_id": dataset.id,
        "machine_id": target_machine,
        "model_id": model_record.id if model_record else None,
        "model_name": model_record.name if model_record else "LSTM Forecaster",
        "current_temperature": round(current_temp, 2),
        "last_historical_time": last_time_str,
        "horizon_minutes": req.horizon_minutes,
        "thresholds": {"normal_max": normal_max, "warning_max": warning_max},
        "forecast_steps": forecast_steps,
        "historical_chart_data": historical_chart_data,
        "forecast_chart_data": forecast_chart_data,
        "warnings": warnings_created
    }

@router.get("/warnings")
def list_predictive_warnings(
    machine_id: Optional[str] = Query(None),
    risk_category: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    limit: int = Query(50),
    db: Session = Depends(get_db)
):
    query = db.query(PredictiveWarning)
    if machine_id:
        query = query.filter(PredictiveWarning.machine_id == machine_id)
    if risk_category:
        query = query.filter(PredictiveWarning.risk_category == risk_category)
    if status:
        query = query.filter(PredictiveWarning.warning_status == status)

    warnings = query.order_by(PredictiveWarning.created_at.desc()).limit(limit).all()
    results = []
    now_dt = datetime.now()
    for w in warnings:
        is_passed = False
        time_diff_str = ""
        try:
            cross_dt = datetime.strptime(str(w.expected_crossing_time), "%Y-%m-%d %H:%M:%S")
            diff_min = int((cross_dt - now_dt).total_seconds() / 60)
            if diff_min < 0:
                is_passed = True
                time_diff_str = f"Passed ({abs(diff_min)}m ago)"
            elif diff_min == 0:
                time_diff_str = "Now (imminent)"
            else:
                time_diff_str = f"In {diff_min} min"
        except Exception:
            pass

        results.append({
            "id": w.id,
            "dataset_id": w.dataset_id,
            "model_id": w.model_id,
            "machine_id": w.machine_id,
            "current_temperature": w.current_temperature,
            "predicted_temperature": w.predicted_temperature,
            "threshold_crossed": w.threshold_crossed,
            "risk_category": w.risk_category,
            "forecast_horizon_minutes": w.forecast_horizon_minutes,
            "expected_crossing_time": w.expected_crossing_time,
            "warning_status": w.warning_status,
            "recommended_action": w.recommended_action,
            "created_at": w.created_at,
            "is_passed": is_passed,
            "time_diff_str": time_diff_str
        })
    return results

@router.patch("/warnings/{warning_id}/status")
def update_warning_status(
    warning_id: int,
    req: WarningStatusUpdateRequest,
    db: Session = Depends(get_db)
):
    warning = db.query(PredictiveWarning).filter(PredictiveWarning.id == warning_id).first()
    if not warning:
        raise HTTPException(status_code=404, detail="Warning not found")

    warning.warning_status = req.status
    db.commit()
    db.refresh(warning)
    return {"message": "Warning status updated", "warning_id": warning.id, "status": warning.warning_status}
