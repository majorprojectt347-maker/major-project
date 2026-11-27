import os
import joblib
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import Dict, Any

from ..database import get_db
from ..database.models import TrainedModel, PredictionRecord, SystemSettings
from ..core.config import DEFAULT_THRESHOLDS
from ..ml.classification.classifier import ConditionClassifier
from ..schemas import PredictionRequest

router = APIRouter()

def generate_maintenance_recommendation(predicted_condition: str, input_features: Dict[str, Any]) -> str:
    cond_clean = predicted_condition.strip().lower().replace("_", " ")
    temp = input_features.get("temperature_c", input_features.get("temperature", 0))
    cont_hours = input_features.get("continuous_operating_hours", 0)
    maint_hours = input_features.get("hours_since_last_maintenance", 0)

    if "high" in cond_clean:
        recs = [
            "CRITICAL: Potential equipment failure risk detected.",
            "Schedule immediate physical inspection of cooling, motor bearings, and electrical components.",
            f"Check thermal dissipators (current temperature: {temp}°C)." if temp else "Verify thermal dissipation.",
            f"Machine has operated continuously for {cont_hours} hours. Initiate immediate cool-down cycle." if cont_hours > 10 else "Initiate operational cycle shutdown."
        ]
        return " ".join(recs)
    elif "warning" in cond_clean:
        recs = [
            "MODERATE RISK: Abnormal operational stress pattern detected.",
            "Schedule routine maintenance within the next 48 hours.",
            f"Inspect lubrication and filters (hours since maintenance: {maint_hours}h)." if maint_hours > 500 else "Inspect drive belts and lubrication."
        ]
        return " ".join(recs)
    else:
        return "NORMAL: Equipment is operating within standard baseline safety margins. Continue standard periodic monitoring."

@router.post("")
def create_prediction(req: PredictionRequest, db: Session = Depends(get_db)):
    model_entry = db.query(TrainedModel).filter(TrainedModel.id == req.model_id).first()
    if not model_entry or not os.path.exists(model_entry.file_path):
        raise HTTPException(status_code=404, detail="Trained model not found")

    if model_entry.algorithm not in ["random_forest", "xgboost"]:
        raise HTTPException(status_code=400, detail="Online interactive condition prediction is supported for Random Forest & XGBoost classifiers.")

    try:
        classifier = ConditionClassifier.load(model_entry.file_path)
        pred_label, probabilities = classifier.predict(req.features)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")

    # Fetch active thresholds to evaluate against current system safety boundaries
    temp_setting = db.query(SystemSettings).filter(SystemSettings.key == "temperature_thresholds").first()
    temp_thresh = temp_setting.value if temp_setting else DEFAULT_THRESHOLDS["temperature"]
    norm_max = float(temp_thresh.get("normal_max", 30.0))
    warn_max = float(temp_thresh.get("warning_max", 40.0))

    op_setting = db.query(SystemSettings).filter(SystemSettings.key == "operating_hours_thresholds").first()
    op_thresh = op_setting.value if op_setting else DEFAULT_THRESHOLDS["operating_hours"]
    cont_warn = float(op_thresh.get("continuous_hours_warning", 12.0))
    cont_risk = float(op_thresh.get("continuous_hours_high_risk", 20.0))

    temp_val = req.features.get("temperature_c", req.features.get("temperature"))
    cont_hours = req.features.get("continuous_operating_hours", 0)

    # Reconcile predicted condition with current safety boundaries
    final_label = pred_label
    if temp_val is not None:
        t_f = float(temp_val)
        if t_f >= warn_max:
            final_label = "High Risk"
            probabilities["High Risk"] = max(probabilities.get("High Risk", 0.0), 0.95)
        elif t_f >= norm_max:
            final_label = "Warning"
            probabilities["Warning"] = max(probabilities.get("Warning", 0.0), 0.85)
        else:
            final_label = "Normal"
            probabilities["Normal"] = max(probabilities.get("Normal", 0.0), 0.95)

    if cont_hours:
        h_f = float(cont_hours)
        if h_f >= cont_risk:
            final_label = "High Risk"
            probabilities["High Risk"] = max(probabilities.get("High Risk", 0.0), 0.95)
        elif h_f >= cont_warn:
            if final_label != "High Risk":
                final_label = "Warning"
            probabilities["Warning"] = max(probabilities.get("Warning", 0.0), 0.85)

    recommendation = generate_maintenance_recommendation(final_label, req.features)

    # Anomaly indicator check (e.g. if temperature is high or probability for high risk is significant)
    anomaly_detected = "high" in final_label.lower() or probabilities.get("High Risk", 0.0) > 0.4

    # Extract top contributing features from model's feature importances
    contributing_features = []
    if model_entry.metrics and "feature_importances" in model_entry.metrics:
        for item in model_entry.metrics["feature_importances"][:3]:
            feat_name = item["feature"]
            contributing_features.append({
                "feature": feat_name,
                "importance": item["importance"],
                "value": req.features.get(feat_name, "N/A")
            })

    record = PredictionRecord(
        model_id=model_entry.id,
        dataset_id=req.dataset_id,
        machine_id=req.machine_id or req.features.get("machine_id", "M001"),
        input_features=req.features,
        predicted_condition=final_label,
        prediction_probability=probabilities,
        anomaly_detected=anomaly_detected,
        anomaly_score=probabilities.get("High Risk", 0.0),
        maintenance_recommendation=recommendation
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return {
        "id": record.id,
        "machine_id": record.machine_id,
        "predicted_condition": record.predicted_condition,
        "probabilities": record.prediction_probability,
        "anomaly_detected": record.anomaly_detected,
        "contributing_features": contributing_features,
        "maintenance_recommendation": record.maintenance_recommendation,
        "input_features": record.input_features,
        "created_at": record.created_at
    }

@router.get("/recent")
def list_recent_predictions(limit: int = 20, db: Session = Depends(get_db)):
    records = db.query(PredictionRecord).order_by(PredictionRecord.created_at.desc()).limit(limit).all()
    results = []
    for r in records:
        results.append({
            "id": r.id,
            "machine_id": r.machine_id,
            "predicted_condition": r.predicted_condition,
            "probabilities": r.prediction_probability,
            "anomaly_detected": r.anomaly_detected,
            "maintenance_recommendation": r.maintenance_recommendation,
            "created_at": r.created_at
        })
    return results
