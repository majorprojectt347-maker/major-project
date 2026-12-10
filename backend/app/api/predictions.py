import os
import math
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import Dict, Any

from ..database import get_db
from ..database.models import TrainedModel, PredictionRecord
from ..core.config import MODEL_DIR, resolve_artifact_path
from ..ml.classification.classifier import ConditionClassifier
from ..schemas import PredictionRequest

router = APIRouter()

def derive_damage_and_risk(predicted_condition: str, contributing_features: list) -> tuple[str, str]:
    cond_clean = predicted_condition.strip().lower().replace("_", " ")
    top_feat = contributing_features[0]["feature"].lower() if contributing_features else ""

    if "high" in cond_clean:
        risk_level = "High"
        if "temp" in top_feat:
            damage_category = "Severe Thermal Degradation Risk"
        elif "hour" in top_feat or "maint" in top_feat:
            damage_category = "Critical Mechanical Wear & Fatigue"
        elif "load" in top_feat or "power" in top_feat or "cpu" in top_feat:
            damage_category = "Severe Overload Stress"
        else:
            damage_category = "Critical Equipment Failure Risk"
    elif "warn" in cond_clean:
        risk_level = "Moderate"
        if "temp" in top_feat:
            damage_category = "Elevated Thermal Stress"
        elif "hour" in top_feat or "maint" in top_feat:
            damage_category = "Progressive Operational Wear"
        elif "load" in top_feat or "power" in top_feat or "cpu" in top_feat:
            damage_category = "Sustained Load Strain"
        else:
            damage_category = "Moderate Degradation Warning"
    else:
        risk_level = "Low"
        damage_category = "Nominal Operating Condition"

    return damage_category, risk_level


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
    resolved_path = resolve_artifact_path(model_entry.file_path, MODEL_DIR) if model_entry else ""
    if not model_entry or not resolved_path or not os.path.exists(resolved_path):
        raise HTTPException(status_code=404, detail="Trained model not found or saved artifact is missing")

    if model_entry.task_type != "classification" or model_entry.algorithm not in ["random_forest", "xgboost"]:
        raise HTTPException(
            status_code=400,
            detail="Selected model is not a supported classification model (Random Forest or XGBoost)."
        )

    try:
        classifier = ConditionClassifier.load(resolved_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load trained model artifact: {str(e)}")

    required_features = classifier.feature_columns or model_entry.feature_columns or []
    if not required_features:
        raise HTTPException(status_code=400, detail="Selected model has no defined training features.")

    missing_features = []
    invalid_features = []
    validated_features: Dict[str, float] = {}
    for feat in required_features:
        raw_val = req.features.get(feat)
        if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
            missing_features.append(feat)
            continue
        try:
            num_val = float(raw_val)
            if not math.isfinite(num_val):
                invalid_features.append(feat)
            else:
                validated_features[feat] = num_val
        except (TypeError, ValueError):
            invalid_features.append(feat)

    if missing_features:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required telemetry fields: {', '.join(missing_features)}"
        )
    if invalid_features:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid non-numeric telemetry values for: {', '.join(invalid_features)}"
        )

    try:
        pred_label, probabilities = classifier.predict(validated_features)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")

    recommendation = generate_maintenance_recommendation(pred_label, validated_features)

    # Anomaly indicator derived from actual model prediction and class probability
    high_risk_prob = probabilities.get("High Risk", 0.0)
    anomaly_detected = "high" in pred_label.lower() or high_risk_prob > 0.4

    # Extract top contributing features from model's feature importances
    raw_importances = (model_entry.metrics or {}).get("feature_importances") or []
    if not raw_importances and hasattr(classifier.model, "feature_importances_"):
        raw_importances = [
            {"feature": feat, "importance": round(float(imp), 4)}
            for feat, imp in sorted(
                zip(required_features, classifier.model.feature_importances_),
                key=lambda x: x[1],
                reverse=True
            )
        ]

    contributing_features = [
        {
            "feature": item["feature"],
            "importance": item["importance"],
            "value": validated_features.get(item["feature"], "N/A")
        }
        for item in raw_importances[:5]
    ]

    damage_category, risk_level = derive_damage_and_risk(pred_label, contributing_features)
    machine_id = (req.machine_id or "").strip() or str(req.features.get("machine_id", "M001"))

    record = PredictionRecord(
        model_id=model_entry.id,
        dataset_id=req.dataset_id or model_entry.dataset_id,
        machine_id=machine_id,
        input_features=validated_features,
        predicted_condition=pred_label,
        prediction_probability=probabilities,
        anomaly_detected=anomaly_detected,
        anomaly_score=high_risk_prob,
        maintenance_recommendation=recommendation
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return {
        "id": record.id,
        "model_id": model_entry.id,
        "model_name": model_entry.name,
        "algorithm": model_entry.algorithm,
        "machine_id": record.machine_id,
        "predicted_condition": record.predicted_condition,
        "damage_category": damage_category,
        "risk_level": risk_level,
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
    model_map = {m.id: m for m in db.query(TrainedModel).all()}
    results = []
    for r in records:
        m = model_map.get(r.model_id)
        results.append({
            "id": r.id,
            "model_id": r.model_id,
            "model_name": m.name if m else None,
            "algorithm": m.algorithm if m else None,
            "machine_id": r.machine_id,
            "predicted_condition": r.predicted_condition,
            "probabilities": r.prediction_probability,
            "input_features": r.input_features,
            "anomaly_detected": r.anomaly_detected,
            "maintenance_recommendation": r.maintenance_recommendation,
            "created_at": r.created_at
        })
    return results
