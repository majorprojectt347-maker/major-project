import os
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..database import get_db
from ..database.models import Dataset, AnalysisHistory
from ..ml.anomaly_detection.isolation_forest import AnomalyDetector
from ..schemas import AnomalyDetectRequest

router = APIRouter()

@router.post("/detect")
def detect_anomalies(req: AnomalyDetectRequest, db: Session = Depends(get_db)):
    dataset = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if not dataset or not os.path.exists(dataset.file_path):
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = pd.read_csv(dataset.file_path)

    # Filter by machine if requested
    machine_col = next((c for c in df.columns if "machine" in c.lower()), None)
    if req.machine_id_filter and machine_col and machine_col in df.columns:
        df = df[df[machine_col].astype(str) == str(req.machine_id_filter)]

    # Validate features exist
    missing_feats = [f for f in req.features if f not in df.columns]
    if missing_feats:
        raise HTTPException(status_code=400, detail=f"Features not found in dataset: {missing_feats}")

    detector = AnomalyDetector(contamination=req.contamination, n_estimators=req.n_estimators)
    try:
        results = detector.fit_predict(df, req.features)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Anomaly detection failed: {str(e)}")

    # Record analysis history
    history = AnalysisHistory(
        dataset_id=dataset.id,
        analysis_type="anomaly_detection",
        model_name="Isolation Forest",
        parameters={
            "contamination": req.contamination,
            "n_estimators": req.n_estimators,
            "features": req.features,
            "machine_filter": req.machine_id_filter
        },
        metrics={
            "anomaly_count": results["anomaly_count"],
            "normal_count": results["normal_count"],
            "anomaly_percentage": results["anomaly_percentage"],
            "score_distribution": results["score_distribution"]
        },
        results_summary={
            "total_records": results["total_records"],
            "anomaly_count": results["anomaly_count"],
            "features_used": req.features
        }
    )
    db.add(history)
    db.commit()
    db.refresh(history)

    # Return summary and top 100 sample records for visualization
    sample_records = results["records"][:150]
    return {
        "analysis_id": history.id,
        "total_records": results["total_records"],
        "anomaly_count": results["anomaly_count"],
        "normal_count": results["normal_count"],
        "anomaly_percentage": results["anomaly_percentage"],
        "score_distribution": results["score_distribution"],
        "distribution_bins": results["distribution_bins"],
        "sample_records": sample_records
    }
