import os
import time
import pandas as pd
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from typing import Dict, Any, List

from ..database import get_db
from ..database.models import SystemSettings, Dataset, TrainedModel
from ..core.config import DEFAULT_THRESHOLDS
from ..ml.preprocessing.cleaner import DataCleaner
from ..ml.classification.classifier import ConditionClassifier

router = APIRouter()

def sync_datasets_and_models(db: Session, temp_thresh: Dict[str, Any], op_thresh: Dict[str, Any]) -> Dict[str, Any]:
    """
    Applies updated thresholds across all ingested datasets and retrains/updates
    all active machine learning models so their internal decision boundaries
    match the newly configured safety limits.
    """
    norm_max = float(temp_thresh.get("normal_max", 30.0))
    warn_max = float(temp_thresh.get("warning_max", 40.0))
    cont_warn = float(op_thresh.get("continuous_hours_warning", 12.0))
    cont_risk = float(op_thresh.get("continuous_hours_high_risk", 20.0))

    recalibrated_datasets = []
    retrained_models = []

    # 1. Recalibrate Datasets
    datasets = db.query(Dataset).all()
    for ds in datasets:
        if not ds.file_path or not os.path.exists(ds.file_path):
            continue

        try:
            df = pd.read_csv(ds.file_path)
            temp_col = next((c for c in df.columns if "temp" in c.lower() and "ambient" not in c.lower()), None)
            hours_col = next((c for c in df.columns if "continuous" in c.lower() or "operating_hour" in c.lower() or "hours" in c.lower()), None)

            labels_updated = False
            if temp_col and temp_col in df.columns:
                df["condition_label"] = df[temp_col].apply(
                    lambda t: "Normal" if float(t) < norm_max else ("Warning" if float(t) < warn_max else "High Risk")
                )
                labels_updated = True
            elif hours_col and hours_col in df.columns:
                df["condition_label"] = df[hours_col].apply(
                    lambda h: "Normal" if float(h) < cont_warn else ("Warning" if float(h) < cont_risk else "High Risk")
                )
                labels_updated = True

            if labels_updated:
                df.to_csv(ds.file_path, index=False)
                ds.column_info = DataCleaner.inspect(df)
                ds.preview_data = df.head(20).to_dict(orient="records")
                recalibrated_datasets.append(ds.original_name)
        except Exception as e:
            print(f"Error recalibrating dataset {ds.id}: {e}")

    db.commit()

    # 2. Retrain Existing Classification Models
    models = db.query(TrainedModel).all()
    for m in models:
        if m.algorithm in ["random_forest", "xgboost"]:
            ds = db.query(Dataset).filter(Dataset.id == m.dataset_id).first() if m.dataset_id else None
            if not ds and datasets:
                ds = datasets[0]

            if ds and ds.file_path and os.path.exists(ds.file_path):
                try:
                    df = pd.read_csv(ds.file_path)
                    target_col = m.target_column or "condition_label"
                    if target_col in df.columns:
                        feats = [f for f in (m.feature_columns or []) if f in df.columns and f != target_col]
                        if not feats:
                            num_cols = [c for c in df.columns if df[c].dtype in ["int64", "float64"] and not c.lower().endswith("id")]
                            feats = num_cols[:4]

                        if feats and len(df) >= 10:
                            classifier = ConditionClassifier(
                                algorithm=m.algorithm,
                                hyperparameters=m.hyperparameters or {}
                            )
                            is_chronological = "time" in df.columns[0].lower() or "timestamp" in df.columns
                            metrics = classifier.train_and_evaluate(
                                df=df,
                                feature_columns=feats,
                                target_column=target_col,
                                is_chronological=is_chronological
                            )
                            classifier.save(m.file_path)
                            m.feature_columns = feats
                            m.metrics = metrics
                            retrained_models.append(f"{m.name} ({m.algorithm.upper()})")
                except Exception as e:
                    print(f"Error retraining model {m.id}: {e}")

    db.commit()

    return {
        "recalibrated_datasets": recalibrated_datasets,
        "retrained_models": retrained_models
    }

@router.get("")
def get_settings(db: Session = Depends(get_db)):
    temp_setting = db.query(SystemSettings).filter(SystemSettings.key == "temperature_thresholds").first()
    op_setting = db.query(SystemSettings).filter(SystemSettings.key == "operating_hours_thresholds").first()

    return {
        "temperature": temp_setting.value if temp_setting else DEFAULT_THRESHOLDS["temperature"],
        "operating_hours": op_setting.value if op_setting else DEFAULT_THRESHOLDS["operating_hours"]
    }

@router.post("")
def update_settings(payload: Dict[str, Any], db: Session = Depends(get_db)):
    temp_val = None
    op_val = None

    if "temperature" in payload:
        temp_val = payload["temperature"]
        temp_setting = db.query(SystemSettings).filter(SystemSettings.key == "temperature_thresholds").first()
        if not temp_setting:
            temp_setting = SystemSettings(key="temperature_thresholds", value=temp_val)
            db.add(temp_setting)
        else:
            temp_setting.value = temp_val

    if "operating_hours" in payload:
        op_val = payload["operating_hours"]
        op_setting = db.query(SystemSettings).filter(SystemSettings.key == "operating_hours_thresholds").first()
        if not op_setting:
            op_setting = SystemSettings(key="operating_hours_thresholds", value=op_val)
            db.add(op_setting)
        else:
            op_setting.value = op_val

    db.commit()

    # Load complete active settings
    curr_temp = temp_val or (db.query(SystemSettings).filter(SystemSettings.key == "temperature_thresholds").first().value if db.query(SystemSettings).filter(SystemSettings.key == "temperature_thresholds").first() else DEFAULT_THRESHOLDS["temperature"])
    curr_op = op_val or (db.query(SystemSettings).filter(SystemSettings.key == "operating_hours_thresholds").first().value if db.query(SystemSettings).filter(SystemSettings.key == "operating_hours_thresholds").first() else DEFAULT_THRESHOLDS["operating_hours"])

    # Auto-synchronize datasets and retrain existing models
    sync_res = sync_datasets_and_models(db, curr_temp, curr_op)

    return {
        "message": "Settings updated and applied across all datasets and models successfully.",
        "settings": {
            "temperature": curr_temp,
            "operating_hours": curr_op
        },
        "recalibrated_datasets": sync_res["recalibrated_datasets"],
        "retrained_models": sync_res["retrained_models"]
    }

@router.post("/sync-models")
def trigger_sync_models(db: Session = Depends(get_db)):
    """Explicitly triggers dataset re-labeling and model retraining with active system thresholds."""
    temp_setting = db.query(SystemSettings).filter(SystemSettings.key == "temperature_thresholds").first()
    op_setting = db.query(SystemSettings).filter(SystemSettings.key == "operating_hours_thresholds").first()

    curr_temp = temp_setting.value if temp_setting else DEFAULT_THRESHOLDS["temperature"]
    curr_op = op_setting.value if op_setting else DEFAULT_THRESHOLDS["operating_hours"]

    sync_res = sync_datasets_and_models(db, curr_temp, curr_op)

    return {
        "message": "Models and datasets synchronized successfully with active safety thresholds.",
        "recalibrated_datasets": sync_res["recalibrated_datasets"],
        "retrained_models": sync_res["retrained_models"]
    }
