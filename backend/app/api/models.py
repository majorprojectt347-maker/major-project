import os
import time
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..database import get_db
from ..database.models import Dataset, TrainedModel, AnalysisHistory, SystemSettings
from ..core.config import MODEL_DIR, UPLOAD_DIR, DEFAULT_THRESHOLDS, resolve_artifact_path
from ..ml.classification.classifier import ConditionClassifier
from ..ml.regression.lstm_model import LSTMTempPredictor
from ..schemas import TrainModelRequest

router = APIRouter()

@router.post("/train")
def train_model(req: TrainModelRequest, db: Session = Depends(get_db)):
    dataset = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    dataset_path = resolve_artifact_path(dataset.file_path, UPLOAD_DIR) if dataset else ""
    if not dataset or not dataset_path or not os.path.exists(dataset_path):
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = pd.read_csv(dataset_path)
    model_id_timestamp = int(time.time())
    file_name = f"model_{req.algorithm}_{model_id_timestamp}.joblib"
    file_path = os.path.join(MODEL_DIR, file_name)

    start_time = time.time()
    try:
        if req.algorithm in ["random_forest", "xgboost"]:
            if not req.target_column or req.target_column not in df.columns:
                raise HTTPException(status_code=400, detail="Valid target_column required for classification.")

            # Ensure condition_label reflects active system safety thresholds
            if req.target_column == "condition_label":
                temp_setting = db.query(SystemSettings).filter(SystemSettings.key == "temperature_thresholds").first()
                temp_thresh = temp_setting.value if temp_setting else DEFAULT_THRESHOLDS["temperature"]
                norm_max = float(temp_thresh.get("normal_max", 30.0))
                warn_max = float(temp_thresh.get("warning_max", 40.0))

                op_setting = db.query(SystemSettings).filter(SystemSettings.key == "operating_hours_thresholds").first()
                op_thresh = op_setting.value if op_setting else DEFAULT_THRESHOLDS["operating_hours"]
                cont_warn = float(op_thresh.get("continuous_hours_warning", 12.0))
                cont_risk = float(op_thresh.get("continuous_hours_high_risk", 20.0))

                temp_col = next((c for c in df.columns if "temp" in c.lower() and "ambient" not in c.lower()), None)
                hours_col = next((c for c in df.columns if "continuous" in c.lower() or "operating_hour" in c.lower() or "hours" in c.lower()), None)

                if temp_col:
                    df["condition_label"] = df[temp_col].apply(
                        lambda t: "Normal" if float(t) < norm_max else ("Warning" if float(t) < warn_max else "High Risk")
                    )
                elif hours_col:
                    df["condition_label"] = df[hours_col].apply(
                        lambda h: "Normal" if float(h) < cont_warn else ("Warning" if float(h) < cont_risk else "High Risk")
                    )

            is_chronological = "time" in df.columns[0].lower() or "timestamp" in df.columns
            classifier = ConditionClassifier(
                algorithm=req.algorithm,
                hyperparameters=req.hyperparameters or {}
            )
            metrics = classifier.train_and_evaluate(
                df=df,
                feature_columns=req.feature_columns,
                target_column=req.target_column,
                test_size=req.test_size,
                is_chronological=is_chronological
            )
            classifier.save(file_path)
            task_type = "classification"

        elif req.algorithm == "lstm":
            target_col = req.target_column or "temperature_c"
            if target_col not in df.columns:
                raise HTTPException(status_code=400, detail=f"Target column '{target_col}' not found for LSTM.")

            epochs = int(req.hyperparameters.get("epochs", 15)) if req.hyperparameters else 15
            batch_size = int(req.hyperparameters.get("batch_size", 16)) if req.hyperparameters else 16
            time_col = next((c for c in df.columns if "time" in c.lower() or "date" in c.lower()), "timestamp")

            lstm = LSTMTempPredictor(sequence_length=req.sequence_length, epochs=epochs, batch_size=batch_size)
            metrics = lstm.train_and_evaluate(
                df=df,
                feature_columns=req.feature_columns,
                target_column=target_col,
                timestamp_col=time_col,
                test_size=req.test_size
            )
            lstm.save(file_path)
            task_type = "regression"
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported algorithm '{req.algorithm}'.")

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Model training failed: {str(e)}")

    training_time = round(time.time() - start_time, 2)
    metrics["training_time_seconds"] = training_time

    # Save to database
    trained_model = TrainedModel(
        dataset_id=dataset.id,
        name=req.name,
        algorithm=req.algorithm,
        task_type=task_type,
        target_column=req.target_column,
        feature_columns=req.feature_columns,
        hyperparameters=req.hyperparameters or {},
        metrics=metrics,
        file_path=file_path
    )
    db.add(trained_model)

    # Also log in analysis history
    history = AnalysisHistory(
        dataset_id=dataset.id,
        analysis_type=f"{req.algorithm}_training",
        model_name=req.name,
        parameters={"features": req.feature_columns, "target": req.target_column, "hyperparameters": req.hyperparameters},
        metrics=metrics,
        results_summary={"accuracy_or_mae": metrics.get("accuracy", metrics.get("mae")), "training_time": training_time}
    )
    db.add(history)
    db.commit()
    db.refresh(trained_model)

    return {
        "id": trained_model.id,
        "dataset_id": trained_model.dataset_id,
        "dataset_name": dataset.original_name,
        "name": trained_model.name,
        "algorithm": trained_model.algorithm,
        "task_type": trained_model.task_type,
        "target_column": trained_model.target_column,
        "feature_columns": trained_model.feature_columns,
        "hyperparameters": trained_model.hyperparameters,
        "metrics": metrics,
        "created_at": trained_model.created_at
    }

@router.get("")
def list_models(db: Session = Depends(get_db)):
    models = db.query(TrainedModel).order_by(TrainedModel.created_at.desc()).all()
    dataset_map = {d.id: d.original_name for d in db.query(Dataset).all()}
    results = []
    for m in models:
        resolved_path = resolve_artifact_path(m.file_path, MODEL_DIR)
        if not resolved_path or not os.path.exists(resolved_path):
            continue
        if not m.metrics:
            continue
        results.append({
            "id": m.id,
            "dataset_id": m.dataset_id,
            "dataset_name": dataset_map.get(m.dataset_id, "Unknown Dataset"),
            "name": m.name,
            "algorithm": m.algorithm,
            "task_type": m.task_type,
            "target_column": m.target_column,
            "feature_columns": m.feature_columns,
            "hyperparameters": m.hyperparameters,
            "metrics": m.metrics,
            "created_at": m.created_at
        })
    return results

@router.get("/{model_id}")
def get_model(model_id: int, db: Session = Depends(get_db)):
    model = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    dataset = db.query(Dataset).filter(Dataset.id == model.dataset_id).first() if model.dataset_id else None
    return {
        "id": model.id,
        "dataset_id": model.dataset_id,
        "dataset_name": dataset.original_name if dataset else "Unknown Dataset",
        "name": model.name,
        "algorithm": model.algorithm,
        "task_type": model.task_type,
        "target_column": model.target_column,
        "feature_columns": model.feature_columns,
        "hyperparameters": model.hyperparameters,
        "metrics": model.metrics,
        "created_at": model.created_at
    }

@router.delete("/{model_id}")
def delete_model(model_id: int, db: Session = Depends(get_db)):
    model = db.query(TrainedModel).filter(TrainedModel.id == model_id).first()
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    if os.path.exists(model.file_path):
        try:
            os.remove(model.file_path)
        except Exception:
            pass

    db.delete(model)
    db.commit()
    return {"message": "Model deleted successfully"}
