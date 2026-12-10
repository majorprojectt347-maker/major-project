import os
import shutil
import time
import pandas as pd
from fastapi import APIRouter, Depends, UploadFile, File, HTTPException
from sqlalchemy.orm import Session
from typing import List

from ..database import get_db, Base, engine
from ..database.models import Dataset, AnalysisHistory
from ..core.config import UPLOAD_DIR, MAX_UPLOAD_SIZE_MB, ALLOWED_EXTENSIONS, resolve_artifact_path
from ..ml.preprocessing.cleaner import DataCleaner
from ..schemas import PreprocessRequest

# Ensure DB tables are created
Base.metadata.create_all(bind=engine)

router = APIRouter()

def detect_dataset_type(columns: List[str]) -> str:
    cols_lower = [c.lower() for c in columns]
    if any("temp" in c for c in cols_lower):
        return "temperature"
    if any("operating_hour" in c or "hour" in c for c in cols_lower):
        return "operating_hours"
    return "generic"

@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...), db: Session = Depends(get_db)):
    # 1. Validation
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    file_id = int(time.time() * 1000)
    safe_filename = f"{file_id}_{file.filename}"
    file_path = os.path.join(UPLOAD_DIR, safe_filename)

    # 2. Save file
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")

    file_size = os.path.getsize(file_path)
    if file_size > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        os.remove(file_path)
        raise HTTPException(status_code=400, detail=f"File exceeds maximum allowed size ({MAX_UPLOAD_SIZE_MB}MB).")

    # 3. Read and inspect
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {str(e)}")

    inspection = DataCleaner.inspect(df)
    ds_type = detect_dataset_type(list(df.columns))
    preview = df.head(20).to_dict(orient="records")

    # 4. Save metadata to DB
    dataset = Dataset(
        filename=safe_filename,
        original_name=file.filename,
        file_path=file_path,
        file_size_bytes=file_size,
        record_count=len(df),
        dataset_type=ds_type,
        column_info=inspection,
        preview_data=preview
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)

    return {
        "message": "Dataset uploaded and analyzed successfully",
        "dataset": {
            "id": dataset.id,
            "original_name": dataset.original_name,
            "record_count": dataset.record_count,
            "dataset_type": dataset.dataset_type,
            "column_info": dataset.column_info,
            "preview_data": dataset.preview_data,
            "created_at": dataset.created_at
        }
    }

@router.get("")
def list_datasets(db: Session = Depends(get_db)):
    datasets = db.query(Dataset).order_by(Dataset.created_at.desc()).all()
    result = []
    for d in datasets:
        cols_meta = (d.column_info or {}).get("columns", {})
        eligible_targets = [
            col for col, meta in cols_meta.items()
            if meta.get("type") == "categorical"
            and 2 <= (meta.get("unique_count") or 0) <= 20
            and not col.lower().endswith("id")
        ]
        result.append({
            "id": d.id,
            "original_name": d.original_name,
            "file_size_bytes": d.file_size_bytes,
            "record_count": d.record_count,
            "dataset_type": d.dataset_type,
            "created_at": d.created_at,
            "column_count": len(cols_meta),
            "eligible_classification_targets": eligible_targets
        })
    return result

@router.get("/{dataset_id}")
def get_dataset(dataset_id: int, db: Session = Depends(get_db)):
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return {
        "id": dataset.id,
        "original_name": dataset.original_name,
        "file_size_bytes": dataset.file_size_bytes,
        "record_count": dataset.record_count,
        "dataset_type": dataset.dataset_type,
        "column_info": dataset.column_info,
        "preview_data": dataset.preview_data,
        "created_at": dataset.created_at
    }

@router.delete("/{dataset_id}")
def delete_dataset(dataset_id: int, db: Session = Depends(get_db)):
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    resolved_path = resolve_artifact_path(dataset.file_path, UPLOAD_DIR)
    if resolved_path and os.path.exists(resolved_path):
        try:
            os.remove(resolved_path)
        except Exception:
            pass

    db.delete(dataset)
    db.commit()
    return {"message": "Dataset and associated analyses deleted successfully"}

@router.post("/{dataset_id}/preprocess")
def preprocess_dataset(dataset_id: int, req: PreprocessRequest, db: Session = Depends(get_db)):
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    resolved_path = resolve_artifact_path(dataset.file_path, UPLOAD_DIR) if dataset else ""
    if not dataset or not resolved_path or not os.path.exists(resolved_path):
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = pd.read_csv(resolved_path)
    clean_df, summary = DataCleaner.preprocess(
        df,
        strategy=req.missing_value_strategy,
        remove_duplicates=req.remove_duplicates,
        normalize=req.normalize_numerical,
        selected_features=req.feature_selection
    )

    clean_inspection = DataCleaner.inspect(clean_df)
    return {
        "summary": summary,
        "cleaned_inspection": clean_inspection,
        "preview": clean_df.head(20).to_dict(orient="records")
    }
