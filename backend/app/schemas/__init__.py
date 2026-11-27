from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from datetime import datetime

class DatasetBase(BaseModel):
    filename: str
    original_name: str
    file_size_bytes: int
    record_count: int
    dataset_type: str
    column_info: Dict[str, Any]
    preview_data: List[Dict[str, Any]]

class DatasetResponse(DatasetBase):
    id: int
    created_at: datetime

    class Config:
        from_attributes = True

class PreprocessRequest(BaseModel):
    missing_value_strategy: str = "mean" # mean, median, drop, ffill, interpolate
    remove_duplicates: bool = True
    normalize_numerical: bool = False
    feature_selection: Optional[List[str]] = None

class AnomalyDetectRequest(BaseModel):
    dataset_id: int
    features: List[str]
    contamination: float = 0.05
    n_estimators: int = 100
    machine_id_filter: Optional[str] = None

class TrainModelRequest(BaseModel):
    dataset_id: int
    name: str
    algorithm: str # random_forest, xgboost, isolation_forest, lstm
    task_type: str # classification, anomaly_detection, regression
    target_column: Optional[str] = None
    feature_columns: List[str]
    hyperparameters: Optional[Dict[str, Any]] = None
    test_size: float = 0.2
    sequence_length: int = 10 # for LSTM

class PredictionRequest(BaseModel):
    model_id: int
    dataset_id: Optional[int] = None
    machine_id: Optional[str] = None
    features: Dict[str, Any]

class ForecastRequest(BaseModel):
    dataset_id: int
    machine_id: Optional[str] = None
    model_id: Optional[int] = None
    horizon_minutes: int = 60 # 15, 30, 45, 60
    sequence_length: int = 10
    time_anchor: Optional[str] = "live" # "live" (current real time) or "dataset" (historical file timestamp)

class WarningStatusUpdateRequest(BaseModel):
    status: str # Active, Acknowledged, Resolved

class ThresholdSettings(BaseModel):
    normal_max: float
    warning_max: float
    high_risk_min: float
