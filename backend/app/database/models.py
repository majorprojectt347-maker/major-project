from sqlalchemy import Column, Integer, String, Float, DateTime, Text, JSON, ForeignKey, Boolean
from sqlalchemy.orm import relationship
from datetime import datetime
from . import Base

class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    original_name = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    file_size_bytes = Column(Integer, nullable=False)
    record_count = Column(Integer, default=0)
    dataset_type = Column(String(50), default="generic") # temperature, operating_hours, generic
    column_info = Column(JSON, default=dict) # list of columns, types, null counts, stats
    preview_data = Column(JSON, default=list) # first 20 records
    created_at = Column(DateTime, default=datetime.utcnow)

    analyses = relationship("AnalysisHistory", back_populates="dataset", cascade="all, delete-orphan")
    models = relationship("TrainedModel", back_populates="dataset", cascade="all, delete-orphan")
    warnings = relationship("PredictiveWarning", back_populates="dataset", cascade="all, delete-orphan")

class AnalysisHistory(Base):
    __tablename__ = "analysis_history"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False)
    analysis_type = Column(String(50), nullable=False) # temperature, operating_hours, anomaly, damage_prediction, lstm_forecast
    model_name = Column(String(100), nullable=True)
    parameters = Column(JSON, default=dict)
    metrics = Column(JSON, default=dict)
    results_summary = Column(JSON, default=dict) # charts data, anomaly count, etc.
    created_at = Column(DateTime, default=datetime.utcnow)

    dataset = relationship("Dataset", back_populates="analyses")

class TrainedModel(Base):
    __tablename__ = "trained_models"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=True)
    name = Column(String(100), nullable=False)
    algorithm = Column(String(50), nullable=False) # isolation_forest, random_forest, xgboost, lstm
    task_type = Column(String(50), nullable=False) # anomaly_detection, classification, regression
    target_column = Column(String(100), nullable=True)
    feature_columns = Column(JSON, default=list)
    hyperparameters = Column(JSON, default=dict)
    metrics = Column(JSON, default=dict) # accuracy, precision, recall, f1, mae, rmse, training/val loss, etc.
    file_path = Column(String(500), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    dataset = relationship("Dataset", back_populates="models")
    predictions = relationship("PredictionRecord", back_populates="model", cascade="all, delete-orphan")
    warnings = relationship("PredictiveWarning", back_populates="model", cascade="all, delete-orphan")

class PredictionRecord(Base):
    __tablename__ = "prediction_records"

    id = Column(Integer, primary_key=True, index=True)
    model_id = Column(Integer, ForeignKey("trained_models.id"), nullable=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=True)
    machine_id = Column(String(100), nullable=True)
    input_features = Column(JSON, default=dict)
    predicted_condition = Column(String(50), nullable=True) # Normal, Warning, High Risk
    prediction_probability = Column(JSON, default=dict) # class probabilities
    anomaly_detected = Column(Boolean, default=False)
    anomaly_score = Column(Float, nullable=True)
    maintenance_recommendation = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    model = relationship("TrainedModel", back_populates="predictions")

class PredictiveWarning(Base):
    __tablename__ = "predictive_warnings"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=True)
    model_id = Column(Integer, ForeignKey("trained_models.id"), nullable=True)
    machine_id = Column(String(100), nullable=False, index=True)
    current_temperature = Column(Float, nullable=False)
    predicted_temperature = Column(Float, nullable=False)
    threshold_crossed = Column(Float, nullable=False) # e.g. 65.0 or 80.0
    risk_category = Column(String(50), nullable=False) # Warning, High Risk
    forecast_horizon_minutes = Column(Integer, nullable=False) # 15, 30, 45, 60
    expected_crossing_time = Column(String(100), nullable=False) # Timestamp string of expected threshold crossing
    warning_status = Column(String(50), default="Active") # Active, Acknowledged, Resolved
    recommended_action = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    dataset = relationship("Dataset", back_populates="warnings")
    model = relationship("TrainedModel", back_populates="warnings")

class SystemSettings(Base):
    __tablename__ = "system_settings"

    id = Column(Integer, primary_key=True, index=True)
    key = Column(String(100), unique=True, nullable=False)
    value = Column(JSON, nullable=False)
    description = Column(String(255), nullable=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
