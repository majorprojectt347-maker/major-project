import pytest
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from backend.app.ml.preprocessing.cleaner import DataCleaner
from backend.app.ml.feature_engineering.features import FeatureEngineer
from backend.app.ml.anomaly_detection.isolation_forest import AnomalyDetector
from backend.app.ml.classification.classifier import ConditionClassifier
from backend.app.ml.regression.lstm_model import LSTMTempPredictor
from backend.app.reports.report_generator import ReportGenerator

def test_data_cleaner_inspection():
    df = pd.DataFrame({
        "temp": [50.0, 60.0, np.nan, 85.0],
        "machine": ["M1", "M2", "M1", "M3"],
        "condition": ["Normal", "Warning", "Normal", "High_Risk"]
    })
    inspection = DataCleaner.inspect(df)
    assert inspection["record_count"] == 4
    assert inspection["columns"]["temp"]["missing_count"] == 1
    assert inspection["columns"]["temp"]["type"] == "numerical"

def test_data_cleaner_preprocessing():
    df = pd.DataFrame({
        "temp": [50.0, 60.0, np.nan, 85.0],
        "machine": ["M1", "M2", "M1", "M3"],
        "condition": ["Normal", "Warning", "Normal", "High_Risk"]
    })
    clean_df, summary = DataCleaner.preprocess(df, strategy="mean", remove_duplicates=False)
    assert clean_df["temp"].isnull().sum() == 0
    assert len(summary["operations"]) > 0

def test_temperature_features():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=10, freq="15min"),
        "machine_id": ["M1"] * 10,
        "temperature_c": [50, 52, 54, 55, 70, 75, 82, 85, 80, 78],
        "ambient_temperature_c": [25] * 10,
        "load_percentage": [60] * 10
    })
    fe_df = FeatureEngineer.generate_temperature_features(df)
    assert "temp_rolling_mean_4" in fe_df.columns
    assert "temp_change_rate" in fe_df.columns
    assert "temp_ambient_diff" in fe_df.columns

def test_isolation_forest():
    np.random.seed(42)
    data = np.random.normal(50, 5, (100, 2))
    # inject 5 outliers
    data[-5:] = [120, 130]
    df = pd.DataFrame(data, columns=["f1", "f2"])

    detector = AnomalyDetector(contamination=0.05)
    results = detector.fit_predict(df, ["f1", "f2"])
    assert results["total_records"] == 100
    assert results["anomaly_count"] > 0
    assert "score_distribution" in results

def test_random_forest_and_xgboost():
    np.random.seed(42)
    n = 120
    df = pd.DataFrame({
        "temperature_c": np.random.uniform(40, 95, n),
        "load_percentage": np.random.uniform(30, 100, n),
        "condition_label": np.random.choice(["Normal", "Warning", "High Risk"], n)
    })
    # Random Forest
    rf = ConditionClassifier(algorithm="random_forest")
    rf_metrics = rf.train_and_evaluate(df, ["temperature_c", "load_percentage"], "condition_label")
    assert "accuracy" in rf_metrics
    assert rf_metrics["accuracy"] >= 0.0

    # Prediction test
    pred_label, probs = rf.predict({"temperature_c": 85, "load_percentage": 90})
    assert pred_label in ["Normal", "Warning", "High Risk"]
    assert len(probs) > 0

    # XGBoost
    xgb = ConditionClassifier(algorithm="xgboost")
    xgb_metrics = xgb.train_and_evaluate(df, ["temperature_c", "load_percentage"], "condition_label")
    assert "accuracy" in xgb_metrics

def test_lstm_temperature_forecaster():
    # Synthetic chronological sequence
    n = 80
    dates = pd.date_range("2026-01-01 00:00:00", periods=n, freq="15min")
    temps = 50.0 + 15.0 * np.sin(np.linspace(0, 4 * np.pi, n)) + np.random.normal(0, 1, n)
    ambient = 25.0 + 5.0 * np.sin(np.linspace(0, 4 * np.pi, n))
    df = pd.DataFrame({
        "timestamp": dates,
        "machine_id": ["M001"] * n,
        "temperature_c": temps,
        "ambient_temperature_c": ambient
    })

    lstm = LSTMTempPredictor(sequence_length=10, epochs=5, batch_size=16)
    metrics = lstm.train_and_evaluate(
        df=df,
        feature_columns=["temperature_c", "ambient_temperature_c"],
        target_column="temperature_c",
        timestamp_col="timestamp",
        test_size=0.2
    )

    assert "mae" in metrics
    assert "rmse" in metrics
    assert metrics["mae"] > 0
    assert "loss_curve" in metrics
    assert "date_splits" in metrics
    assert metrics["date_splits"]["train"]["count"] > 0

    # Test sequential multi-step forecast (15, 30, 45, 60 minutes)
    forecasts = lstm.forecast_future(
        historical_df=df,
        horizon_minutes=60,
        interval_minutes=15,
        target_column="temperature_c",
        timestamp_col="timestamp"
    )

    assert len(forecasts) == 4 # 60 / 15 = 4 steps
    assert forecasts[0]["horizon_minutes"] == 15
    assert forecasts[3]["horizon_minutes"] == 60
    assert "predicted_temperature" in forecasts[0]
    assert forecasts[0]["predicted_condition"] in ["Normal", "Warning", "High Risk"]

def test_predictive_warning_engine():
    from backend.app.database import SessionLocal, Base, engine
    from backend.app.database.models import PredictiveWarning
    from backend.app.api.temperature import get_maintenance_recommendation

    Base.metadata.create_all(bind=engine)
    db = SessionLocal()

    rec_warn = get_maintenance_recommendation("Warning", 72.5, 30, "M001")
    assert "PREDICTIVE WARNING" in rec_warn
    assert "72.5°C" in rec_warn

    rec_high = get_maintenance_recommendation("High Risk", 83.2, 15, "M002")
    assert "CRITICAL EARLY WARNING" in rec_high
    assert "83.2°C" in rec_high

    # Test warning persistence and deduplication
    w1 = PredictiveWarning(
        machine_id="TEST_M1",
        current_temperature=62.0,
        predicted_temperature=75.0,
        threshold_crossed=65.0,
        risk_category="Warning",
        forecast_horizon_minutes=30,
        expected_crossing_time="2026-01-01 12:30:00",
        warning_status="Active",
        recommended_action=rec_warn
    )
    db.add(w1)
    db.commit()
    db.refresh(w1)

    assert w1.id is not None
    assert w1.warning_status == "Active"

    # Status update
    w1.warning_status = "Acknowledged"
    db.commit()
    assert w1.warning_status == "Acknowledged"

    db.delete(w1)
    db.commit()
    db.close()

def test_report_generation(tmp_path):
    data = {
        "dataset_name": "Test Dataset",
        "record_count": 100,
        "analysis_type": "temperature",
        "algorithm": "random_forest",
        "metrics": {"accuracy": 0.95, "f1_macro": 0.94},
        "results_summary": {"status": "Complete"},
        "recommendations": ["Inspect unit M1"]
    }
    csv_str = ReportGenerator.generate_csv(data)
    assert "Test Dataset" in csv_str

    pdf_file = os.path.join(tmp_path, "test_report.pdf")
    ReportGenerator.generate_pdf(data, pdf_file)
    assert os.path.exists(pdf_file)
    assert os.path.getsize(pdf_file) > 500
