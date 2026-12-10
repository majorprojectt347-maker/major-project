import os
import sys
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.main import app  # noqa: E402
from app.database import SessionLocal  # noqa: E402
from app.database.models import PredictionRecord, AnalysisHistory  # noqa: E402

client = TestClient(app)


def test_list_models_includes_metadata_and_saved_only():
    resp = client.get("/api/models")
    assert resp.status_code == 200
    models = resp.json()
    assert isinstance(models, list)
    assert len(models) > 0
    for m in models:
        assert "id" in m
        assert "name" in m
        assert "algorithm" in m
        assert "dataset_name" in m
        assert "created_at" in m
        assert "target_column" in m
        assert "task_type" in m
        assert m.get("metrics")


def test_datasets_expose_eligible_classification_targets():
    resp = client.get("/api/datasets")
    assert resp.status_code == 200
    datasets = resp.json()
    assert len(datasets) > 0
    for d in datasets:
        assert "eligible_classification_targets" in d
    labelled = [d for d in datasets if len(d["eligible_classification_targets"]) > 0]
    assert len(labelled) >= 1


def test_classification_training_validation_prediction_and_cleanup():
    datasets_resp = client.get("/api/datasets")
    assert datasets_resp.status_code == 200
    datasets = datasets_resp.json()
    op_ds = next(
        (d for d in datasets if "synthetic_operating_hours" in d["original_name"]),
        datasets[0],
    )

    for algo in ["random_forest", "xgboost"]:
        model_name = f"Test {algo.upper()} Damage Classifier"
        train_payload = {
            "dataset_id": op_ds["id"],
            "name": model_name,
            "algorithm": algo,
            "task_type": "classification",
            "target_column": "condition_label",
            "feature_columns": [
                "continuous_operating_hours",
                "total_operating_hours",
                "hours_since_last_maintenance",
                "average_load_percentage",
            ],
            "hyperparameters": {"n_estimators": 20},
            "test_size": 0.2,
        }
        train_resp = client.post("/api/models/train", json=train_payload)
        assert train_resp.status_code == 200, train_resp.text
        created_model = train_resp.json()
        model_id = created_model["id"]
        assert created_model["target_column"] == "condition_label"
        assert "accuracy" in created_model["metrics"]
        assert "precision_weighted" in created_model["metrics"]
        assert "recall_weighted" in created_model["metrics"]
        assert "f1_weighted" in created_model["metrics"]
        assert "confusion_matrix" in created_model["metrics"]

        created_pred_id = None
        try:
            # Verify model appears in /api/models with dataset_name
            models_resp = client.get("/api/models")
            assert models_resp.status_code == 200
            matched = next((m for m in models_resp.json() if m["id"] == model_id), None)
            assert matched is not None
            assert matched["dataset_name"] == op_ds["original_name"]
            assert matched["algorithm"] == algo
            assert matched["task_type"] == "classification"

            # 1. Validation: missing required telemetry field
            bad_missing = client.post(
                "/api/predictions",
                json={
                    "model_id": model_id,
                    "machine_id": "M001",
                    "features": {"continuous_operating_hours": 15.0},
                },
            )
            assert bad_missing.status_code == 400
            assert "Missing required telemetry fields" in bad_missing.json()["detail"]

            # 2. Validation: non-numeric telemetry field
            bad_type = client.post(
                "/api/predictions",
                json={
                    "model_id": model_id,
                    "machine_id": "M001",
                    "features": {
                        "continuous_operating_hours": "not-a-number",
                        "total_operating_hours": 1200.0,
                        "hours_since_last_maintenance": 250.0,
                        "average_load_percentage": 65.0,
                    },
                },
            )
            assert bad_type.status_code == 400
            assert "Invalid non-numeric" in bad_type.json()["detail"]

            # 3. Valid prediction execution
            pred_resp = client.post(
                "/api/predictions",
                json={
                    "model_id": model_id,
                    "dataset_id": op_ds["id"],
                    "machine_id": "M001",
                    "features": {
                        "continuous_operating_hours": 22.0,
                        "total_operating_hours": 8500.0,
                        "hours_since_last_maintenance": 2100.0,
                        "average_load_percentage": 92.0,
                    },
                },
            )
            assert pred_resp.status_code == 200, pred_resp.text
            pred = pred_resp.json()
            created_pred_id = pred["id"]
            assert pred["model_id"] == model_id
            assert pred["predicted_condition"] in ["Normal", "Warning", "High Risk"]
            assert pred["damage_category"]
            assert pred["risk_level"] in ["Low", "Moderate", "High"]
            assert isinstance(pred["probabilities"], dict)
            assert len(pred["probabilities"]) >= 2
            assert abs(sum(pred["probabilities"].values()) - 1.0) < 0.05
            assert isinstance(pred["contributing_features"], list)
            assert len(pred["contributing_features"]) > 0

            # 4. Recent predictions includes input_features & model metadata
            recent_resp = client.get("/api/predictions/recent?limit=5")
            assert recent_resp.status_code == 200
            recent_match = next((r for r in recent_resp.json() if r["id"] == created_pred_id), None)
            assert recent_match is not None
            assert recent_match["input_features"]["continuous_operating_hours"] == 22.0
            assert recent_match["model_name"] == model_name
        finally:
            if created_pred_id is not None:
                db = SessionLocal()
                try:
                    db.query(PredictionRecord).filter(PredictionRecord.id == created_pred_id).delete()
                    db.query(AnalysisHistory).filter(AnalysisHistory.model_name == model_name).delete()
                    db.commit()
                finally:
                    db.close()
            client.delete(f"/api/models/{model_id}")


def test_lstm_model_rejected_for_classification_and_works_for_forecast():
    models = client.get("/api/models").json()
    lstm_model = next((m for m in models if m["algorithm"] == "lstm"), None)
    assert lstm_model is not None

    # Passing LSTM model to classification /api/predictions must fail with 400
    bad_resp = client.post(
        "/api/predictions",
        json={
            "model_id": lstm_model["id"],
            "machine_id": "M001",
            "features": {"temperature_c": 35.0},
        },
    )
    assert bad_resp.status_code == 400

    # Passing LSTM model to /api/temperature/forecast must succeed
    forecast_resp = client.post(
        "/api/temperature/forecast",
        json={
            "dataset_id": lstm_model["dataset_id"],
            "model_id": lstm_model["id"],
            "horizon_minutes": 30,
            "sequence_length": 10,
            "time_anchor": "live",
        },
    )
    assert forecast_resp.status_code == 200, forecast_resp.text
    data = forecast_resp.json()
    assert len(data["forecast_steps"]) == 2
    assert "thresholds" in data
    assert "warnings" in data
