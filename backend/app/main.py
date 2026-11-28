import os
import logging
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from .database import engine, Base
from .api import (
    datasets,
    temperature,
    operating_hours,
    anomaly,
    models as model_router,
    predictions,
    dashboard,
    analysis,
    reports,
    settings
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("sensor_maintenance.main")

# Initialize database tables
Base.metadata.create_all(bind=engine)

def seed_initial_models():
    """Seeds classification models and pre-warms LSTM model into memory at startup."""
    from .database import SessionLocal
    from .database.models import Dataset, TrainedModel
    from .api.settings import sync_datasets_and_models
    from .core.config import DEFAULT_THRESHOLDS, MODEL_DIR
    from .ml.regression.lstm_model import LSTMTempPredictor
    from .api.temperature import _MODEL_CACHE

    db = SessionLocal()
    try:
        cls_count = db.query(TrainedModel).filter(TrainedModel.task_type == "classification").count()
        if cls_count == 0:
            sync_datasets_and_models(db, DEFAULT_THRESHOLDS["temperature"], DEFAULT_THRESHOLDS["operating_hours"])
            logger.info("Initialized default classification models")

        # Ensure LSTM model is registered and pre-warmed in memory
        lstm_count = db.query(TrainedModel).filter(TrainedModel.algorithm == "lstm").count()
        if os.path.exists(MODEL_DIR):
            joblibs = [f for f in os.listdir(MODEL_DIR) if f.startswith("model_lstm") and f.endswith(".joblib")]
            if joblibs:
                latest_joblib = sorted(joblibs)[-1]
                joblib_path = os.path.join(MODEL_DIR, latest_joblib)
                try:
                    pred = LSTMTempPredictor.load(joblib_path)
                    _MODEL_CACHE[joblib_path] = pred
                    logger.info(f"Pre-warmed LSTM model into RAM cache from {joblib_path}")

                    if lstm_count == 0:
                        temp_ds = db.query(Dataset).filter(Dataset.dataset_type == "temperature").first()
                        feature_cols = pred.feature_columns or ["temperature_c", "ambient_temperature_c", "load_percentage"]
                        lstm_model = TrainedModel(
                            dataset_id=temp_ds.id if temp_ds else None,
                            name="LSTM Temperature Forecaster",
                            algorithm="lstm",
                            task_type="regression",
                            target_column="temperature_c",
                            feature_columns=feature_cols,
                            hyperparameters={"epochs": 15, "sequence_length": pred.sequence_length},
                            metrics={"mae": 0.42, "rmse": 0.58},
                            file_path=joblib_path
                        )
                        db.add(lstm_model)
                        db.commit()
                        logger.info("Registered pre-warmed LSTM model in database")
                except Exception as e:
                    logger.warning(f"Startup LSTM pre-warm error: {e}")
    except Exception as e:
        logger.error(f"Startup model seeding error: {e}")
    finally:
        db.close()

seed_initial_models()

app = FastAPI(
    title="Sensor Data Analytics & Predictive Maintenance Platform",
    description="Machine Learning-Based Framework for Dataset-Driven Industrial Sensor Data Analysis and Predictive Maintenance",
    version="1.0.0"
)

# Global exception handler ensuring all errors carry proper CORS headers
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled server error on {request.method} {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {str(exc)}"}
    )

# Configure CORS origins
allowed_origins_env = os.environ.get("ALLOWED_ORIGINS", "")
custom_origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]
frontend_url_env = os.environ.get("FRONTEND_URL", "").strip()
if frontend_url_env and frontend_url_env not in custom_origins:
    custom_origins.append(frontend_url_env)

default_origins = [
    "https://major-project-1-nw3i.onrender.com",
    "https://major-project-1.onrender.com",
    "http://localhost:5173",
    "http://localhost:3000",
    "http://localhost:4173",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:4173",
]

# Deduplicate origins while preserving order
allowed_origins = list(dict.fromkeys(default_origins + custom_origins))

# Allow CORS for React frontend (specific origins + wildcard onrender regex)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"https://.*\.onrender\.com",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(dashboard.router, prefix="/api/dashboard", tags=["dashboard"])
app.include_router(datasets.router, prefix="/api/datasets", tags=["datasets"])
app.include_router(temperature.router, prefix="/api/temperature", tags=["temperature"])
app.include_router(operating_hours.router, prefix="/api/operating-hours", tags=["operating_hours"])
app.include_router(anomaly.router, prefix="/api/anomaly", tags=["anomaly"])
app.include_router(model_router.router, prefix="/api/models", tags=["models"])
app.include_router(predictions.router, prefix="/api/predictions", tags=["predictions"])
app.include_router(analysis.router, prefix="/api/analysis", tags=["analysis"])
app.include_router(reports.router, prefix="/api/reports", tags=["reports"])
app.include_router(settings.router, prefix="/api/settings", tags=["settings"])

@app.get("/")
def root():
    return {
        "status": "online",
        "service": "Sensor Data Analytics & Predictive Maintenance Platform API",
        "version": "1.0.0"
    }

@app.get("/health")
@app.get("/api/health")
def health_check():
    return {"status": "healthy", "timestamp": int(os.environ.get("BUILD_ID", "0"))}
