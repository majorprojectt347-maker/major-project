import os
from fastapi import FastAPI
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

# Initialize database tables
Base.metadata.create_all(bind=engine)

def seed_initial_classifiers():
    from .database import SessionLocal
    from .database.models import Dataset, TrainedModel
    from .api.settings import sync_datasets_and_models
    from .core.config import DEFAULT_THRESHOLDS

    db = SessionLocal()
    try:
        cls_count = db.query(TrainedModel).filter(TrainedModel.task_type == "classification").count()
        if cls_count == 0:
            sync_datasets_and_models(db, DEFAULT_THRESHOLDS["temperature"], DEFAULT_THRESHOLDS["operating_hours"])
    except Exception as e:
        print(f"Startup classifier seeding error: {e}")
    finally:
        db.close()

seed_initial_classifiers()

app = FastAPI(
    title="Sensor Data Analytics & Predictive Maintenance Platform",
    description="Machine Learning-Based Framework for Dataset-Driven Industrial Sensor Data Analysis and Predictive Maintenance",
    version="1.0.0"
)

# Configure CORS origins
allowed_origins_env = os.environ.get("ALLOWED_ORIGINS", "")
custom_origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]
frontend_url_env = os.environ.get("FRONTEND_URL", "").strip()
if frontend_url_env and frontend_url_env not in custom_origins:
    custom_origins.append(frontend_url_env)

default_origins = [
    "https://major-project-1-nw3i.onrender.com",
    "http://localhost:5173",
    "http://localhost:3000",
    "http://localhost:4173",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:4173",
]

# Deduplicate origins while preserving order
allowed_origins = list(dict.fromkeys(default_origins + custom_origins))

# Allow CORS for React frontend (specific origins, not unrestricted *)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"],
    allow_headers=["Content-Type", "Authorization", "Accept", "X-Requested-With"],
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
