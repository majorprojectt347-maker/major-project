import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
MODEL_DIR = os.path.join(BASE_DIR, "trained_models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
DATASETS_DIR = os.path.join(BASE_DIR, "..", "datasets")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


def resolve_artifact_path(file_path: str, fallback_dir: str) -> str:
    """Resolve stored artifact path, falling back to fallback_dir/<basename> if moved."""
    if file_path and os.path.exists(file_path):
        return file_path
    if file_path:
        candidate = os.path.join(fallback_dir, os.path.basename(file_path))
        if os.path.exists(candidate):
            return candidate
    return file_path or ""

MAX_UPLOAD_SIZE_MB = 100
ALLOWED_EXTENSIONS = {".csv"}

# Default thresholds
DEFAULT_THRESHOLDS = {
    "temperature": {
        "normal_max": 30.0,
        "warning_max": 40.0,
        "high_risk_min": 40.0
    },
    "operating_hours": {
        "continuous_hours_warning": 12.0,
        "continuous_hours_high_risk": 20.0,
        "total_hours_warning": 5000.0,
        "total_hours_high_risk": 8000.0,
        "maintenance_interval_warning": 1000.0,
        "maintenance_interval_high_risk": 2000.0,
    }
}
