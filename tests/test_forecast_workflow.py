import sys
import os
sys.path.insert(0, os.path.abspath('backend'))

from app.database import SessionLocal
from app.database.models import Dataset, TrainedModel
from app.schemas import ForecastRequest
from app.api.temperature import generate_temperature_forecast

def run():
    db = SessionLocal()
    try:
        ds = db.query(Dataset).filter(Dataset.dataset_type == 'temperature').first()
        if not ds:
            print("No temperature dataset found!")
            return
        print(f"Using dataset: {ds.id} ({ds.filename})")
        
        for anchor in ["live", "dataset"]:
            for horizon in [15, 30, 45, 60]:
                req = ForecastRequest(
                    dataset_id=ds.id,
                    machine_id="M-01",
                    horizon_minutes=horizon,
                    sequence_length=10,
                    time_anchor=anchor
                )
                try:
                    res = generate_temperature_forecast(req, db)
                    steps = len(res["forecast_steps"])
                    latest = res["forecast_steps"][-1]
                    print(f"SUCCESS: anchor={anchor}, horizon={horizon}m -> steps={steps}, latest_ts={latest['timestamp']}, temp={latest['predicted_temperature']}C")
                    assert steps == (horizon // 15), f"Expected {horizon // 15} steps but got {steps}"
                except Exception as e:
                    import traceback
                    print(f"FAILURE: anchor={anchor}, horizon={horizon}m: {e}")
                    traceback.print_exc()
    finally:
        db.close()

if __name__ == "__main__":
    run()
