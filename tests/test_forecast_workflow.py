import sys
import os
import time

sys.path.insert(0, os.path.abspath('backend'))

from app.database import SessionLocal
from app.database.models import Dataset, TrainedModel
from app.schemas import ForecastRequest
from app.api.temperature import generate_temperature_forecast

def test_workflow():
    db = SessionLocal()
    try:
        ds = db.query(Dataset).filter(Dataset.dataset_type == 'temperature').first()
        if not ds:
            print("No temperature dataset found!")
            return
        print(f"Using dataset: {ds.id} ({ds.filename})")

        # Test all 4 forecast horizons in both modes
        for anchor in ["live", "dataset"]:
            for horizon in [15, 30, 45, 60]:
                req = ForecastRequest(
                    dataset_id=ds.id,
                    machine_id="M-01",
                    horizon_minutes=horizon,
                    sequence_length=10,
                    time_anchor=anchor
                )
                t0 = time.time()
                res = generate_temperature_forecast(req, db)
                t_exec = (time.time() - t0) * 1000
                steps = len(res["forecast_steps"])
                latest = res["forecast_steps"][-1]
                print(f"PASS: anchor={anchor}, horizon={horizon}m -> steps={steps}, exec_time={t_exec:.2f}ms, latest_ts={latest['timestamp']}, temp={latest['predicted_temperature']}C")
                assert steps == (horizon // 15), f"Expected {horizon // 15} steps but got {steps}"
    finally:
        db.close()

if __name__ == "__main__":
    test_workflow()
