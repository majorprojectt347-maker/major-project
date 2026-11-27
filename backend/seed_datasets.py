import os
import shutil
import pandas as pd
from app.database import SessionLocal, Base, engine
from app.database.models import Dataset
from app.core.config import UPLOAD_DIR
from app.ml.preprocessing.cleaner import DataCleaner

def seed():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sample_files = [
        ("synthetic_temperature_monitoring_dataset.csv", "temperature"),
        ("synthetic_operating_hours_dataset.csv", "operating_hours")
    ]
    
    for filename, ds_type in sample_files:
        src_path = os.path.join(root_dir, filename)
        if not os.path.exists(src_path):
            continue
            
        existing = db.query(Dataset).filter(Dataset.original_name == filename).first()
        if existing:
            print(f"Dataset {filename} already registered.")
            continue
            
        dest_filename = f"seed_{filename}"
        dest_path = os.path.join(UPLOAD_DIR, dest_filename)
        shutil.copyfile(src_path, dest_path)
        
        df = pd.read_csv(dest_path)
        inspection = DataCleaner.inspect(df)
        preview = df.head(20).to_dict(orient="records")
        file_size = os.path.getsize(dest_path)
        
        dataset = Dataset(
            filename=dest_filename,
            original_name=filename,
            file_path=dest_path,
            file_size_bytes=file_size,
            record_count=len(df),
            dataset_type=ds_type,
            column_info=inspection,
            preview_data=preview
        )
        db.add(dataset)
        print(f"Seeded {filename} with {len(df)} records.")
        
    db.commit()
    db.close()

if __name__ == "__main__":
    seed()
