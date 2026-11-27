@echo off
echo Starting Sensor Maintenance Platform FastAPI Backend on port 8000...
cd backend
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
pause
