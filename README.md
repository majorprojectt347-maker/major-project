# Machine Learning-Based Framework for Dataset-Driven Sensor Data Analysis and Predictive Maintenance

A production-grade, functional full-stack machine-learning platform designed to analyze historical industrial sensor datasets, isolate abnormal operating conditions, evaluate equipment degradation risks, and deliver actionable engineering maintenance insights through an interactive dashboard.

---

## 1. System Overview & Architecture

The platform operates without requiring live IoT hardware or streaming brokers. Instead, it processes uploaded historical industrial datasets with rigorous data-cleaning guarantees, sequential temporal feature engineering, and ensemble machine-learning pipelines:

```
sensor_maintenance_platform/
├── backend/
│   ├── app/
│   │   ├── api/                 # Modular REST API endpoints
│   │   │   ├── dashboard.py     # Aggregated KPIs & true distribution statistics
│   │   │   ├── datasets.py      # Upload, CSV parsing, inspection & preprocessing
│   │   │   ├── temperature.py   # Thermal trends, rolling windows & threshold alerts
│   │   │   ├── operating_hours.py # Runtime stress, service intervals & wear indices
│   │   │   ├── anomaly.py       # Isolation Forest unsupervised anomaly detection
│   │   │   ├── models.py        # Random Forest, XGBoost & LSTM training
│   │   │   ├── predictions.py   # Multi-sensor condition & damage prediction
│   │   │   ├── analysis.py      # Historical analysis logs & audit trails
│   │   │   ├── reports.py       # Formal PDF & CSV report export
│   │   │   └── settings.py      # Configurable industrial threshold parameters
│   │   ├── core/                # Configuration & path definitions
│   │   ├── database/            # SQLite models & SQLAlchemy session
│   │   ├── ml/
│   │   │   ├── preprocessing/   # Data quality assessment & imputation strategies
│   │   │   ├── feature_engineering/ # Rolling metrics, lag & exposure features
│   │   │   ├── anomaly_detection/ # Isolation Forest algorithm wrapper
│   │   │   ├── classification/  # Random Forest & XGBoost classifiers
│   │   │   └── regression/      # Sequential LSTM network (Keras)
│   │   ├── reports/             # ReportLab automated PDF/CSV document generator
│   │   └── main.py              # FastAPI application entry point
│   ├── seed_datasets.py         # Seeds initial synthetic datasets into database
│   ├── uploads/                 # Secure storage for uploaded sensor CSVs
│   ├── trained_models/          # Serialized model artifacts (.joblib)
│   └── reports/                 # Generated PDF analysis reports
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   └── Sidebar.tsx      # Industrial navigation sidebar
│   │   ├── pages/
│   │   │   ├── DashboardPage.tsx         # Central monitoring KPIs & Recharts
│   │   │   ├── DatasetsPage.tsx          # Dataset upload & schema inspection
│   │   │   ├── TemperaturePage.tsx       # Thermal trends, rolling mean & bounds
│   │   │   ├── OperatingHoursPage.tsx    # Runtime stress & asset comparisons
│   │   │   ├── AnomalyPage.tsx           # Isolation Forest scoring & histogram
│   │   │   ├── DamagePredictionPage.tsx  # Condition classification & advice
│   │   │   ├── ModelPerformancePage.tsx  # Confusion matrix & feature importance
│   │   │   ├── AnalysisHistoryPage.tsx   # Execution history & parameters
│   │   │   ├── ReportsPage.tsx           # PDF & CSV engineering report export
│   │   │   └── SettingsPage.tsx          # Configurable safety threshold limits
│   │   ├── services/
│   │   │   └── api.ts                    # Axios client connected to backend
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── package.json
│   └── vite.config.ts
├── tests/
│   └── test_platform.py         # Automated pytest suite for backend & ML logic
├── synthetic_temperature_monitoring_dataset.csv
├── synthetic_operating_hours_dataset.csv
├── requirements.txt
├── start_backend.bat
└── start_frontend.bat
```

---

## 2. Technology Stack

- **Frontend**: React 18, TypeScript, Tailwind CSS v4, Recharts, Lucide React icons, Vite.
- **Backend**: Python 3.11+, FastAPI, Uvicorn, SQLAlchemy, SQLite, Pydantic v2.
- **Machine Learning**: Scikit-Learn, XGBoost, TensorFlow / Keras, NumPy, Pandas, Joblib.
- **Reporting**: ReportLab (PDF generation) & CSV generator.
- **Testing**: Pytest.

---

## 3. Included Industrial Datasets

1. **`synthetic_temperature_monitoring_dataset.csv`** (1,200 records):
   - `timestamp`, `machine_id`, `ambient_temperature_c`, `load_percentage`, `temperature_c`, `condition_label`.
   - Used for chronological thermal variance, rolling means, overheating threshold detection, and LSTM temperature forecasting.

2. **`synthetic_operating_hours_dataset.csv`** (1,200 records):
   - `record_id`, `machine_id`, `continuous_operating_hours`, `total_operating_hours`, `hours_since_last_maintenance`, `average_load_percentage`, `condition_label`.
   - Used for continuous operation duration analysis, maintenance wear index computation, and equipment damage classification.

---

## 4. Key Functional Modules

1. **Dashboard**: Live aggregated KPIs (Total Datasets, Records, Identified Assets, Detected Anomalies, ML Analyses), condition breakdowns (Normal, Warning, High Risk), temperature histograms, anomaly trends, and the **Predictive Early Warning Indicators Panel** (abnormal machine count, upcoming warning & high-risk projections, next threshold crossing time, and active alerts feed).
2. **Dataset Management**: Safe CSV upload, automated data quality inspection, column type inference (numerical, categorical, timestamp), missingness percentages, duplicate counting, 20-row preview, and customizable preprocessing (mean/median/ffill imputation, scaling, duplicate removal).
3. **Temperature Monitoring & LSTM Forecasting**: Chronological thermal trajectories, ambient temperature delta, 4-sample rolling window averages, variance tracking, threshold checks (Normal &lt; 65°C, Warning 65–80°C, High Risk &ge; 80°C), and **recurrent LSTM multi-step future forecasting** (+15m, +30m, +45m, +60m) with predictive early warning notification alerts.
4. **Predictive Warning Engine**: Evaluates every predicted 15-minute interval forecast against configured safety thresholds, generates early warning alerts with estimated breach timestamps and specific engineering actions, and avoids duplicate alerts in SQLite.
5. **Operating-Hours Monitoring**: Continuous runtime stress indicators, hours since maintenance, cumulative operating life, and machine-wise comparisons.
6. **Anomaly Detection**: Unsupervised multi-variable Isolation Forest tree partitioning with customizable contamination rates and score histograms.
7. **Damage Prediction**: Multi-sensor inference applying trained Random Forest and XGBoost models, returning class probabilities, top contributing features, and specific maintenance inspection recommendations.
8. **Model Performance**: Model training studio with chronological splits, feature importances, confusion matrix, precision/recall/F1 metrics, and **LSTM loss convergence curves (train vs validation MSE)** alongside actual vs. predicted trajectory curves.
9. **Analysis History & Reports**: Persistent audit log of every training, anomaly, and forecast run with instant PDF and CSV report downloads.
10. **Settings**: Configurable threshold values persistently stored and reflected across all analytical calculations.

---

## 5. Execution Instructions

### A. Automatic Quick-Start (Windows)
1. **Start Backend**: Double-click `start_backend.bat` (or run in PowerShell: `cd backend; python -m uvicorn app.main:app --reload`).
2. **Start Frontend**: Double-click `start_frontend.bat` (or run in PowerShell: `cd frontend; npm run dev`).
3. Open browser at: **`http://localhost:5173`**.

### B. Manual Command Line Setup

#### Backend
```powershell
cd backend
python -m pip install -r ..\requirements.txt
python seed_datasets.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
API docs available at: `http://127.0.0.1:8000/docs`

#### Frontend
```powershell
cd frontend
npm install
npm run dev
```

#### Running Tests
```powershell
$env:PYTHONPATH="."
python -m pytest tests/test_platform.py -v
```
All 6 core tests validate dataset inspection, cleaning, feature engineering, Isolation Forest, Random Forest / XGBoost, and PDF report creation.
