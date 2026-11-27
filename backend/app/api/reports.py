import os
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session

from ..database import get_db
from ..database.models import AnalysisHistory, Dataset
from ..core.config import REPORT_DIR
from ..reports.report_generator import ReportGenerator
from ..reports.analytics_helper import get_dataset_condition_analytics

router = APIRouter()

@router.get("/{analysis_id}/pdf")
def download_pdf_report(analysis_id: int, db: Session = Depends(get_db)):
    analysis = db.query(AnalysisHistory).filter(AnalysisHistory.id == analysis_id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")

    dataset = db.query(Dataset).filter(Dataset.id == analysis.dataset_id).first()
    dataset_name = dataset.original_name if dataset else "Dataset"
    record_count = dataset.record_count if dataset else "N/A"

    analytics = get_dataset_condition_analytics(dataset, db) if dataset else {}

    data = {
        "dataset_name": dataset_name,
        "record_count": record_count,
        "analysis_type": analysis.analysis_type,
        "algorithm": analysis.model_name or analysis.analysis_type,
        "metrics": analysis.metrics or {},
        "results_summary": analysis.results_summary or {},
        "condition_counts": analytics.get("condition_counts", {}),
        "condition_percentages": analytics.get("condition_percentages", {}),
        "chronological_records": analytics.get("chronological_records", []),
        "preprocessing_operations": [
            "Missing values inspected and imputed with clean feature means",
            "Duplicate records filtered",
            "Chronological sequence ordering validated",
            "Threshold condition bands (<30°C Normal, 30-40°C Warning, >40°C High Risk) computed"
        ],
        "recommendations": [
            "Immediate physical thermal inspection recommended for units flagged under High Risk (>40°C).",
            "Verify lubrication levels and cooling radiator airflow on warning equipment (30°C - 40°C).",
            "Re-assess operational load duration to ensure machines operate within standard threshold bounds."
        ]
    }

    pdf_filename = f"report_analysis_{analysis_id}.pdf"
    pdf_path = os.path.join(REPORT_DIR, pdf_filename)
    ReportGenerator.generate_pdf(data, pdf_path)

    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=pdf_filename
    )

@router.get("/{analysis_id}/csv")
def download_csv_report(analysis_id: int, db: Session = Depends(get_db)):
    analysis = db.query(AnalysisHistory).filter(AnalysisHistory.id == analysis_id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")

    dataset = db.query(Dataset).filter(Dataset.id == analysis.dataset_id).first()
    dataset_name = dataset.original_name if dataset else "Dataset"
    record_count = dataset.record_count if dataset else "N/A"

    analytics = get_dataset_condition_analytics(dataset, db) if dataset else {}

    data = {
        "dataset_name": dataset_name,
        "record_count": record_count,
        "analysis_type": analysis.analysis_type,
        "algorithm": analysis.model_name or analysis.analysis_type,
        "metrics": analysis.metrics or {},
        "results_summary": analysis.results_summary or {},
        "condition_counts": analytics.get("condition_counts", {}),
        "condition_percentages": analytics.get("condition_percentages", {}),
        "chronological_records": analytics.get("chronological_records", [])
    }

    csv_content = ReportGenerator.generate_csv(data)
    csv_filename = f"report_analysis_{analysis_id}.csv"

    return Response(
        content=csv_content,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={csv_filename}"}
    )
