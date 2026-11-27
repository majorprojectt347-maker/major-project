from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..database import get_db
from ..database.models import AnalysisHistory, Dataset
from ..reports.analytics_helper import get_dataset_condition_analytics

router = APIRouter()

@router.get("/history")
def list_analysis_history(db: Session = Depends(get_db)):
    analyses = db.query(AnalysisHistory).order_by(AnalysisHistory.created_at.desc()).all()
    results = []
    for a in analyses:
        dataset_name = a.dataset.original_name if a.dataset else "Unknown Dataset"
        results.append({
            "id": a.id,
            "dataset_id": a.dataset_id,
            "dataset_name": dataset_name,
            "analysis_type": a.analysis_type,
            "model_name": a.model_name,
            "parameters": a.parameters,
            "metrics": a.metrics,
            "results_summary": a.results_summary,
            "created_at": a.created_at
        })
    return results

@router.get("/{analysis_id}")
def get_analysis_detail(analysis_id: int, db: Session = Depends(get_db)):
    analysis = db.query(AnalysisHistory).filter(AnalysisHistory.id == analysis_id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis record not found")
    
    dataset_name = analysis.dataset.original_name if analysis.dataset else "Unknown Dataset"
    analytics = get_dataset_condition_analytics(analysis.dataset, db, max_records=500) if analysis.dataset else {}
    return {
        "id": analysis.id,
        "dataset_id": analysis.dataset_id,
        "dataset_name": dataset_name,
        "analysis_type": analysis.analysis_type,
        "model_name": analysis.model_name,
        "parameters": analysis.parameters,
        "metrics": analysis.metrics,
        "results_summary": analysis.results_summary,
        "condition_counts": analytics.get("condition_counts", {"Normal": 0, "Warning": 0, "High Risk": 0, "total": 0}),
        "condition_percentages": analytics.get("condition_percentages", {}),
        "chronological_records": analytics.get("chronological_records", []),
        "timeline_summary": analytics.get("timeline_summary", []),
        "created_at": analysis.created_at
    }

@router.delete("/{analysis_id}")
def delete_analysis(analysis_id: int, db: Session = Depends(get_db)):
    analysis = db.query(AnalysisHistory).filter(AnalysisHistory.id == analysis_id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis record not found")
    db.delete(analysis)
    db.commit()
    return {"message": "Analysis entry deleted"}
