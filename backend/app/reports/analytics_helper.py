import os
import pandas as pd
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session

from ..database.models import Dataset, SystemSettings
from ..core.config import DEFAULT_THRESHOLDS

def get_dataset_condition_analytics(dataset: Dataset, db: Session, max_records: int = 500) -> Dict[str, Any]:
    """
    Computes condition breakdown (Normal, Warning, Risk counts and percentages)
    along with a chronological timeline with timestamps for reporting and export.
    Uses active thresholds from SystemSettings.
    """
    if not dataset or not dataset.file_path or not os.path.exists(dataset.file_path):
        return {
            "condition_counts": {"Normal": 0, "Warning": 0, "High Risk": 0, "total": 0},
            "condition_percentages": {"Normal": 0.0, "Warning": 0.0, "High Risk": 0.0},
            "chronological_records": [],
            "timeline_summary": []
        }

    try:
        df = pd.read_csv(dataset.file_path)
    except Exception:
        return {
            "condition_counts": {"Normal": 0, "Warning": 0, "High Risk": 0, "total": 0},
            "condition_percentages": {"Normal": 0.0, "Warning": 0.0, "High Risk": 0.0},
            "chronological_records": [],
            "timeline_summary": []
        }

    if df.empty:
        return {
            "condition_counts": {"Normal": 0, "Warning": 0, "High Risk": 0, "total": 0},
            "condition_percentages": {"Normal": 0.0, "Warning": 0.0, "High Risk": 0.0},
            "chronological_records": [],
            "timeline_summary": []
        }

    # Fetch active thresholds
    temp_setting = db.query(SystemSettings).filter(SystemSettings.key == "temperature_thresholds").first()
    temp_thresh = temp_setting.value if temp_setting else DEFAULT_THRESHOLDS["temperature"]
    norm_max = float(temp_thresh.get("normal_max", 30.0))
    warn_max = float(temp_thresh.get("warning_max", 40.0))

    op_setting = db.query(SystemSettings).filter(SystemSettings.key == "operating_hours_thresholds").first()
    op_thresh = op_setting.value if op_setting else DEFAULT_THRESHOLDS["operating_hours"]
    cont_warn = float(op_thresh.get("continuous_hours_warning", 12.0))
    cont_risk = float(op_thresh.get("continuous_hours_high_risk", 20.0))

    # Detect key columns
    cols_lower = [c.lower() for c in df.columns]
    temp_col = next((c for c in df.columns if "temp" in c.lower() and "ambient" not in c.lower()), None)
    hours_col = next((c for c in df.columns if "continuous" in c.lower() or "operating_hour" in c.lower() or "hours" in c.lower()), None)
    time_col = next((c for c in df.columns if "time" in c.lower() or "date" in c.lower()), None)
    machine_col = next((c for c in df.columns if "machine" in c.lower()), None)
    condition_col = next((c for c in df.columns if "condition" in c.lower()), None)

    # Determine metric and compute rule-based conditions
    metric_name = "Reading"
    conditions = []
    values = []

    if temp_col and temp_col in df.columns:
        metric_name = f"Temperature ({temp_col})"
        for val in df[temp_col]:
            v = float(val) if pd.notnull(val) else 0.0
            values.append(round(v, 2))
            if v < norm_max:
                conditions.append("Normal")
            elif v < warn_max:
                conditions.append("Warning")
            else:
                conditions.append("High Risk")
    elif hours_col and hours_col in df.columns:
        metric_name = f"Operating Hours ({hours_col})"
        for val in df[hours_col]:
            v = float(val) if pd.notnull(val) else 0.0
            values.append(round(v, 2))
            if v < cont_warn:
                conditions.append("Normal")
            elif v < cont_risk:
                conditions.append("Warning")
            else:
                conditions.append("High Risk")
    elif condition_col and condition_col in df.columns:
        metric_name = "Condition Status"
        for val in df[condition_col]:
            s = str(val).strip().title()
            if "Risk" in s or "High" in s or "Critical" in s:
                conditions.append("High Risk")
            elif "Warn" in s:
                conditions.append("Warning")
            else:
                conditions.append("Normal")
            values.append(s)
    else:
        conditions = ["Normal"] * len(df)
        values = [0.0] * len(df)

    # Counts and percentages
    total = len(conditions)
    normal_cnt = sum(1 for c in conditions if c == "Normal")
    warning_cnt = sum(1 for c in conditions if c == "Warning")
    risk_cnt = sum(1 for c in conditions if c == "High Risk")

    pct_normal = round((normal_cnt / total) * 100, 1) if total > 0 else 0.0
    pct_warning = round((warning_cnt / total) * 100, 1) if total > 0 else 0.0
    pct_risk = round((risk_cnt / total) * 100, 1) if total > 0 else 0.0

    # Sort chronological records
    working_df = df.copy()
    working_df["_computed_cond"] = conditions
    working_df["_computed_val"] = values

    if time_col and time_col in working_df.columns:
        try:
            working_df["_parsed_time"] = pd.to_datetime(working_df[time_col], errors="coerce")
            working_df = working_df.sort_values(by=["_parsed_time"])
        except Exception:
            pass

    # Build chronological timeline
    chronological_records = []
    for idx, row in working_df.iterrows():
        t_str = str(row.get(time_col, f"Point #{idx + 1}"))
        m_str = str(row.get(machine_col, "M001")) if machine_col else "M001"
        c_status = row["_computed_cond"]
        v_num = row["_computed_val"]
        chronological_records.append({
            "index": idx + 1,
            "timestamp": t_str,
            "machine_id": m_str,
            "metric_name": metric_name,
            "value": v_num,
            "condition": c_status
        })

    # Group timeline summary (e.g. by date or time block for charting)
    timeline_summary = []
    if time_col and time_col in working_df.columns and "_parsed_time" in working_df.columns:
        valid_time_df = working_df.dropna(subset=["_parsed_time"]).copy()
        if not valid_time_df.empty:
            # Group by day or hour depending on span
            time_span = valid_time_df["_parsed_time"].max() - valid_time_df["_parsed_time"].min()
            group_freq = "D" if time_span.days >= 3 else "4h"
            
            try:
                grouped = valid_time_df.set_index("_parsed_time").groupby(pd.Grouper(freq=group_freq))
                for period, group in grouped:
                    if not group.empty:
                        p_str = period.strftime("%Y-%m-%d %H:%M") if group_freq != "D" else period.strftime("%Y-%m-%d")
                        p_norm = int((group["_computed_cond"] == "Normal").sum())
                        p_warn = int((group["_computed_cond"] == "Warning").sum())
                        p_risk = int((group["_computed_cond"] == "High Risk").sum())
                        timeline_summary.append({
                            "time_period": p_str,
                            "normal": p_norm,
                            "warning": p_warn,
                            "high_risk": p_risk,
                            "total": len(group)
                        })
            except Exception:
                pass

    # If timeline_summary is empty, synthesize evenly spaced intervals
    if not timeline_summary and len(chronological_records) > 0:
        chunk_size = max(1, len(chronological_records) // 8)
        for i in range(0, len(chronological_records), chunk_size):
            chunk = chronological_records[i:i + chunk_size]
            first_t = chunk[0]["timestamp"]
            timeline_summary.append({
                "time_period": first_t.split(" ")[0] if " " in first_t else first_t,
                "normal": sum(1 for c in chunk if c["condition"] == "Normal"),
                "warning": sum(1 for c in chunk if c["condition"] == "Warning"),
                "high_risk": sum(1 for c in chunk if c["condition"] == "High Risk"),
                "total": len(chunk)
            })

    return {
        "condition_counts": {
            "Normal": normal_cnt,
            "Warning": warning_cnt,
            "High Risk": risk_cnt,
            "total": total
        },
        "condition_percentages": {
            "Normal": pct_normal,
            "Warning": pct_warning,
            "High Risk": pct_risk
        },
        "chronological_records": chronological_records,
        "timeline_summary": timeline_summary,
        "active_thresholds": {
            "normal_max": norm_max,
            "warning_max": warn_max,
            "continuous_hours_warning": cont_warn,
            "continuous_hours_high_risk": cont_risk
        }
    }
