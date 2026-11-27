import os
import io
import csv
from datetime import datetime
from typing import Dict, Any, List
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

class ReportGenerator:
    @staticmethod
    def generate_csv(analysis_data: Dict[str, Any]) -> str:
        """Generates a structured CSV report string including condition counts and chronological timeline."""
        output = io.StringIO()
        writer = csv.writer(output)

        writer.writerow(["=== INDUSTRIAL SENSOR ANALYTICS & MAINTENANCE REPORT ==="])
        writer.writerow(["Generated At", datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")])
        writer.writerow([])

        # Dataset Section
        writer.writerow(["--- DATASET INFORMATION ---"])
        writer.writerow(["Dataset Name", analysis_data.get("dataset_name", "N/A")])
        writer.writerow(["Total Records", analysis_data.get("record_count", "N/A")])
        writer.writerow(["Analysis Type", analysis_data.get("analysis_type", "N/A")])
        writer.writerow([])

        # Condition Distribution Summary
        counts = analysis_data.get("condition_counts", {})
        pcts = analysis_data.get("condition_percentages", {})
        norm_cnt = counts.get("Normal", 0)
        warn_cnt = counts.get("Warning", 0)
        risk_cnt = counts.get("High Risk", 0)
        total_cnt = counts.get("total", norm_cnt + warn_cnt + risk_cnt)

        writer.writerow(["--- CONDITION DISTRIBUTION SUMMARY (NORMAL / WARNING / RISK) ---"])
        writer.writerow(["Condition State", "Record Count", "Percentage", "Safety Threshold Band"])
        writer.writerow(["Normal", norm_cnt, f"{pcts.get('Normal', 0.0)}%", "Nominal (< 30°C / Within Limits)"])
        writer.writerow(["Warning", warn_cnt, f"{pcts.get('Warning', 0.0)}%", "Elevated (30°C - 40°C / Near Limit)"])
        writer.writerow(["High Risk", risk_cnt, f"{pcts.get('High Risk', 0.0)}%", "Critical Safety Risk (> 40°C / Breach)"])
        writer.writerow(["Total Evaluated", total_cnt, "100.0%", "All Monitored Observations"])
        writer.writerow([])

        # ML Algorithm & Metrics
        writer.writerow(["--- ML ALGORITHM & PERFORMANCE ---"])
        writer.writerow(["Algorithm", analysis_data.get("algorithm", "N/A")])
        metrics = analysis_data.get("metrics", {})
        for k, v in metrics.items():
            if isinstance(v, (int, float, str)):
                writer.writerow([k.replace("_", " ").title(), v])
        writer.writerow([])

        # Chronological Condition Timeline (With Time)
        chron_records = analysis_data.get("chronological_records", [])
        if chron_records:
            writer.writerow(["--- CHRONOLOGICAL CONDITION TIMELINE (WITH TIME) ---"])
            writer.writerow(["Timestamp", "Machine ID", "Sensor Metric", "Measured Value", "Condition Status", "Action Level"])
            for r in chron_records:
                cond = r.get("condition", "Normal")
                action = "Immediate Inspection Required" if cond == "High Risk" else ("Schedule Verification" if cond == "Warning" else "Routine Baseline Monitoring")
                writer.writerow([
                    r.get("timestamp", "N/A"),
                    r.get("machine_id", "N/A"),
                    r.get("metric_name", "Reading"),
                    r.get("value", "N/A"),
                    cond,
                    action
                ])
            writer.writerow([])

        return output.getvalue()

    @staticmethod
    def generate_pdf(analysis_data: Dict[str, Any], filepath: str):
        """Generates a professional PDF report with condition distribution and timestamped chronological timeline."""
        doc = SimpleDocTemplate(filepath, pagesize=letter, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
        styles = getSampleStyleSheet()
        
        title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Heading1"],
            fontSize=18,
            leading=22,
            textColor=colors.HexColor("#1e293b"),
            spaceAfter=10
        )
        subtitle_style = ParagraphStyle(
            "ReportSubtitle",
            parent=styles["Normal"],
            fontSize=9,
            textColor=colors.HexColor("#64748b"),
            spaceAfter=15
        )
        heading_style = ParagraphStyle(
            "SectionHeading",
            parent=styles["Heading2"],
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#0f172a"),
            spaceBefore=12,
            spaceAfter=6
        )
        body_style = ParagraphStyle(
            "ReportBody",
            parent=styles["Normal"],
            fontSize=8,
            leading=11,
            textColor=colors.HexColor("#334155")
        )

        elements = []

        # Title
        elements.append(Paragraph("Industrial Sensor Analytics & Predictive Maintenance Report", title_style))
        elements.append(Paragraph(f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')} | Platform: Machine Learning Framework", subtitle_style))
        elements.append(Spacer(1, 5))

        # 1. Dataset Overview Table
        elements.append(Paragraph("1. Dataset & Operational Overview", heading_style))
        ds_data = [
            ["Metric / Attribute", "Value"],
            ["Dataset Name", str(analysis_data.get("dataset_name", "N/A"))],
            ["Total Records", str(analysis_data.get("record_count", "N/A"))],
            ["Analysis Type", str(analysis_data.get("analysis_type", "N/A")).replace("_", " ").title()],
            ["Selected Algorithm", str(analysis_data.get("algorithm", "N/A")).upper()],
            ["Model Task", str(analysis_data.get("task_type", "Predictive Analytics")).replace("_", " ").title()]
        ]
        t1 = Table(ds_data, colWidths=[180, 320])
        t1.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor("#0f172a")),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ]))
        elements.append(t1)
        elements.append(Spacer(1, 10))

        # 2. Condition Breakdown Table (Normal, Warning, Risk counts with percentages)
        counts = analysis_data.get("condition_counts", {})
        pcts = analysis_data.get("condition_percentages", {})
        norm_cnt = counts.get("Normal", 0)
        warn_cnt = counts.get("Warning", 0)
        risk_cnt = counts.get("High Risk", 0)
        total_cnt = counts.get("total", norm_cnt + warn_cnt + risk_cnt)

        elements.append(Paragraph("2. Condition Classification & Risk Distribution", heading_style))
        cond_table_data = [
            ["Condition Status", "Record Count", "Percentage", "Safety Threshold Band"],
            ["Normal (Optimal)", str(norm_cnt), f"{pcts.get('Normal', 0.0)}%", "Nominal (< 30.0°C / Standard Hours)"],
            ["Warning (Elevated)", str(warn_cnt), f"{pcts.get('Warning', 0.0)}%", "Elevated Band (30.0°C - 40.0°C)"],
            ["High Risk (Critical)", str(risk_cnt), f"{pcts.get('High Risk', 0.0)}%", "Thermal Safety Breach (> 40.0°C)"],
            ["Total Evaluated", str(total_cnt), "100.0%", "All Machine Observations"]
        ]
        t_cond = Table(cond_table_data, colWidths=[140, 80, 70, 210])
        t_cond.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#0f172a")),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ('BACKGROUND', (0, 1), (0, 1), colors.HexColor("#dcfce7")),
            ('TEXTCOLOR', (0, 1), (0, 1), colors.HexColor("#166534")),
            ('BACKGROUND', (0, 2), (0, 2), colors.HexColor("#fef3c7")),
            ('TEXTCOLOR', (0, 2), (0, 2), colors.HexColor("#92400e")),
            ('BACKGROUND', (0, 3), (0, 3), colors.HexColor("#fee2e2")),
            ('TEXTCOLOR', (0, 3), (0, 3), colors.HexColor("#991b1b")),
            ('FONTNAME', (0, 4), (-1, 4), 'Helvetica-Bold'),
        ]))
        elements.append(t_cond)
        elements.append(Spacer(1, 10))

        # 3. Chronological Condition Timeline (With Time)
        chron_records = analysis_data.get("chronological_records", [])
        if chron_records:
            elements.append(Paragraph("3. Chronological Condition Timeline (Sequence with Timestamps)", heading_style))
            # Take up to 25 sample events across the sequence for readability
            step = max(1, len(chron_records) // 25)
            sample_records = chron_records[::step][:25]
            
            timeline_table_data = [["Timestamp", "Machine ID", "Sensor Metric", "Value", "Condition Status"]]
            for r in sample_records:
                timeline_table_data.append([
                    str(r.get("timestamp", "N/A"))[:19],
                    str(r.get("machine_id", "N/A")),
                    str(r.get("metric_name", "Reading")),
                    str(r.get("value", "N/A")),
                    str(r.get("condition", "Normal"))
                ])
            
            t_time = Table(timeline_table_data, colWidths=[130, 80, 120, 70, 100])
            t_time.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 7.5),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
                ('TOPPADDING', (0, 0), (-1, -1), 3),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
            ]))
            elements.append(t_time)
            elements.append(Paragraph(f"<i>Showing 25 milestone observations out of {len(chron_records)} total sequential points. Full dataset exported in CSV.</i>", body_style))
            elements.append(Spacer(1, 10))

        # 4. Model Performance & Evaluation Metrics
        elements.append(Paragraph("4. Model Performance & Evaluation Metrics", heading_style))
        metrics = analysis_data.get("metrics", {})
        metric_rows = [["Evaluation Metric", "Score / Result"]]
        for k, v in metrics.items():
            if isinstance(v, (int, float, str)):
                metric_rows.append([k.replace("_", " ").title(), str(v)])
        
        if len(metric_rows) > 1:
            t2 = Table(metric_rows, colWidths=[180, 320])
            t2.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                ('TOPPADDING', (0, 0), (-1, -1), 4),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
            ]))
            elements.append(t2)
        else:
            elements.append(Paragraph("Supervised / sequential predictive evaluation completed against configured safety thresholds.", body_style))
        elements.append(Spacer(1, 10))

        # 5. Maintenance Recommendations
        elements.append(Paragraph("5. Condition Insights & Maintenance Recommendations", heading_style))
        recommendations = analysis_data.get("recommendations", [
            "Equipment operating in 'High Risk' condition (>40°C) must be scheduled for immediate physical inspection.",
            "Review thermal dissipation, cooling radiator vents, and lubrication on units exhibiting Warning flags (30°C - 40°C).",
            "Ensure operational load levels are adjusted according to maximum continuous operating limits."
        ])
        rec_text = "<br/>• " + "<br/>• ".join(recommendations)
        elements.append(Paragraph(rec_text, body_style))

        doc.build(elements)
