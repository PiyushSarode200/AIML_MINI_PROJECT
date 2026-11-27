"""
Reporting & Export Service.
Generates genuine CSV and printable HTML institutional reports from verified backend state.
"""

from __future__ import annotations

import csv
import html
import io
import textwrap
import zlib
from typing import Any, Dict, List

from backend.services.clustering_service import clustering_service
from backend.services.registry_service import registry_service
from backend.services.student_service import student_service


class ReportService:
    def generate_clustering_csv(self) -> str:
        res = clustering_service.get_latest_results()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["Cluster", "Cohort Name", "Student Count", "Cohort %", "Avg Admission Grade", "Avg Sem2 Approved", "Avg Sem2 Grade", "Actual Dropout %", "Actual Graduate %"])

        dist_map = {c["cluster"]: c for c in res.get("cluster_distribution", [])}
        interps = res.get("cluster_interpretations", {})
        ct = res.get("cross_tabulation", {})

        for c_name, d in dist_map.items():
            interp = interps.get(c_name, {})
            row_ct = ct.get(c_name, {})
            writer.writerow([
                c_name,
                interp.get("cohort_name", ""),
                d.get("count", 0),
                d.get("percentage", 0),
                interp.get("avg_admission_grade", ""),
                interp.get("avg_sem2_approved", ""),
                interp.get("avg_sem2_grade", ""),
                row_ct.get("Dropout", {}).get("percentage", ""),
                row_ct.get("Graduate", {}).get("percentage", ""),
            ])
        return buf.getvalue()

    def generate_model_comparison_csv(self, checkpoint: str = "semester_2") -> str:
        comp = registry_service.get_comparison_data()
        models = comp.get("checkpoints", {}).get(checkpoint, comp.get("models", []))
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["Checkpoint", "Model Key", "Model Name", "Accuracy %", "Balanced Accuracy %", "Macro F1 %", "Dropout Recall %", "Dropout Precision %", "ROC-AUC", "Latency (ms)", "Recommended"])
        for m in models:
            drop = m.get("dropout_metrics", {})
            per_cls = m.get("per_class", [])
            d_rec = drop.get("recall") if drop else (per_cls[0]["recall"] if per_cls else "")
            d_prec = drop.get("precision") if drop else (per_cls[0]["precision"] if per_cls else "")
            writer.writerow([
                checkpoint,
                m.get("model_key"),
                m.get("model_name"),
                m.get("accuracy"),
                m.get("balanced_accuracy"),
                m.get("macro_f1"),
                d_rec,
                d_prec,
                m.get("macro_roc_auc"),
                m.get("inference_latency", {}).get("single_inference_ms"),
                m.get("is_recommended"),
            ])
        return buf.getvalue()

    def generate_student_support_html(self, student_id: int) -> str | None:
        detail = student_service.get_student_detail(student_id)
        if not detail:
            return None
        s = detail["student"]
        preds = detail["prediction_history"]
        intervs = detail["interventions"]
        latest_pred = preds[0] if preds else None

        interv_rows = "".join(
            f"<tr><td>{html.escape(iv['category'])}</td><td>{html.escape(iv['advisor_review_status'])}</td>"
            f"<td>{html.escape(iv['intervention_status'])}</td><td>{html.escape(iv['action_plan'])}</td>"
            f"<td>{html.escape(iv.get('advisor_notes') or '-')}</td></tr>"
            for iv in intervs
        ) or "<tr><td colspan='5'>No interventions logged yet.</td></tr>"

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Student Support Report - {html.escape(s['student_code'])}</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 36px; color: #0f172a; line-height: 1.5; }}
  h1, h2 {{ color: #0f243d; margin-bottom: 6px; }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 4px; background: #e2e8f0; font-weight: bold; font-size: 12px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px; text-align: left; }}
  th {{ background: #0f243d; color: #fff; }}
  .notice {{ background: #f8fafc; border-left: 4px solid #2b5b91; padding: 12px; margin-top: 20px; font-size: 12px; }}
</style>
</head>
<body>
  <h1>Student Academic Support Plan Report</h1>
  <p><strong>Student Identifier:</strong> {html.escape(s['student_code'])} ({html.escape(s['display_label'])}) | <strong>Demo Cohort:</strong> {'Yes' if s['is_demo'] else 'Institutional'}</p>
  <p><strong>Department / Program:</strong> {html.escape(s['department'])} | <strong>Admission Grade:</strong> {s['admission_grade']} | <strong>Age:</strong> {s['age_at_enrollment']}</p>
  <p><strong>Latest Risk Assessment:</strong> <span class="badge">{html.escape(s['latest_risk_level'])} Risk ({s['latest_dropout_prob'] if s['latest_dropout_prob'] is not None else 'N/A'}% Dropout Prob)</span></p>

  <h2>Latest Model Evaluation</h2>
  <p>{f"Checkpoint: {html.escape(latest_pred['checkpoint'])} | Model: {html.escape(latest_pred['model_key'])} (v{html.escape(latest_pred['model_version'])}) | Predicted Class: {html.escape(latest_pred['predicted_class'])}" if latest_pred else "No model prediction executed yet."}</p>

  <h2>Advisor Interventions & Review History</h2>
  <table>
    <thead><tr><th>Category</th><th>Review</th><th>Status</th><th>Action Plan</th><th>Advisor Notes</th></tr></thead>
    <tbody>{interv_rows}</tbody>
  </table>

  <div class="notice">
    <strong>Responsible AI Advisory Notice:</strong> Statistical model estimates are decision-support aids only and require qualified human academic advisor review before outreach or institutional action.
  </div>
</body>
</html>"""

    @staticmethod
    def _pdf_escape_ascii(text: str) -> str:
        safe = text.encode("latin-1", errors="replace").decode("latin-1")
        return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    def _build_simple_pdf(self, lines: List[tuple[str, bool]]) -> bytes:
        """Build a valid multi-page PDF 1.4 binary using built-in Helvetica fonts and zlib streams."""
        pages_lines: List[List[tuple[str, bool]]] = []
        current: List[tuple[str, bool]] = []
        y_budget = 740
        for txt, is_heading in lines:
            step = 18 if is_heading else 14
            if y_budget - step < 54:
                pages_lines.append(current)
                current = []
                y_budget = 740
            current.append((txt, is_heading))
            y_budget -= step
        if current or not pages_lines:
            pages_lines.append(current)

        # Object numbering: 1=Catalog, 2=Pages, 3=Font Regular, 4=Font Bold, then per page (page_obj, content_obj)
        objects: List[bytes] = []
        page_ids: List[int] = []
        next_obj_id = 5
        page_streams: List[tuple[int, int, bytes]] = []

        for page_items in pages_lines:
            p_id = next_obj_id
            c_id = next_obj_id + 1
            next_obj_id += 2
            page_ids.append(p_id)

            cmds = ["BT"]
            y = 748
            for txt, is_heading in page_items:
                font = "/F2" if is_heading else "/F1"
                size = 13 if is_heading else 10
                cmds.append(f"{font} {size} Tf")
                cmds.append(f"1 0 0 1 54 {y} Tm")
                cmds.append(f"({self._pdf_escape_ascii(txt)}) Tj")
                y -= 18 if is_heading else 14
            cmds.append("ET")
            raw_stream = "\n".join(cmds).encode("latin-1")
            compressed = zlib.compress(raw_stream)
            page_streams.append((p_id, c_id, compressed))

        kids_ref = " ".join(f"{pid} 0 R" for pid in page_ids)
        objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
        objects.append(f"2 0 obj\n<< /Type /Pages /Kids [ {kids_ref} ] /Count {len(page_ids)} >>\nendobj\n".encode("ascii"))
        objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
        objects.append(b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n")

        for p_id, c_id, compressed in page_streams:
            page_dict = (
                f"{p_id} 0 obj\n"
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> "
                f"/Contents {c_id} 0 R >>\nendobj\n"
            ).encode("ascii")
            stream_obj = (
                f"{c_id} 0 obj\n<< /Length {len(compressed)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
                + compressed
                + b"\nendstream\nendobj\n"
            )
            objects.append(page_dict)
            objects.append(stream_obj)

        out = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for obj in objects:
            offsets.append(len(out))
            out.extend(obj)
        xref_pos = len(out)
        out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out.extend(
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
        )
        return bytes(out)

    def generate_student_support_pdf(self, student_id: int) -> bytes | None:
        detail = student_service.get_student_detail(student_id)
        if not detail:
            return None
        s = detail["student"]
        preds = detail["prediction_history"]
        intervs = detail["interventions"]
        latest_pred = preds[0] if preds else None

        lines: List[tuple[str, bool]] = [
            ("Student Academic Support Plan Report", True),
            (f"Identifier: {s['student_code']} ({s['display_label']}) | Demo Cohort: {'Yes' if s['is_demo'] else 'Institutional'}", False),
            (f"Department: {s['department']} | Admission Grade: {s['admission_grade']} | Age: {s['age_at_enrollment']}", False),
            (
                f"Latest Risk: {s['latest_risk_level']} Risk ({s['latest_dropout_prob'] if s['latest_dropout_prob'] is not None else 'N/A'}% Dropout Prob)",
                False,
            ),
            (f"Observed Outcome: {s.get('observed_outcome') or 'Pending'}", False),
            ("Latest Model Evaluation", True),
        ]
        if latest_pred:
            lines.append(
                (
                    f"Checkpoint: {latest_pred['checkpoint']} | Model: {latest_pred['model_key']} (v{latest_pred['model_version']}) | Class: {latest_pred['predicted_class']}",
                    False,
                )
            )
        else:
            lines.append(("No model prediction executed yet.", False))

        lines.append(("Advisor Interventions & Review History", True))
        if not intervs:
            lines.append(("No interventions logged yet.", False))
        else:
            for idx, iv in enumerate(intervs, start=1):
                header = f"{idx}. [{iv['category']}] Review: {iv['advisor_review_status']} | Progress: {iv['intervention_status']}"
                lines.append((header, False))
                for wrapped in textwrap.wrap(f"Plan: {iv['action_plan']}", width=88):
                    lines.append((f"   {wrapped}", False))
                if iv.get("advisor_notes"):
                    for wrapped in textwrap.wrap(f"Notes: {iv['advisor_notes']}", width=88):
                        lines.append((f"   {wrapped}", False))

        lines.append(("Responsible AI Advisory Notice", True))
        for wrapped in textwrap.wrap(
            "Statistical model estimates are decision-support aids only and require qualified human academic advisor review before outreach or institutional action.",
            width=88,
        ):
            lines.append((wrapped, False))

        return self._build_simple_pdf(lines)


report_service = ReportService()
