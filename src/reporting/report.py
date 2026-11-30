"""CSV and PDF report generation from real database records and the saved model metadata."""
from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from config import settings
from src.alerts.alerts import ALERT_RULES
from src.database.db import IDSDatabase
from src.reporting.csv_safety import to_csv_bytes

GENERAL_RECOMMENDATIONS = [
    "Review every CRITICAL and HIGH alert first; confirm against firewall, server and endpoint logs.",
    "Treat model output as decision support: validate flagged flows before taking action.",
    "Retrain the model periodically on fresh, labelled traffic from your own network.",
    "This system does not block traffic or change firewall rules; apply mitigations manually.",
]


def load_metadata(models_dir: Path = settings.MODELS_DIR) -> dict[str, Any] | None:
    path = Path(models_dir) / "metadata.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_csv_report(db: IDSDatabase, analysis_id: int) -> bytes:
    """CSV of every detection of one analysis (formula-injection safe)."""
    return to_csv_bytes(db.get_detections(analysis_id=analysis_id, limit=100_000))


def _table(data: list[list[Any]], col_widths: list[float] | None = None) -> Table:
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f3d5e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return t


def build_pdf_report(db: IDSDatabase, analysis_id: int, metadata: dict[str, Any] | None = None) -> bytes:
    """Return PDF bytes describing one analysis. Raises ValueError for an unknown analysis id."""
    analysis = db.get_analysis(analysis_id)
    if analysis is None:
        raise ValueError(f"Analysis {analysis_id} not found.")
    styles = getSampleStyleSheet()
    small = ParagraphStyle("small", parent=styles["BodyText"], fontSize=8, leading=10)
    p = lambda text, style="BodyText": Paragraph(escape(str(text)), styles[style] if isinstance(style, str) else style)  # noqa: E731

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm, title=f"{settings.PROJECT_SHORT} report")
    s: list[Any] = [p(settings.PROJECT_NAME, "Title"), p("Intrusion Detection Analysis Report", "Heading2")]

    if metadata and metadata.get("dataset", {}).get("is_synthetic"):
        s += [p("WARNING: the models were trained on SYNTHETIC data. Results are for demonstration "
                "and pipeline testing only and say nothing about real-world detection quality.", "Heading4")]

    total, mal = int(analysis["total_records"]), int(analysis["malicious_count"])
    s += [p("1. Analysis information", "Heading3"), _table([
        ["Field", "Value"],
        ["Report generated (UTC)", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")],
        ["Analysis ID", analysis["id"]], ["Analysis time (UTC)", analysis["created_at"]],
        ["Source file", analysis["source"]],
        ["Binary model", analysis.get("binary_model") or "n/a"],
        ["Multiclass model", analysis.get("multiclass_model") or "n/a"],
    ], [5 * cm, 12 * cm])]

    s += [Spacer(1, 8), p("2. Traffic summary", "Heading3"), _table([
        ["Total flows analysed", "Normal", "Malicious", "Malicious share", "Rejected (invalid) rows"],
        [total, int(analysis["normal_count"]), mal, f"{(mal / total * 100) if total else 0:.1f}%",
         int(analysis["invalid_rows"])],
    ])]

    dist = db.get_attack_distribution(analysis_id)
    dist = dist[dist["attack_type"] != settings.BENIGN_LABEL]
    s += [Spacer(1, 8), p("3. Attack categories detected", "Heading3")]
    s += [_table([["Attack type", "Flows"]] + dist.values.tolist())] if not dist.empty else [p("No attacks detected.")]

    alerts = db.get_alerts(analysis_id=analysis_id)
    s += [Spacer(1, 8), p("4. Security alerts", "Heading3")]
    if alerts.empty:
        s.append(p("No alerts were generated."))
    else:
        rows = [["Severity", "Attack", "Flows", "Avg conf.", "Explanation / recommended action"]]
        for a in alerts.itertuples():
            conf = "n/a" if a.avg_confidence is None or a.avg_confidence != a.avg_confidence else f"{a.avg_confidence:.1%}"
            rows.append([a.severity, p(a.attack_type, small), a.flow_count, conf,
                         p(f"{a.explanation} Action: {a.recommendation}", small)])
        s.append(_table(rows, [1.8 * cm, 2.6 * cm, 1.4 * cm, 1.8 * cm, 10 * cm]))
    s += [Spacer(1, 4), p("Alert rules: " + " ".join(ALERT_RULES), small)]

    if metadata:
        s += [Spacer(1, 8), p("5. Model performance (held-out test set)", "Heading3"),
              p(f"Dataset: {metadata['dataset']['name']} | trained {metadata['trained_at']}", small)]
        rows = [["Model", "Accuracy", "Precision", "Recall", "F1", "FPR", "ROC-AUC", "Train s"]]
        for name, r in metadata["binary"]["results"].items():
            auc = "n/a" if r.get("roc_auc") is None else f"{r['roc_auc']:.4f}"
            rows.append([name + (" *" if name == metadata["binary"]["best_model"] else ""),
                         f"{r['accuracy']:.4f}", f"{r['precision']:.4f}", f"{r['recall']:.4f}",
                         f"{r['f1']:.4f}", f"{r['fpr']:.4f}", auc, f"{r['train_time_s']:.1f}"])
        s += [p("Binary (Normal vs Attack); * = deployed model", small), _table(rows)]

    recent = db.get_analyses(limit=10)
    s += [Spacer(1, 8), p("6. Recent detection history (last 10 analyses)", "Heading3"),
          _table([["ID", "Time (UTC)", "Source", "Total", "Malicious"]] +
                 [[r.id, r.created_at, p(r.source, small), r.total_records, r.malicious_count]
                  for r in recent.itertuples()])]

    s += [Spacer(1, 8), p("7. Security recommendations", "Heading3")]
    s += [p(f"- {r}") for r in GENERAL_RECOMMENDATIONS]
    doc.build(s)
    return buf.getvalue()
