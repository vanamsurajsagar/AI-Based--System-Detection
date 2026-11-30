"""Page 9 - Reports (CSV and PDF built from stored analyses)."""
from __future__ import annotations

import streamlit as st

from dashboard import state
from src.reporting.report import build_csv_report, build_pdf_report


def render() -> None:
    st.title("📄 Reports")
    db = state.get_db()
    analyses = db.get_analyses()
    if analyses.empty:
        st.info("Run an analysis first; reports are generated from stored results.")
        return
    labels = {int(r.id): f"#{r.id} - {r.source} - {r.created_at} ({r.malicious_count}/{r.total_records} malicious)"
              for r in analyses.itertuples()}
    aid = st.selectbox("Analysis", list(labels), format_func=labels.get)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button("Download CSV report", build_csv_report(db, aid), f"ids_analysis_{aid}.csv", "text/csv")
    with c2:
        try:
            pdf = build_pdf_report(db, aid, state.get_metadata())
            st.download_button("Download PDF report", pdf, f"ids_report_{aid}.pdf", "application/pdf")
        except Exception:
            st.error("PDF generation failed; see logs/ids.log.")
            raise
    st.caption("Reports contain only stored results of this analysis plus the saved model metrics.")
