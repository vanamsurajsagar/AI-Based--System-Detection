"""Page 7 - Detection History with search, filters and CSV export."""
from __future__ import annotations

import streamlit as st

from dashboard import state, theme
from src.alerts.alerts import SEVERITY_ORDER
from src.reporting.csv_safety import to_csv_bytes


def render() -> None:
    st.title("🗂️ Detection History")
    db = state.get_db()
    analyses = db.get_analyses()
    if analyses.empty:
        st.info("History is empty. Run an analysis first.")
        return
    st.subheader("Analyses")
    theme.show_table(analyses, height=220)
    st.subheader("Individual detections")
    c = st.columns(4)
    aid = c[0].selectbox("Analysis", ["All"] + analyses["id"].tolist())
    cls = c[1].selectbox("Class", ["All", "Attack", "Normal"])
    sev = c[2].selectbox("Severity", ["All", "INFO"] + SEVERITY_ORDER)
    types = ["All"] + sorted(db.get_attack_distribution()["attack_type"].tolist())
    atk = c[3].selectbox("Attack type", types)
    d = st.columns(3)
    start = d[0].date_input("From (UTC)", value=None)
    end = d[1].date_input("To (UTC)", value=None)
    q = d[2].text_input("Search IP / attack type")
    limit = st.slider("Max rows", 100, 20_000, 2_000, step=100)
    filters = dict(analysis_id=None if aid == "All" else int(aid), predicted_class=None if cls == "All" else cls,
                   severity=None if sev == "All" else sev, attack_type=None if atk == "All" else atk,
                   start_date=start.isoformat() if start else None, end_date=end.isoformat() if end else None,
                   search=q.strip() or None)
    det = db.get_detections(limit=limit, **filters)
    st.caption(f"{len(det):,} rows shown")
    theme.show_table(det, height=420)
    st.download_button("Download filtered rows (CSV)", to_csv_bytes(det), "detections_filtered.csv", "text/csv")
