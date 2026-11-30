"""Page 6 - Security Alerts."""
from __future__ import annotations

import streamlit as st

from dashboard import state, theme
from src.alerts.alerts import ALERT_RULES, SEVERITY_ORDER
from src.database.db import ALERT_STATUSES


def render() -> None:
    st.title("🚨 Security Alerts")
    db = state.get_db()
    c1, c2 = st.columns(2)
    sev = c1.selectbox("Severity", ["All"] + SEVERITY_ORDER[::-1])
    status = c2.selectbox("Status", ["All"] + sorted(ALERT_STATUSES))
    alerts = db.get_alerts(severity=None if sev == "All" else sev, status=None if status == "All" else status)
    if alerts.empty:
        st.info("No alerts match. Alerts are created when an analysis finds malicious flows.")
    else:
        counts = alerts["severity"].value_counts()
        cols = st.columns(4)
        for col, level in zip(cols, SEVERITY_ORDER[::-1]):
            with col:
                theme.kpi(level, int(counts.get(level, 0)), "bad" if level in ("CRITICAL", "HIGH") else "warn")
        theme.show_table(alerts[["id", "created_at", "attack_type", "severity", "flow_count", "avg_confidence",
                                 "status", "explanation", "recommendation"]], height=420)
        with st.form("update_alert"):
            st.write("Update alert status (analyst workflow)")
            a_id = st.selectbox("Alert id", alerts["id"].tolist())
            new = st.selectbox("New status", sorted(ALERT_STATUSES))
            if st.form_submit_button("Save"):
                db.update_alert_status(int(a_id), new)
                st.success(f"Alert {a_id} set to {new}. Refresh the filter to see it.")
    with st.expander("How severity is decided (transparent rules)"):
        for rule in ALERT_RULES:
            st.write("- " + rule)
        st.write("The system only **recommends** actions; it never blocks traffic or edits firewall rules.")
