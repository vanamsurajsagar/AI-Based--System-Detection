"""Page 10 - About Project."""
from __future__ import annotations

import streamlit as st

from config import settings
from dashboard import state


def render() -> None:
    st.title("ℹ️ About This Project")
    st.subheader(settings.PROJECT_NAME)
    st.markdown("""
**Purpose.** A defensive tool that classifies network *flows* as Normal or Attack and, where possible,
names the attack family (DoS, DDoS, PortScan, Brute Force, Bot, Web Attack ...).

**Pipeline.** CSV upload -> validation -> same preprocessing as training (median imputation, signed-log,
standard scaling inside the saved scikit-learn pipeline) -> binary model -> attack-family model ->
rule-based alert severity -> SQLite history -> CSV/PDF report.

**Algorithms compared.** Logistic Regression, Decision Tree, Random Forest, SVM, KNN, Gradient Boosting.
The deployed model is chosen by F1 (not accuracy) among those that output probabilities.

**Technologies.** Python, pandas, scikit-learn, SQLite, Streamlit, Plotly, ReportLab, pytest.

**Honest limitations**
- Analyses *uploaded flow CSVs*; it is **not** a real-time sniffer. PCAP analysis is not implemented.
- Inputs must carry the CIC-IDS2017 feature names used in training.
- CIC-IDS2017 is lab-generated 2017 traffic; real-network performance will differ (false positives/negatives).
- Alerts recommend actions only; nothing is blocked automatically.
""")
    meta = state.get_metadata()
    if meta:
        st.caption(f"Models trained {meta['trained_at']} on: {meta['dataset']['name']} (scikit-learn {meta['sklearn_version']})")
