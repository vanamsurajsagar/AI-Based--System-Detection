"""AI-IDS Streamlit entry point.   Run:  streamlit run app.py"""
from __future__ import annotations

import importlib
import logging

import streamlit as st

from config import settings
from config.logging_setup import setup_logging

st.set_page_config(page_title=f"{settings.PROJECT_SHORT} | Intrusion Detection", page_icon="🛡️", layout="wide")
setup_logging()
logger = logging.getLogger("app")

from dashboard import theme  # noqa: E402  (after set_page_config)

PAGES = {
    "Overview": "overview",
    "Traffic Analysis": "traffic_analysis",
    "Dataset Upload": "dataset_upload",
    "Intrusion Detection": "intrusion_detection",
    "Attack Classification": "attack_classification",
    "Security Alerts": "security_alerts",
    "Detection History": "detection_history",
    "Model Performance": "model_performance",
    "Reports": "reports",
    "About Project": "about",
}

theme.apply_theme()
with st.sidebar:
    st.markdown(f"## 🛡️ {settings.PROJECT_SHORT}")
    st.caption("Machine-learning intrusion detection (file-based analysis)")
    choice = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("Defensive tool. Analyses uploaded flow CSVs; it does not capture live traffic or block anything.")

try:
    importlib.import_module(f"dashboard.pages.{PAGES[choice]}").render()
except Exception:  # last-resort guard so one broken page never blanks the app
    logger.exception("Page %s crashed", choice)
    st.error("This page hit an unexpected error. Details were written to logs/ids.log.")
