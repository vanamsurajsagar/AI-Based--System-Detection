"""Cached resources and session-state helpers shared by all pages."""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd
import streamlit as st

from config import settings
from src.database.db import IDSDatabase
from src.detection.engine import DetectionEngine, DetectionResult, ModelNotFoundError

logger = logging.getLogger(__name__)


@st.cache_resource
def get_db() -> IDSDatabase:
    return IDSDatabase(settings.DB_PATH)


@st.cache_resource
def _load_engine(stamp: float) -> DetectionEngine:  # `stamp` = metadata mtime -> reload after retraining
    return DetectionEngine.load(settings.MODELS_DIR)


def get_engine() -> DetectionEngine | None:
    """Return the loaded engine, or show a friendly error and return None."""
    meta = settings.MODELS_DIR / "metadata.json"
    try:
        return _load_engine(meta.stat().st_mtime if meta.exists() else 0.0)
    except ModelNotFoundError as exc:
        st.error(str(exc))
        return None


def get_metadata() -> dict[str, Any] | None:
    from src.reporting.report import load_metadata
    try:
        return load_metadata(settings.MODELS_DIR)
    except (OSError, ValueError):
        logger.exception("metadata.json unreadable")
        return None


def get_upload() -> tuple[pd.DataFrame | None, str]:
    return st.session_state.get("upload_df"), st.session_state.get("upload_name", "")


def set_upload(df: pd.DataFrame, name: str) -> None:
    st.session_state["upload_df"], st.session_state["upload_name"] = df, name
    st.session_state.pop("last_result", None)


def get_last_result() -> DetectionResult | None:
    return st.session_state.get("last_result")
